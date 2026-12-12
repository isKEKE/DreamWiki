"""Immutable causal trace writer, redacted content-addressed blob store, and run manifest."""

from __future__ import annotations

import datetime
import hashlib
import json
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_SERVER_DIR = str(Path(__file__).resolve().parents[1] / "server")
if _SERVER_DIR not in sys.path:
    sys.path.insert(0, _SERVER_DIR)

from indexer import redact_text  # noqa: E402

from . import EVAL_SCHEMA_VERSION  # noqa: E402

VALID_EVENT_TYPES: Tuple[str, ...] = (
    "E1_SEED",
    "E1_INGEST",
    "E1_CLIP",
    "E2_DREAM",
    "E3_INDEX",
    "E4_RECALL",
    "E5_CONSUMER",
    "E6_VERDICT",
)

_EXACT_SENSITIVE_KEYS = {
    "api_key",
    "apikey",
    "api-key",
    "authorization",
    "x-api-key",
    "x_api_key",
    "token",
    "access_token",
    "refresh_token",
    "bearer_token",
    "auth_token",
    "id_token",
    "secret",
    "client_secret",
    "api_secret",
    "password",
    "passwd",
    "cookie",
    "set-cookie",
    "set_cookie",
    "credential",
    "credentials",
    "private_key",
}

_SAFE_KEY_WHITELIST = {
    "api_key_env",
    "api_key_configured",
    "api_proxy_configured",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "max_tokens",
    "token_delta",
    "tokens",
    "token_usage",
    "token_count",
}

_SENSITIVE_KEY_SUFFIXES = (
    "_api_key",
    "-api-key",
    "_secret",
    "-secret",
    "_password",
    "-password",
    "_passwd",
    "-passwd",
    "_cookie",
    "-cookie",
    "_credential",
    "-credential",
    "_credentials",
    "-credentials",
    "_private_key",
    "-private-key",
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

_EXTRA_REDACT_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?i)\bBearer\s+(?!\[REDACTED\])(?!(?:auth|authentication|header|middleware|scheme|support|mode)\b)[^\s\"',;{}]+"
        ),
        "[REDACTED_BEARER]",
    ),
    (
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{8,}|glpat-[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{8,}|xox[baprs]-[A-Za-z0-9-]{8,})\b"
        ),
        "[REDACTED_KEY]",
    ),
    (
        re.compile(r"(?i)\b(https?://)[^/\s:@\"']+:[^/\s@\"']+@"),
        r"\1[REDACTED]@",
    ),
)

_UNREDACTED_SECRET_CHECKS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("sk_key", re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{8,}\b")),
    ("github_pat", re.compile(r"\bghp_[A-Za-z0-9]{8,}\b")),
    ("gitlab_pat", re.compile(r"\bglpat-[A-Za-z0-9_-]{8,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{8,}\b")),
    (
        "bearer_token",
        re.compile(
            r"(?i)\bBearer\s+(?!\[REDACTED\])(?!(?:auth|authentication|header|middleware|scheme|support|mode)\b)[^\s\"',;{}]+"
        ),
    ),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z ]+ PRIVATE KEY-----")),
    ("proxy_uri_secret", re.compile(r"(?i)\b(?:vless|vmess|trojan|ss|ssr)://[^\s\"'<>]+")),
    ("url_embedded_creds", re.compile(r"(?i)\bhttps?://(?!\[REDACTED\]@)[^/\s:@\"']+:[^/\s@\"']+@")),
)


def compute_bytes_sha256(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_file_sha256(path: Path) -> str:
    """Compute deterministic SHA-256 digest of a file or directory tree."""
    target = Path(path)
    if target.is_dir():
        hasher = hashlib.sha256()
        files = sorted(p for p in target.rglob("*") if p.is_file())
        for file_path in files:
            rel = file_path.relative_to(target).as_posix()
            file_digest = compute_bytes_sha256(file_path.read_bytes())
            hasher.update(f"{rel}\0{file_digest}\n".encode("utf-8"))
        return hasher.hexdigest()
    return compute_bytes_sha256(target.read_bytes())


def compute_dataset_manifest(
    paths: List[Path],
    root: Optional[Path] = None,
) -> Dict[str, str]:
    """Build a sorted relative-path -> SHA-256 mapping for scenario/dataset files."""
    resolved_root = Path(root).resolve() if root is not None else None
    manifest: Dict[str, str] = {}
    for raw_path in paths:
        p = Path(raw_path).resolve()
        if resolved_root is not None:
            try:
                key = p.relative_to(resolved_root).as_posix()
            except ValueError:
                key = p.as_posix()
        else:
            key = p.as_posix()
        manifest[key] = compute_file_sha256(p)
    return dict(sorted(manifest.items()))


def _is_sensitive_key(key: str) -> bool:
    norm = str(key or "").strip().lower()
    if not norm or norm in _SAFE_KEY_WHITELIST:
        return False
    if norm in _EXACT_SENSITIVE_KEYS:
        return True
    if any(norm.endswith(sfx) for sfx in _SENSITIVE_KEY_SUFFIXES):
        return True
    if (norm.endswith("_token") or norm.endswith("-token")) and not norm.endswith("_env"):
        return True
    return False


def _sanitize_string(value: str) -> str:
    out = redact_text(value)
    for pat, repl in _EXTRA_REDACT_PATTERNS:
        out = pat.sub(repl, out)
    return out


def detect_unredacted_secrets(text: str) -> List[str]:
    """Return labels of any unredacted credential/secret patterns found in text."""
    raw = str(text or "")
    hits: List[str] = []
    for label, pat in _UNREDACTED_SECRET_CHECKS:
        if pat.search(raw):
            hits.append(label)
    return hits


def sanitize_payload(obj: Any) -> Any:
    """Recursively strip sensitive credential keys and redact secret patterns in strings."""
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        return _sanitize_string(obj)
    if isinstance(obj, Path):
        return _sanitize_string(obj.as_posix())
    if isinstance(obj, (datetime.datetime, datetime.date)):
        return obj.isoformat()
    if isinstance(obj, bytes):
        return _sanitize_string(obj.decode("utf-8", errors="replace"))
    if isinstance(obj, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in obj.items():
            key_str = str(k)
            if _is_sensitive_key(key_str):
                cleaned[key_str] = "[REDACTED]"
            else:
                cleaned[key_str] = sanitize_payload(v)
        return cleaned
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_payload(item) for item in obj]
    if hasattr(obj, "item") and callable(getattr(obj, "item")):
        try:
            return sanitize_payload(obj.item())
        except Exception:
            pass
    if hasattr(obj, "tolist") and callable(getattr(obj, "tolist")):
        try:
            return sanitize_payload(obj.tolist())
        except Exception:
            pass
    return _sanitize_string(str(obj))


def _canonical_json_bytes(payload: Any) -> bytes:
    rendered = json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    return rendered.encode("utf-8")


class BlobStore:
    """Content-addressed, redacted JSON blob store rooted under eval/runs/<run_id>/blobs/."""

    def __init__(self, blobs_dir: Path) -> None:
        self.blobs_dir = Path(blobs_dir)
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def blob_path(self, sha256: str) -> Path:
        clean = str(sha256 or "").strip().lower()
        return self.blobs_dir / f"{clean}.json"

    def put_json(self, payload: Any) -> str:
        """Sanitize payload, persist canonical UTF-8 JSON under <sha256>.json, return sha256."""
        sanitized = sanitize_payload(payload)
        encoded = _canonical_json_bytes(sanitized)
        digest = compute_bytes_sha256(encoded)
        target = self.blobs_dir / f"{digest}.json"
        with self._lock:
            if not target.exists():
                target.write_bytes(encoded)
        return digest

    def get_json(self, sha256: str) -> Any:
        """Load JSON payload by SHA-256 digest."""
        path = self.blob_path(sha256)
        if not path.is_file():
            raise FileNotFoundError(f"Blob not found for sha256={sha256!r}: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def verify_blob(self, sha256: str) -> Tuple[bool, str]:
        """Verify existence, exact byte SHA-256 match, JSON validity, and zero secret leaks."""
        clean = str(sha256 or "").strip().lower()
        if not _HEX64_RE.match(clean):
            return False, f"invalid_sha256_format:{sha256!r}"

        path = self.blobs_dir / f"{clean}.json"
        if not path.is_file():
            return False, f"missing_blob:{clean}"

        raw_bytes = path.read_bytes()
        actual = compute_bytes_sha256(raw_bytes)
        if actual != clean:
            return False, f"sha256_mismatch:expected={clean},actual={actual}"

        try:
            raw_text = raw_bytes.decode("utf-8")
            json.loads(raw_text)
        except Exception as exc:
            return False, f"invalid_json:{exc}"

        leaks = detect_unredacted_secrets(raw_text)
        if leaks:
            return False, f"unredacted_secret_detected:{','.join(leaks)}"

        return True, "ok"


def _git_capture(repo_root: Path, args: List[str]) -> Tuple[int, str]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        return proc.returncode, proc.stdout
    except Exception:
        return 1, ""


def _capture_repo_git_state(repo_root: Path) -> Tuple[str, str]:
    rc_head, out_head = _git_capture(repo_root, ["rev-parse", "HEAD"])
    commit_sha = out_head.strip() if rc_head == 0 and out_head.strip() else "unknown"

    rc_diff, out_diff = _git_capture(repo_root, ["diff", "HEAD"])
    dirty_hash = ""
    if rc_diff == 0 and out_diff:
        dirty_hash = compute_bytes_sha256(out_diff.encode("utf-8"))
    return commit_sha, dirty_hash


class RunManifest:
    """Immutable run provenance manifest capturing code, profiles, dataset hashes, and isolation."""

    @classmethod
    def create(
        cls,
        run_id: str,
        repo_root: Path,
        run_dir: Path,
        engine_profile: Any,
        model_profile: Any,
        dataset_manifest: Dict[str, str],
        sandbox_init_commit: str,
        isolation_proof: Dict[str, Any],
        *,
        mode: str = "run",
        source_run_id: Optional[str] = None,
        source_commit_sha: Optional[str] = None,
    ) -> Dict[str, Any]:
        code_commit_sha, dirty_diff_hash = _capture_repo_git_state(Path(repo_root))

        if hasattr(engine_profile, "to_dict") and callable(engine_profile.to_dict):
            eng_dict = engine_profile.to_dict()
        elif isinstance(engine_profile, dict):
            eng_dict = dict(engine_profile)
        else:
            eng_dict = {"value": str(engine_profile)}

        if hasattr(model_profile, "to_safe_dict") and callable(model_profile.to_safe_dict):
            mod_dict = model_profile.to_safe_dict()
        elif hasattr(model_profile, "to_dict") and callable(model_profile.to_dict):
            mod_dict = model_profile.to_dict()
        elif isinstance(model_profile, dict):
            mod_dict = dict(model_profile)
        else:
            mod_dict = {"value": str(model_profile)}

        sorted_dataset = dict(sorted((str(k), str(v)) for k, v in (dataset_manifest or {}).items()))
        dataset_sha = compute_bytes_sha256(_canonical_json_bytes(sorted_dataset))

        manifest: Dict[str, Any] = {
            "eval_schema_version": EVAL_SCHEMA_VERSION,
            "run_id": str(run_id),
            "mode": str(mode or "run"),
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "run_dir": str(Path(run_dir).resolve()),
            "code_commit_sha": code_commit_sha,
            "dirty_diff_hash": dirty_diff_hash,
            "engine_profile": eng_dict,
            "model_profile": mod_dict,
            "dataset_manifest": sorted_dataset,
            "dataset_manifest_sha256": dataset_sha,
            "sandbox_init_commit": str(sandbox_init_commit or ""),
            "isolation_proof": dict(isolation_proof or {}),
            "source_run_id": source_run_id,
            "source_commit_sha": source_commit_sha,
        }
        return sanitize_payload(manifest)

    @classmethod
    def write(cls, path: Path, data: Dict[str, Any]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        sanitized = sanitize_payload(data)
        target.write_bytes(_canonical_json_bytes(sanitized))
        return target

    @classmethod
    def load(cls, path: Path) -> Dict[str, Any]:
        target = Path(path)
        parsed = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(f"Manifest file {target} does not contain a JSON object.")
        return parsed


class CausalTraceWriter:
    """Append-only E1-E6 causal DAG event writer enforcing monotonic IDs and valid parent links."""

    def __init__(self, trace_path: Path) -> None:
        self.trace_path = Path(trace_path)
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._counter = 0
        self._emitted_ids: set[str] = set()
        self._events: List[Dict[str, Any]] = []

        if self.trace_path.exists():
            existing = load_trace_events(self.trace_path)
            for ev in existing:
                eid = str(ev.get("event_id") or "")
                if eid:
                    self._emitted_ids.add(eid)
                    self._events.append(ev)
                    m = re.match(r"^ev-(\d+)$", eid)
                    if m:
                        self._counter = max(self._counter, int(m.group(1)))
        else:
            self.trace_path.write_bytes(b"")

    @property
    def events(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._events)

    @property
    def emitted_ids(self) -> set[str]:
        with self._lock:
            return set(self._emitted_ids)

    def emit(
        self,
        event_type: str,
        scenario_id: str,
        step_id: str,
        virtual_date: str,
        parent_ids: List[str],
        payload: Dict[str, Any],
        *,
        blob_refs: Optional[Dict[str, str]] = None,
    ) -> str:
        """Validate event_type and parent_ids, append JSONL record, and return monotonic event_id."""
        if event_type not in VALID_EVENT_TYPES:
            raise ValueError(
                f"Invalid event_type {event_type!r}; expected one of {VALID_EVENT_TYPES}"
            )

        clean_parents = [str(pid).strip() for pid in (parent_ids or []) if str(pid).strip()]
        clean_blob_refs: Dict[str, str] = {}
        if isinstance(blob_refs, dict):
            for k, v in blob_refs.items():
                if v is not None and str(v).strip():
                    clean_blob_refs[str(k)] = str(v).strip()

        clean_payload = sanitize_payload(payload if isinstance(payload, dict) else {"value": payload})

        with self._lock:
            missing_parents = [pid for pid in clean_parents if pid not in self._emitted_ids]
            if missing_parents:
                raise ValueError(
                    f"Unknown parent_ids {missing_parents} referenced by {event_type} "
                    f"(scenario={scenario_id!r}, step={step_id!r})"
                )

            self._counter += 1
            event_id = f"ev-{self._counter:04d}"
            event: Dict[str, Any] = {
                "event_id": event_id,
                "event_type": event_type,
                "scenario_id": str(scenario_id or ""),
                "step_id": str(step_id or ""),
                "virtual_date": str(virtual_date or ""),
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds"),
                "parent_ids": clean_parents,
                "blob_refs": clean_blob_refs,
                "payload": clean_payload,
            }
            line = json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n"
            with open(self.trace_path, "ab") as f:
                f.write(line.encode("utf-8"))
                f.flush()
            self._emitted_ids.add(event_id)
            self._events.append(event)
            return event_id


def load_trace_events(trace_path: Path) -> List[Dict[str, Any]]:
    """Read and parse all non-empty JSONL event records from trace.jsonl."""
    path = Path(trace_path)
    if not path.is_file():
        return []
    events: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parsed = json.loads(stripped)
            if not isinstance(parsed, dict):
                raise ValueError(f"Trace line {line_no} in {path} is not a JSON object.")
            events.append(parsed)
    return events


__all__ = [
    "BlobStore",
    "CausalTraceWriter",
    "RunManifest",
    "VALID_EVENT_TYPES",
    "compute_bytes_sha256",
    "compute_dataset_manifest",
    "compute_file_sha256",
    "detect_unredacted_secrets",
    "load_trace_events",
    "sanitize_payload",
]
