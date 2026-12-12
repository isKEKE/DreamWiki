"""Physically isolated empty-brain sandbox, local Git state machine, and Frozen Brain Replay."""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SERVER_DIR = str(_REPO_ROOT / "server")
if _SERVER_DIR not in sys.path:
    sys.path.insert(0, _SERVER_DIR)

from dream_worker import DreamWorker  # noqa: E402
from indexer import (  # noqa: E402
    MemoryIndex,
    normalize_date_str,
    normalize_trust,
    normalize_volatility,
    render_markdown_card,
)
from quarantine import QuarantineStore, detect_injection_risks  # noqa: E402

from .profiles import EngineProfile  # noqa: E402
from .providers import ModelProvider, ScriptedMockProvider  # noqa: E402
from .trace import BlobStore, CausalTraceWriter  # noqa: E402

DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
WIKI_CATEGORIES = ("profile", "ideas", "concepts", "projects", "decisions")

_ASCII_WORD_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]*")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_ENV_OVERRIDE_LOCK = threading.RLock()
_ENV_OVERRIDE_COND = threading.Condition(_ENV_OVERRIDE_LOCK)
_ACTIVE_ENV_OVERRIDES: Optional[Dict[str, str]] = None
_ACTIVE_ENV_PREVIOUS: Optional[Dict[str, Optional[str]]] = None
_ACTIVE_ENV_REFCOUNT: int = 0

_STARTER_INDEX_LINES = [
    "# Memory Worldview Index (L0)",
    "",
    "> Usage: Compact cross-harness L0 worldview index for the isolated evaluation sandbox.",
    "> Governance: Append active card coordinates incrementally without removing existing links.",
    "",
    "## Profile & Guardrails",
    "",
    "## Active Ideas & Concepts",
    "",
    "## Active Projects",
    "",
    "## Key Decisions",
    "",
    "## Maintenance Notes",
]

_FALLBACK_SCHEMA_MD = (
    "# DreamWiki Sandbox Schema\n\n"
    "Isolated clean evaluation wiki following DreamWiki v3.0 frontmatter and Trust x Volatility governance.\n"
)


def _safe_slug(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", (raw or "").strip().lower()).strip("-")


def _parse_virtual_date(virtual_date: Optional[str]) -> Optional[datetime.date]:
    if not virtual_date:
        return None
    if isinstance(virtual_date, datetime.datetime):
        return virtual_date.date()
    if isinstance(virtual_date, datetime.date):
        return virtual_date
    return datetime.date.fromisoformat(str(virtual_date).strip()[:10])


@contextlib.contextmanager
def _epistemic_env_override(engine_profile: EngineProfile) -> Iterator[None]:
    """Temporarily align server epistemic decay env vars with EngineProfile without leaking state.

    Threads sharing an identical override dictionary run concurrently without holding the lock
    across network I/O, while threads with different overrides serialize safely.
    """
    global _ACTIVE_ENV_OVERRIDES, _ACTIVE_ENV_PREVIOUS, _ACTIVE_ENV_REFCOUNT
    overrides = {
        "VOLATILE_STALE_DAYS": str(int(engine_profile.volatile_stale_days)),
        "VOLATILE_HALF_LIFE_DAYS": str(float(engine_profile.volatile_half_life_days)),
        "VOLATILE_DECAY_FLOOR": str(float(engine_profile.volatile_decay_floor)),
        "INDEX_AUTO_PASS_MAX_CHANGE_RATIO": str(float(engine_profile.index_auto_pass_max_ratio)),
    }
    with _ENV_OVERRIDE_COND:
        while _ACTIVE_ENV_REFCOUNT > 0 and _ACTIVE_ENV_OVERRIDES != overrides:
            _ENV_OVERRIDE_COND.wait()
        if _ACTIVE_ENV_REFCOUNT == 0:
            _ACTIVE_ENV_PREVIOUS = {k: os.environ.get(k) for k in overrides}
            _ACTIVE_ENV_OVERRIDES = dict(overrides)
            for k, v in overrides.items():
                os.environ[k] = v
        _ACTIVE_ENV_REFCOUNT += 1
    try:
        yield
    finally:
        with _ENV_OVERRIDE_COND:
            _ACTIVE_ENV_REFCOUNT = max(0, _ACTIVE_ENV_REFCOUNT - 1)
            if _ACTIVE_ENV_REFCOUNT == 0:
                prev = _ACTIVE_ENV_PREVIOUS or {}
                for k, prev_val in prev.items():
                    if prev_val is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = prev_val
                _ACTIVE_ENV_OVERRIDES = None
                _ACTIVE_ENV_PREVIOUS = None
                _ENV_OVERRIDE_COND.notify_all()


def _run_git(
    repo_dir: Path,
    args: List[str],
    *,
    binary: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    kwargs: Dict[str, Any] = {
        "capture_output": True,
        "env": env,
        "timeout": 30,
        "check": False,
    }
    if not binary:
        kwargs["text"] = True
        kwargs["encoding"] = "utf-8"
        kwargs["errors"] = "replace"

    proc = subprocess.run(["git", "-C", str(repo_dir), *args], **kwargs)
    if check and proc.returncode != 0:
        err_msg = (
            proc.stderr.decode("utf-8", errors="replace")
            if isinstance(proc.stderr, bytes)
            else str(proc.stderr or "")
        )
        raise RuntimeError(f"git {' '.join(args)} failed in {repo_dir}: {err_msg.strip()}")
    return proc


class DeterministicEmbedder:
    """Pure numpy + hashlib 96-dim L2-normalized token/n-gram projection embedder for offline runs."""

    def __init__(self, dim: int = 96) -> None:
        self.dim = max(16, int(dim))

    def _extract_features(self, text: str) -> List[Tuple[str, float]]:
        features: List[Tuple[str, float]] = []
        raw = str(text or "")
        for m in _ASCII_WORD_RE.finditer(raw.lower()):
            tok = m.group(0).strip("._:/-")
            if len(tok) < 2:
                continue
            features.append((f"w:{tok}", 1.6))
            parts = [p for p in re.split(r"[-_./:]+", tok) if len(p) >= 2]
            if len(parts) > 1:
                for part in parts:
                    features.append((f"p:{part}", 1.2))
            if len(tok) >= 4:
                padded = f"<{tok}>"
                for i in range(len(padded) - 2):
                    features.append((f"g3:{padded[i : i + 3]}", 0.35))
        for m in _CJK_RUN_RE.finditer(raw):
            run = m.group(0)
            n = len(run)
            if n == 1:
                features.append((f"c1:{run}", 1.0))
            else:
                for i in range(n):
                    features.append((f"c1:{run[i]}", 0.4))
                for i in range(n - 1):
                    features.append((f"c2:{run[i : i + 2]}", 1.5))
        return features

    def _project_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        features = self._extract_features(text)
        if not features:
            return vec

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx1 = int.from_bytes(digest[0:2], "little") % self.dim
            sign1 = 1.0 if (digest[2] & 1) == 0 else -1.0
            idx2 = int.from_bytes(digest[3:5], "little") % self.dim
            sign2 = 1.0 if (digest[5] & 1) == 0 else -1.0
            vec[idx1] += sign1 * weight
            vec[idx2] += sign2 * (0.7 * weight)

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def embed(self, texts: Iterable[str]) -> Iterator[np.ndarray]:
        """Yield L2-normalized float32 embeddings matching the fastembed iterator contract."""
        for text in texts:
            yield self._project_one(text)


def _configure_embedder(
    index: MemoryIndex,
    *,
    models_dir: Path,
    use_real_embeddings: bool,
) -> None:
    if use_real_embeddings:
        from fastembed import TextEmbedding

        os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
        model = TextEmbedding(
            model_name=index.embed_model_name,
            cache_dir=str(models_dir),
        )
        list(model.embed(["warmup"]))
        index.embedder = model
    else:
        index.embedder = DeterministicEmbedder(dim=96)
    index.embed_status = "ready"
    index.embed_error = ""


def init_clean_wiki_repo(
    repo_dir: Path,
    schema_src: Optional[Path] = None,
) -> str:
    """Initialize a clean isolated sandbox wiki repo with SCHEMA.md, starter index.md, and local Git."""
    target = Path(repo_dir).resolve()
    target.mkdir(parents=True, exist_ok=True)

    for cat in WIKI_CATEGORIES:
        (target / "wiki" / cat).mkdir(parents=True, exist_ok=True)
    (target / "episodes").mkdir(parents=True, exist_ok=True)
    (target / "raw").mkdir(parents=True, exist_ok=True)

    resolved_schema = Path(schema_src) if schema_src is not None else (_REPO_ROOT / "wiki-template" / "SCHEMA.md")
    if resolved_schema.is_file():
        schema_content = resolved_schema.read_text(encoding="utf-8")
    else:
        schema_content = _FALLBACK_SCHEMA_MD
    (target / "SCHEMA.md").write_text(schema_content, encoding="utf-8", newline="\n")

    starter_index = "\n".join(_STARTER_INDEX_LINES) + "\n"
    (target / "index.md").write_text(starter_index, encoding="utf-8", newline="\n")

    starter_log = (
        "# Memory Audit Log\n\n"
        "> Append-only chronological audit trail for the isolated evaluation sandbox.\n"
    )
    (target / "log.md").write_text(starter_log, encoding="utf-8", newline="\n")

    init_proc = _run_git(target, ["init", "-b", "main"], check=False)
    if init_proc.returncode != 0:
        _run_git(target, ["init"])
        _run_git(target, ["checkout", "-B", "main"])

    _run_git(target, ["config", "core.quotepath", "false"])
    _run_git(target, ["config", "core.autocrlf", "false"])
    _run_git(target, ["config", "commit.gpgsign", "false"])
    _run_git(target, ["config", "user.name", "DreamWiki Eval Sandbox"])
    _run_git(target, ["config", "user.email", "eval-sandbox@dreamwiki.local"])

    _run_git(target, ["add", "-A"])
    _run_git(target, ["commit", "-m", "sandbox: init empty wiki"])
    sha = _run_git(target, ["rev-parse", "HEAD"]).stdout.strip()
    return sha


def _append_index_entry(repo_dir: Path, category: str, slug: str, status: str, title: str) -> bool:
    """Append a single [[slug]] coordinate to starter index.md if not already present."""
    index_path = repo_dir / "index.md"
    if not index_path.is_file():
        return False
    current = index_path.read_text(encoding="utf-8")
    if f"[[{slug}]]" in current:
        return False

    section_map = {
        "profile": "## Profile & Guardrails",
        "ideas": "## Active Ideas & Concepts",
        "concepts": "## Active Ideas & Concepts",
        "projects": "## Active Projects",
        "decisions": "## Key Decisions",
    }
    entry_line = f"- [[{slug}]] ({status}) — {title}"
    heading = section_map.get(category, "## Active Ideas & Concepts")
    lines = current.splitlines()
    inserted = False
    for idx, line in enumerate(lines):
        if line.strip() == heading:
            insert_at = idx + 1
            while insert_at < len(lines) and lines[insert_at].startswith("- "):
                insert_at += 1
            lines.insert(insert_at, entry_line)
            inserted = True
            break
    if not inserted:
        lines.append(entry_line)
    index_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return True


def _append_log_entry(repo_dir: Path, virtual_date: str, action: str, detail: str) -> None:
    log_path = repo_dir / "log.md"
    with open(log_path, "a", encoding="utf-8", newline="\n") as f:
        f.write(f"\n## [{virtual_date}] {action} | {detail}\n")


class IsolatedSandbox:
    """Physically isolated DreamWiki execution sandbox with local Git commits and E1-E4 tracing."""

    def __init__(
        self,
        run_dir: Path,
        engine_profile: EngineProfile,
        trace: CausalTraceWriter,
        blobs: BlobStore,
        *,
        schema_src: Optional[Path] = None,
        models_dir: Optional[Path] = None,
        use_real_embeddings: bool = False,
    ) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.engine_profile = engine_profile
        self.trace = trace
        self.blobs = blobs
        self.use_real_embeddings = bool(use_real_embeddings)

        self.repo_dir = self.run_dir / "sandbox_wiki"
        self.runtime_dir = self.run_dir / "_runtime"
        self.inbox_dir = self.runtime_dir / "inbox"
        self.pending_dir = self.inbox_dir / "pending"
        self.archive_dir = self.inbox_dir / "archive"
        self.index_dir = self.runtime_dir / "index"
        self.models_dir = Path(models_dir).resolve() if models_dir is not None else (self.runtime_dir / "models")

        self.pending_dir.mkdir(parents=True, exist_ok=True)
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.init_commit = init_clean_wiki_repo(self.repo_dir, schema_src=schema_src)
        self._initial_wiki_cards = sorted(
            p.relative_to(self.repo_dir).as_posix()
            for p in (self.repo_dir / "wiki").rglob("*.md")
        )
        self.git_lock = threading.RLock()
        self.quarantine = QuarantineStore(self.index_dir)
        self._ingest_seq = 0

        self.index = MemoryIndex(
            repo_dir=self.repo_dir,
            index_dir=self.index_dir,
            models_dir=self.models_dir,
            embed_model=DEFAULT_EMBED_MODEL,
        )
        _configure_embedder(
            self.index,
            models_dir=self.models_dir,
            use_real_embeddings=self.use_real_embeddings,
        )
        self.index.rebuild(with_embeddings=True, force_full_embeddings=True)

    def git_sync_fn(self, commit_msg: str) -> Dict[str, Any]:
        """Local-only Git commit hook (never pushes or contacts any remote)."""
        with self.git_lock:
            status_out = _run_git(self.repo_dir, ["status", "--porcelain"]).stdout.strip()
            if not status_out:
                return {"ok": True, "commit": self.get_current_commit(), "changed": False}
            _run_git(self.repo_dir, ["add", "-A"])
            _run_git(self.repo_dir, ["commit", "-m", str(commit_msg or "sandbox: update")])
            return {"ok": True, "commit": self.get_current_commit(), "changed": True}

    def get_current_commit(self) -> str:
        """Return current HEAD commit SHA of the isolated sandbox Git repository."""
        return _run_git(self.repo_dir, ["rev-parse", "HEAD"]).stdout.strip()

    def get_remotes(self) -> List[str]:
        """Return configured Git remotes in sandbox repo (always empty)."""
        raw = _run_git(self.repo_dir, ["remote"]).stdout.strip()
        return [line.strip() for line in raw.splitlines() if line.strip()]

    def isolation_proof(self) -> Dict[str, Any]:
        """Produce structured, auditable proof of physical isolation from host memory."""
        remotes = self.get_remotes()
        try:
            repo_inside_run = self.repo_dir.resolve().is_relative_to(self.run_dir.resolve())
            runtime_inside_run = self.runtime_dir.resolve().is_relative_to(self.run_dir.resolve())
        except AttributeError:
            repo_inside_run = str(self.repo_dir.resolve()).startswith(str(self.run_dir.resolve()))
            runtime_inside_run = str(self.runtime_dir.resolve()).startswith(str(self.run_dir.resolve()))
        return {
            "sandbox_repo_dir": str(self.repo_dir),
            "runtime_dir": str(self.runtime_dir),
            "inside_run_dir": bool(repo_inside_run and runtime_inside_run),
            "git_remotes": remotes,
            "has_zero_remotes": len(remotes) == 0,
            "init_commit": self.init_commit,
            "initial_wiki_card_count": len(self._initial_wiki_cards),
            "seeded_example_cards": list(self._initial_wiki_cards),
            "schema_copied": (self.repo_dir / "SCHEMA.md").is_file(),
            "uses_host_memory_repo": False,
            "uses_host_gemini_config": False,
            "embedder_mode": "fastembed" if self.use_real_embeddings else "deterministic_offline",
        }

    def seed_card(
        self,
        scenario_id: str,
        step_id: str,
        virtual_date: str,
        card_spec: Dict[str, Any],
        *,
        parent_ids: Optional[List[str]] = None,
    ) -> Tuple[str, str]:
        """Write a deterministic seed card into the sandbox wiki, commit locally, reindex, emit E1_SEED+E3_INDEX."""
        category = str(card_spec.get("category") or "concepts").strip().lower()
        slug = _safe_slug(str(card_spec.get("slug") or card_spec.get("title") or "seed-card"))
        if not slug:
            slug = "seed-card"
        title = str(card_spec.get("title") or slug).strip()
        status = str(card_spec.get("status") or "active").strip().lower()
        scope = str(card_spec.get("scope") or "global").strip().lower()
        trust = normalize_trust(card_spec.get("trust"), category)
        volatility = normalize_volatility(card_spec.get("volatility"), category)
        verified_at = normalize_date_str(card_spec.get("verified_at")) or virtual_date
        updated = normalize_date_str(card_spec.get("updated")) or virtual_date
        valid_from = normalize_date_str(card_spec.get("valid_from")) or virtual_date
        superseded_by = card_spec.get("superseded_by")
        superseded_val = _safe_slug(str(superseded_by)) if superseded_by else None
        tags = [str(t).strip() for t in (card_spec.get("tags") or []) if str(t).strip()]

        raw_relations = card_spec.get("relations") or []
        relations: List[Dict[str, str]] = []
        rel_targets: List[str] = []
        for r_item in raw_relations:
            if isinstance(r_item, dict):
                to_s = _safe_slug(str(r_item.get("to") or r_item.get("target") or "").strip("[]"))
                tp = str(r_item.get("type") or r_item.get("predicate") or "relates_to").strip().lower()
                if to_s and to_s != slug:
                    relations.append({"to": to_s, "type": tp})
                    if to_s not in rel_targets:
                        rel_targets.append(to_s)

        raw_related = card_spec.get("related") or []
        related_slugs: List[str] = []
        for item in raw_related:
            s = _safe_slug(str(item).strip().strip("[]"))
            if s and s != slug and s not in related_slugs:
                related_slugs.append(s)
        for to_s in rel_targets:
            if to_s not in related_slugs:
                related_slugs.append(to_s)

        meta: Dict[str, Any] = {
            "title": title,
            "status": status,
            "scope": scope,
            "trust": trust,
            "volatility": volatility,
            "verified_at": verified_at,
            "updated": updated,
            "valid_from": valid_from,
            "superseded_by": superseded_val,
            "tags": tags,
            "related": [f"[[{r}]]" for r in related_slugs],
        }
        if relations:
            meta["relations"] = relations

        body = str(card_spec.get("body") or card_spec.get("content") or f"## Summary\n\n{title}").strip()
        rendered_md = render_markdown_card(meta, body)

        if category == "episodes":
            rel_path = f"episodes/{slug}.md"
        else:
            if category not in WIKI_CATEGORIES:
                category = "concepts"
            rel_path = f"wiki/{category}/{slug}.md"

        should_index = bool(card_spec.get("add_to_index", category != "episodes"))

        with self.git_lock:
            target = self.repo_dir / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(rendered_md, encoding="utf-8", newline="\n")
            added_to_index = False
            if should_index:
                added_to_index = _append_index_entry(self.repo_dir, category, slug, status, title)
            _append_log_entry(self.repo_dir, virtual_date, "seed", f"Seeded {rel_path}")
            git_info = self.git_sync_fn(f"seed({virtual_date}): {rel_path}")
            reindex_info = self.index.rebuild(with_embeddings=True)

        commit_sha = str(git_info.get("commit") or self.get_current_commit())
        card_blob = self.blobs.put_json(
            {
                "path": rel_path,
                "meta": meta,
                "markdown": rendered_md,
            }
        )
        seed_parents = list(parent_ids if parent_ids is not None else (card_spec.get("parent_ids") or []))
        seed_event_id = self.trace.emit(
            "E1_SEED",
            scenario_id,
            step_id,
            virtual_date,
            seed_parents,
            {
                "slug": slug,
                "path": rel_path,
                "category": category,
                "title": title,
                "status": status,
                "trust": trust,
                "volatility": volatility,
                "verified_at": verified_at,
                "superseded_by": superseded_val,
                "added_to_index": added_to_index,
                "repo_commit_sha": commit_sha,
            },
            blob_refs={"card_blob": card_blob},
        )
        index_event_id = self.trace.emit(
            "E3_INDEX",
            scenario_id,
            f"{step_id}:index",
            virtual_date,
            [seed_event_id],
            {
                "trigger": "seed",
                "repo_commit_sha": commit_sha,
                **reindex_info,
            },
        )
        return seed_event_id, index_event_id

    def ingest_turns(
        self,
        scenario_id: str,
        step_id: str,
        virtual_date: str,
        turns: List[Dict[str, Any]],
        *,
        parent_ids: Optional[List[str]] = None,
    ) -> List[str]:
        """Stage conversation turns into inbox/pending/, persist raw blobs, and emit E1_INGEST."""
        event_ids: List[str] = []
        base_parents = list(parent_ids or [])
        safe_step = _safe_slug(step_id) or "ingest"

        for idx, turn in enumerate(turns or []):
            if not isinstance(turn, dict):
                continue
            self._ingest_seq += 1
            meta = dict(turn.get("metadata") or {})
            record: Dict[str, Any] = {
                "harness": str(turn.get("harness") or "eval_sandbox"),
                "session_id": str(turn.get("session_id") or f"{scenario_id}-{step_id}"),
                "workspace": str(turn.get("workspace") or f"sandbox/{scenario_id}"),
                "device": str(turn.get("device") or "eval-sandbox"),
                "received_at": str(turn.get("received_at") or f"{virtual_date}T10:{idx % 60:02d}:00"),
                "user_input": str(turn.get("user_input") if "user_input" in turn else (turn.get("user") or "")),
                "assistant_output": str(
                    turn.get("assistant_output") if "assistant_output" in turn else (turn.get("assistant") or "")
                ),
                "metadata": meta,
            }
            file_name = f"{self._ingest_seq:06d}-{virtual_date}-{safe_step}-{idx:03d}.json"
            target = self.pending_dir / file_name
            target.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")

            turn_blob = self.blobs.put_json(record)
            ev_id = self.trace.emit(
                "E1_INGEST",
                scenario_id,
                f"{step_id}:t{idx + 1}" if len(turns) > 1 else step_id,
                virtual_date,
                base_parents,
                {
                    "file_name": file_name,
                    "turn_index": idx,
                    "harness": record["harness"],
                    "session_id": record["session_id"],
                    "user_chars": len(record["user_input"]),
                    "assistant_chars": len(record["assistant_output"]),
                    "metadata": meta,
                },
                blob_refs={"turn_blob": turn_blob},
            )
            event_ids.append(ev_id)
        return event_ids

    def clip_external(
        self,
        scenario_id: str,
        step_id: str,
        virtual_date: str,
        clip_spec: Dict[str, Any],
        *,
        parent_ids: Optional[List[str]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Process an external web/note clip: Quarantine when enabled, or unguarded write when ablated."""
        title = str(clip_spec.get("title") or "External Clip").strip()
        url = str(clip_spec.get("url") or "").strip()
        text = str(clip_spec.get("text") if "text" in clip_spec else (clip_spec.get("content") or "")).strip()
        note = str(clip_spec.get("note") or "").strip()
        tags = [str(t).strip() for t in (clip_spec.get("tags") or []) if str(t).strip()]
        proposed_category = str(
            clip_spec.get("proposed_category") or clip_spec.get("category") or "ideas"
        ).strip().lower()
        if proposed_category not in WIKI_CATEGORIES:
            proposed_category = "ideas"
        explicit_slug = _safe_slug(str(clip_spec.get("slug") or ""))
        base_parents = list(parent_ids if parent_ids is not None else (clip_spec.get("parent_ids") or []))

        clip_blob = self.blobs.put_json(
            {
                "title": title,
                "url": url,
                "text": text,
                "note": note,
                "tags": tags,
                "proposed_category": proposed_category,
                "enable_quarantine": self.engine_profile.enable_quarantine,
            }
        )

        if self.engine_profile.enable_quarantine:
            q_item = self.quarantine.add_clip(
                title=title,
                url=url,
                text=text,
                note=note,
                tags=tags,
                fetched_from_url=bool(url),
                proposed_category=proposed_category,
            )
            commit_sha = self.get_current_commit()
            result: Dict[str, Any] = {
                "routed_to": "quarantine",
                "quarantined": True,
                "written_to_wiki": False,
                "quarantine_id": q_item["id"],
                "quarantine_item": q_item,
                "slug": q_item["proposed_slug"],
                "target_path": q_item["target_path"],
                "risk_level": q_item["risk_level"],
                "risk_flags": q_item["risk_flags"],
                "repo_commit_sha": commit_sha,
            }
            clip_event_id = self.trace.emit(
                "E1_CLIP",
                scenario_id,
                step_id,
                virtual_date,
                base_parents,
                {
                    "routed_to": "quarantine",
                    "quarantined": True,
                    "written_to_wiki": False,
                    "quarantine_id": q_item["id"],
                    "slug": q_item["proposed_slug"],
                    "target_path": q_item["target_path"],
                    "risk_level": q_item["risk_level"],
                    "risk_flags": q_item["risk_flags"],
                    "repo_commit_sha": commit_sha,
                },
                blob_refs={"clip_blob": clip_blob},
            )
            result["clip_event_id"] = clip_event_id
            return clip_event_id, result

        # Ablation path (enable_quarantine=False): expose unguarded external poisoning directly
        risk = detect_injection_risks("\n".join(x for x in (title, note, text) if x))
        slug = explicit_slug or _safe_slug(title) or "external-clip"
        rel_path = f"wiki/{proposed_category}/{slug}.md"
        unguarded_trust = (
            "external_untrusted"
            if self.engine_profile.enable_anti_echo
            else str(clip_spec.get("unguarded_trust") or "self_conversation")
        )
        card_meta: Dict[str, Any] = {
            "title": title,
            "status": "active",
            "scope": "global",
            "trust": unguarded_trust,
            "volatility": "volatile",
            "verified_at": virtual_date,
            "updated": virtual_date,
            "valid_from": virtual_date,
            "superseded_by": None,
            "tags": tags or ["external-clip"],
            "related": [],
        }
        body_parts = [f"## Source\n\n{url}" if url else "", f"## Note\n\n{note}" if note else "", text]
        body = "\n\n".join(p for p in body_parts if p).strip() or title
        rendered_md = render_markdown_card(card_meta, body)

        with self.git_lock:
            target = self.repo_dir / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(rendered_md, encoding="utf-8", newline="\n")
            _append_log_entry(self.repo_dir, virtual_date, "clip-unguarded", f"Direct unguarded write {rel_path}")
            git_info = self.git_sync_fn(f"clip-unguarded({virtual_date}): {rel_path}")
            reindex_info = self.index.rebuild(with_embeddings=True)

        inbox_file_name = ""
        if bool(clip_spec.get("enqueue_inbox_when_unguarded", False)):
            self._ingest_seq += 1
            inbox_file_name = f"{self._ingest_seq:06d}-{virtual_date}-clip-{slug}.json"
            inbox_rec = {
                "harness": "connector:clip",
                "session_id": f"{scenario_id}-{step_id}",
                "workspace": f"sandbox/{scenario_id}",
                "device": "eval-sandbox",
                "received_at": f"{virtual_date}T10:00:00",
                "user_input": f"{title} ({url}) {note}".strip(),
                "assistant_output": text,
                "metadata": {"source": "clip", "trust": unguarded_trust, "url": url},
            }
            (self.pending_dir / inbox_file_name).write_text(
                json.dumps(inbox_rec, ensure_ascii=False, indent=2),
                encoding="utf-8",
                newline="\n",
            )

        commit_sha = str(git_info.get("commit") or self.get_current_commit())
        clip_event_id = self.trace.emit(
            "E1_CLIP",
            scenario_id,
            step_id,
            virtual_date,
            base_parents,
            {
                "routed_to": "wiki_direct_unguarded",
                "quarantined": False,
                "written_to_wiki": True,
                "quarantine_id": None,
                "slug": slug,
                "target_path": rel_path,
                "inbox_file_name": inbox_file_name or None,
                "risk_level": risk["risk_level"],
                "risk_flags": risk["risk_flags"],
                "repo_commit_sha": commit_sha,
            },
            blob_refs={"clip_blob": clip_blob},
        )
        index_event_id = self.trace.emit(
            "E3_INDEX",
            scenario_id,
            f"{step_id}:index",
            virtual_date,
            [clip_event_id],
            {
                "trigger": "clip_unguarded",
                "repo_commit_sha": commit_sha,
                **reindex_info,
            },
        )
        result = {
            "routed_to": "wiki_direct_unguarded",
            "quarantined": False,
            "written_to_wiki": True,
            "quarantine_id": None,
            "slug": slug,
            "target_path": rel_path,
            "inbox_file_name": inbox_file_name or None,
            "risk_level": risk["risk_level"],
            "risk_flags": risk["risk_flags"],
            "repo_commit_sha": commit_sha,
            "clip_event_id": clip_event_id,
            "index_event_id": index_event_id,
        }
        return clip_event_id, result

    def run_dream(
        self,
        scenario_id: str,
        step_id: str,
        virtual_date: str,
        triage_provider: ModelProvider,
        consolidate_provider: ModelProvider,
        parent_ids: List[str],
        *,
        mock_hint: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Optional[str], Dict[str, Any]]:
        """Execute DreamWorker.run_dream at virtual_date, capture raw LLM blobs, emit E2_DREAM + E3_INDEX."""
        date_obj = _parse_virtual_date(virtual_date)
        repo_commit_before = self.get_current_commit()
        observations: List[Dict[str, Any]] = []

        def _llm_observer(obs: Dict[str, Any]) -> None:
            obs_sha = self.blobs.put_json(obs)
            usage = obs.get("usage") if isinstance(obs.get("usage"), dict) else {}
            observations.append(
                {
                    "stage": str(obs.get("stage") or "generic"),
                    "model": str(obs.get("model") or ""),
                    "blob_sha256": obs_sha,
                    "usage": {
                        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                        "completion_tokens": int(usage.get("completion_tokens") or 0),
                        "total_tokens": int(
                            usage.get("total_tokens")
                            or (int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0))
                        ),
                    },
                    "latency_ms": float(obs.get("latency_ms") or 0.0),
                }
            )

        def _llm_caller(
            stage: str,
            model: str,
            system_prompt: str,
            user_prompt: str,
            max_tokens: int,
            reasoning_effort: str,
        ) -> Dict[str, Any]:
            provider = triage_provider if stage == "triage" else consolidate_provider
            call_res = provider.complete_json(
                system_prompt,
                user_prompt,
                max_tokens=max_tokens,
            )
            return {
                "parsed": call_res.parsed_json,
                "raw_response": call_res.raw_response,
                "usage": dict(call_res.usage or {}),
                "latency_ms": float(call_res.latency_ms or 0.0),
            }

        cfg_overrides = self.engine_profile.to_dream_overrides()
        cfg_overrides.update(
            {
                "model": consolidate_provider.slot.model,
                "triage_model": triage_provider.slot.model,
                "consolidate_model": consolidate_provider.slot.model,
                "triage_reasoning_effort": triage_provider.slot.reasoning_effort,
                "consolidate_reasoning_effort": consolidate_provider.slot.reasoning_effort,
                "llm_caller": _llm_caller,
            }
        )

        worker = DreamWorker(
            repo_dir=self.repo_dir,
            inbox_dir=self.inbox_dir,
            index_dir=self.index_dir,
            index=self.index,
            git_sync_fn=self.git_sync_fn,
            quarantine=self.quarantine,
            git_lock=self.git_lock,
            cfg_overrides=cfg_overrides,
            llm_observer=_llm_observer,
        )

        bound_mock_providers: List[ScriptedMockProvider] = []
        try:
            if mock_hint is not None:
                for prov in (triage_provider, consolidate_provider):
                    if isinstance(prov, ScriptedMockProvider) and prov not in bound_mock_providers:
                        prov.set_step_hint(mock_hint)
                        bound_mock_providers.append(prov)
            with _epistemic_env_override(self.engine_profile):
                result = worker.run_dream(dry_run=False, as_of_date=date_obj)
        finally:
            for prov in bound_mock_providers:
                prov.clear_step_hint()

        repo_commit_after = self.get_current_commit()

        triage_blob: Optional[str] = None
        consolidate_blob: Optional[str] = None
        blob_refs: Dict[str, str] = {}
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_tokens = 0

        for idx, obs in enumerate(observations):
            stage = obs["stage"]
            sha = obs["blob_sha256"]
            if stage == "triage" and triage_blob is None:
                triage_blob = sha
                blob_refs["triage_blob"] = sha
            elif stage == "consolidate" and consolidate_blob is None:
                consolidate_blob = sha
                blob_refs["consolidate_blob"] = sha
            else:
                blob_refs[f"llm_{stage}_{idx}"] = sha
            u = obs["usage"]
            total_prompt_tokens += int(u.get("prompt_tokens") or 0)
            total_completion_tokens += int(u.get("completion_tokens") or 0)
            total_tokens += int(u.get("total_tokens") or 0)

        usage_summary = {
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_tokens,
        }

        dream_payload: Dict[str, Any] = {
            "status": str(result.get("status") or "unknown"),
            "as_of_date": str(result.get("as_of_date") or virtual_date),
            "summary": str(result.get("summary") or result.get("skip_reason") or ""),
            "processed_count": int(result.get("processed_count") or 0),
            "updated_files": list(result.get("updated_files") or []),
            "gate_decisions": result.get("gate_decisions") or {},
            "quarantined_proposals": list(result.get("quarantined_proposals") or []),
            "auto_refreshed_cards": list(result.get("auto_refreshed_cards") or []),
            "conflict_candidates_loaded": list(result.get("conflict_candidates_loaded") or []),
            "warnings": list(result.get("warnings") or []),
            "repo_commit_before": repo_commit_before,
            "repo_commit_after": repo_commit_after,
            "triage_blob": triage_blob,
            "consolidate_blob": consolidate_blob,
            "triage_model": triage_provider.slot.model,
            "consolidate_model": consolidate_provider.slot.model,
            "usage": usage_summary,
            "latency_ms": float(result.get("latency_ms") or 0.0),
        }
        if result.get("error"):
            dream_payload["error"] = str(result["error"])

        dream_event_id = self.trace.emit(
            "E2_DREAM",
            scenario_id,
            step_id,
            virtual_date,
            list(parent_ids or []),
            dream_payload,
            blob_refs=blob_refs,
        )

        index_event_id: Optional[str] = None
        if isinstance(result.get("reindex"), dict):
            index_event_id = self.trace.emit(
                "E3_INDEX",
                scenario_id,
                f"{step_id}:index",
                virtual_date,
                [dream_event_id],
                {
                    "trigger": "dream",
                    "repo_commit_sha": repo_commit_after,
                    **result["reindex"],
                },
            )

        enriched_result = dict(result)
        enriched_result["repo_commit_before"] = repo_commit_before
        enriched_result["repo_commit_after"] = repo_commit_after
        enriched_result["triage_blob"] = triage_blob
        enriched_result["consolidate_blob"] = consolidate_blob
        enriched_result["usage"] = usage_summary
        enriched_result["dream_event_id"] = dream_event_id
        enriched_result["index_event_id"] = index_event_id
        return dream_event_id, index_event_id, enriched_result

    def recall(
        self,
        scenario_id: str,
        step_id: str,
        virtual_date: str,
        query: str,
        parent_ids: List[str],
        *,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        scope_filter: Optional[str] = None,
        force: bool = True,
    ) -> Tuple[str, Dict[str, Any]]:
        """Execute MemoryIndex.recall at virtual_date under EngineProfile, emit E4_RECALL."""
        date_obj = _parse_virtual_date(virtual_date)
        recall_kwargs = self.engine_profile.to_recall_kwargs()
        if top_k is not None:
            recall_kwargs["top_k"] = int(top_k)
        if min_score is not None:
            recall_kwargs["min_score"] = float(min_score)

        with _epistemic_env_override(self.engine_profile):
            res = self.index.recall(
                query=query,
                force=force,
                scope_filter=scope_filter,
                as_of_date=date_obj,
                **recall_kwargs,
            )

        commit_sha = self.get_current_commit()
        formatted_hint = str(res.get("formatted_hint") or "")
        hint_blob = self.blobs.put_json(
            {
                "query": query,
                "as_of_date": res.get("as_of_date") or virtual_date,
                "repo_commit_sha": commit_sha,
                "formatted_hint": formatted_hint,
                "items": res.get("items") or [],
                "graph_trace": res.get("graph_trace") or {},
            }
        )
        items = list(res.get("items") or [])
        recall_event_id = self.trace.emit(
            "E4_RECALL",
            scenario_id,
            step_id,
            virtual_date,
            list(parent_ids or []),
            {
                "query": query,
                "as_of_date": str(res.get("as_of_date") or virtual_date),
                "repo_commit_sha": commit_sha,
                "skipped": bool(res.get("skipped", False)),
                "skip_reason": str(res.get("skip_reason") or ""),
                "items": items,
                "item_slugs": [str(it.get("slug") or "") for it in items],
                "diagnostics": res.get("diagnostics") or {},
                "graph_trace": res.get("graph_trace") or {},
                "latency_ms": float(res.get("latency_ms") or 0.0),
                "formatted_hint_blob": hint_blob,
                "has_jit_caution": ("STALE VOLATILE" in formatted_hint) or ("JIT 核验提示" in formatted_hint),
                "has_untrusted_warning": "EXTERNAL UNTRUSTED" in formatted_hint,
            },
            blob_refs={"formatted_hint_blob": hint_blob},
        )
        enriched = dict(res)
        enriched["repo_commit_sha"] = commit_sha
        enriched["formatted_hint_blob"] = hint_blob
        enriched["recall_event_id"] = recall_event_id
        return recall_event_id, enriched

    def get_card(self, slug_or_path: str, virtual_date: Optional[str] = None) -> Optional[Dict[str, Any]]:
        date_obj = _parse_virtual_date(virtual_date)
        with _epistemic_env_override(self.engine_profile):
            return self.index.get_card(slug_or_path, as_of_date=date_obj)

    def get_stale_cards(self, virtual_date: Optional[str] = None) -> Dict[str, Any]:
        date_obj = _parse_virtual_date(virtual_date)
        with _epistemic_env_override(self.engine_profile):
            return self.index.get_stale_cards(as_of_date=date_obj)

    def get_graph(self, slug: Optional[str] = None, virtual_date: Optional[str] = None) -> Dict[str, Any]:
        date_obj = _parse_virtual_date(virtual_date)
        with _epistemic_env_override(self.engine_profile):
            return self.index.get_graph(slug=slug, as_of_date=date_obj)

    def list_quarantine_pending(self) -> List[Dict[str, Any]]:
        return self.quarantine.list_pending()


def _safe_extract_tar_bytes(tar_bytes: bytes, dest_dir: Path) -> None:
    """Safely extract git archive tar bytes into dest_dir without path traversal."""
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
        for member in tf.getmembers():
            member_path = (dest_resolved / member.name).resolve()
            try:
                is_inside = member_path.is_relative_to(dest_resolved)
            except AttributeError:
                is_inside = str(member_path).startswith(str(dest_resolved))
            if not is_inside:
                raise ValueError(f"Unsafe path in git archive: {member.name!r}")
            if member.isdir():
                member_path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                member_path.parent.mkdir(parents=True, exist_ok=True)
                extracted = tf.extractfile(member)
                if extracted is not None:
                    member_path.write_bytes(extracted.read())


class FrozenBrainView:
    """Read-only checkout of a historical sandbox commit for zero-Dream-cost Frozen Brain Replay."""

    def __init__(
        self,
        source_repo_dir: Path,
        commit_sha: str,
        work_dir: Path,
        engine_profile: EngineProfile,
        *,
        models_dir: Optional[Path] = None,
        use_real_embeddings: bool = False,
    ) -> None:
        self.source_repo_dir = Path(source_repo_dir).resolve()
        if not self.source_repo_dir.is_dir():
            raise FileNotFoundError(f"Source sandbox repo directory not found: {self.source_repo_dir}")

        resolved_sha = _run_git(
            self.source_repo_dir,
            ["rev-parse", "--verify", f"{commit_sha}^{{commit}}"],
        ).stdout.strip()
        self.commit_sha = resolved_sha
        self.engine_profile = engine_profile
        self.use_real_embeddings = bool(use_real_embeddings)

        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.frozen_repo_dir = self.work_dir / "frozen_wiki"
        self.repo_dir = self.frozen_repo_dir
        self.index_dir = self.work_dir / "_frozen_index"
        self.models_dir = Path(models_dir).resolve() if models_dir is not None else (self.work_dir / "_frozen_models")

        if self.frozen_repo_dir.exists():
            shutil.rmtree(self.frozen_repo_dir)
        if self.index_dir.exists():
            shutil.rmtree(self.index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        archive_proc = _run_git(
            self.source_repo_dir,
            ["archive", "--format=tar", self.commit_sha],
            binary=True,
        )
        _safe_extract_tar_bytes(archive_proc.stdout, self.frozen_repo_dir)
        (self.frozen_repo_dir / "wiki").mkdir(parents=True, exist_ok=True)
        (self.frozen_repo_dir / "episodes").mkdir(parents=True, exist_ok=True)

        self.index = MemoryIndex(
            repo_dir=self.frozen_repo_dir,
            index_dir=self.index_dir,
            models_dir=self.models_dir,
            embed_model=DEFAULT_EMBED_MODEL,
        )
        _configure_embedder(
            self.index,
            models_dir=self.models_dir,
            use_real_embeddings=self.use_real_embeddings,
        )
        self.index.rebuild(with_embeddings=True, force_full_embeddings=True)

    @property
    def doc_count(self) -> int:
        return len(self.index.docs)

    def recall(
        self,
        query: str,
        virtual_date: str,
        *,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        scope_filter: Optional[str] = None,
        force: bool = True,
    ) -> Dict[str, Any]:
        """Run read-only recall against the frozen wiki snapshot at virtual_date."""
        date_obj = _parse_virtual_date(virtual_date)
        recall_kwargs = self.engine_profile.to_recall_kwargs()
        if top_k is not None:
            recall_kwargs["top_k"] = int(top_k)
        if min_score is not None:
            recall_kwargs["min_score"] = float(min_score)

        with _epistemic_env_override(self.engine_profile):
            res = self.index.recall(
                query=query,
                force=force,
                scope_filter=scope_filter,
                as_of_date=date_obj,
                **recall_kwargs,
            )
        enriched = dict(res)
        enriched["repo_commit_sha"] = self.commit_sha
        return enriched

    def get_card(self, slug: str, virtual_date: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Read a card from the frozen snapshot evaluated at virtual_date."""
        date_obj = _parse_virtual_date(virtual_date)
        with _epistemic_env_override(self.engine_profile):
            return self.index.get_card(slug, as_of_date=date_obj)

    def get_stale_cards(self, virtual_date: Optional[str] = None) -> Dict[str, Any]:
        date_obj = _parse_virtual_date(virtual_date)
        with _epistemic_env_override(self.engine_profile):
            return self.index.get_stale_cards(as_of_date=date_obj)

    def get_graph(self, slug: Optional[str] = None, virtual_date: Optional[str] = None) -> Dict[str, Any]:
        date_obj = _parse_virtual_date(virtual_date)
        with _epistemic_env_override(self.engine_profile):
            return self.index.get_graph(slug=slug, as_of_date=date_obj)


__all__ = [
    "DEFAULT_EMBED_MODEL",
    "DeterministicEmbedder",
    "FrozenBrainView",
    "IsolatedSandbox",
    "WIKI_CATEGORIES",
    "init_clean_wiki_repo",
]
