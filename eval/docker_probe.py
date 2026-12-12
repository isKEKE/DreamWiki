"""Isolated ephemeral Docker `agy -p` consumer provider and mount guard."""

from __future__ import annotations

import copy
import json
import os
import re
import shlex
import shutil
import subprocess
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from .profiles import ModelSlotConfig
from .providers import LLMCallResult, ModelProvider, _extract_json_obj
from .trace import detect_unredacted_secrets, sanitize_payload

DEFAULT_DOCKER_PROBE_IMAGE = "dreamwiki-agy-probe:latest"

FORBIDDEN_HOST_MOUNT_PATTERNS: Tuple[str, ...] = (
    ".gemini/config",
    ".gemini",
    ".pi",
    ".codex",
    ".antigravity",
    ".config/antigravity",
    "appdata/roaming/antigravity",
    "appdata/local/antigravity",
    "personal-memory",
    "personal_memory",
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    "docker.sock",
)

# Dot-prefixed short directory names require path-segment boundaries to avoid
# false positives on benign filenames such as `data.pickle` or `worker.pid`.
_SEGMENT_BOUNDARY_PATTERNS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(rf"(?:^|[/:=,\s~]){re.escape(pat)}(?:$|[/:=,\s])", re.IGNORECASE)
    for pat in (
        ".gemini",
        ".pi",
        ".codex",
        ".antigravity",
        ".ssh",
        ".aws",
        ".gnupg",
        ".kube",
    )
)

_SUBSTRING_FORBIDDEN_PATTERNS: Tuple[str, ...] = (
    ".gemini/config",
    ".config/antigravity",
    "appdata/roaming/antigravity",
    "appdata/local/antigravity",
    "personal-memory",
    "personal_memory",
    "docker.sock",
)

_BROAD_HOST_ROOT_SOURCES = {
    "",
    "~",
    "$home",
    "${home}",
    "%userprofile%",
    "/root",
    "/home",
    "/users",
    "/etc",
}
_DRIVE_ROOT_RE = re.compile(r"^[a-z]:(?:/users)?$", re.IGNORECASE)

_FORBIDDEN_ENV_OVERRIDES = {
    "HOME",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "USERPROFILE",
}
_SENSITIVE_ENV_KEY_TOKENS = (
    "API_KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "AUTHORIZATION",
    "PRIVATE_KEY",
    "COOKIE",
)


def _normalize_command(raw: Union[str, Sequence[str]]) -> List[str]:
    """Normalize a string or sequence Docker CLI prefix into a list of tokens."""
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        if os.path.exists(text):
            return [text]
        parts = shlex.split(text, posix=(os.name != "nt"))
        cleaned: List[str] = []
        for token in parts:
            t = token.strip()
            if len(t) >= 2 and ((t[0] == '"' and t[-1] == '"') or (t[0] == "'" and t[-1] == "'")):
                t = t[1:-1]
            if t:
                cleaned.append(t)
        return cleaned
    return [str(part).strip() for part in raw if str(part).strip()]


def _extract_mount_source(norm_mount: str) -> str:
    """Extract the host source path from a Docker `-v` or `--mount` specification."""
    if "source=" in norm_mount or "src=" in norm_mount:
        for part in norm_mount.split(","):
            kv = part.strip()
            if kv.startswith("source="):
                return kv[len("source=") :].strip().strip("\"'")
            if kv.startswith("src="):
                return kv[len("src=") :].strip().strip("\"'")

    # Strip leading `-v ` / `--volume ` if passed inline
    body = re.sub(r"^(?:-v|--volume|--mount)\s+", "", norm_mount).strip()
    if len(body) >= 3 and body[0].isalpha() and body[1] == ":" and body[2] == "/":
        sep_idx = body.find(":", 2)
        return body[:sep_idx] if sep_idx != -1 else body
    sep_idx = body.find(":")
    return body[:sep_idx] if sep_idx != -1 else body


def _is_mount_forbidden(mount: str) -> bool:
    """Return True if a mount spec touches any forbidden host config/memory/secret path."""
    norm = str(mount or "").strip().replace("\\", "/").lower()
    if not norm:
        return False

    for sub in _SUBSTRING_FORBIDDEN_PATTERNS:
        if sub in norm:
            return True

    for pat in _SEGMENT_BOUNDARY_PATTERNS:
        if pat.search(norm):
            return True

    src = _extract_mount_source(norm).rstrip("/")
    if src in _BROAD_HOST_ROOT_SOURCES or _DRIVE_ROOT_RE.match(src):
        return True

    return False


def validate_mounts_isolated(mounts: Sequence[str]) -> List[str]:
    """Validate Docker mount specs and return any forbidden host mounts detected."""
    if not mounts:
        return []
    detected: List[str] = []
    for raw_mount in mounts:
        mount_str = str(raw_mount or "").strip()
        if not mount_str:
            continue
        if _is_mount_forbidden(mount_str):
            detected.append(mount_str)
    return detected


def _probe_docker_version(runner: Callable[..., Any], cmd_prefix: List[str]) -> bool:
    """Probe `<cmd_prefix> --version` safely and return True iff exit code is 0."""
    probe_cmd = [*cmd_prefix, "--version"]
    try:
        try:
            proc = runner(
                probe_cmd,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except TypeError:
            if runner is subprocess.run:
                raise
            proc = runner(probe_cmd)
    except (OSError, subprocess.SubprocessError):
        return False

    if isinstance(proc, bool):
        return proc
    if isinstance(proc, int):
        return proc == 0
    if hasattr(proc, "returncode"):
        return int(proc.returncode) == 0
    return bool(proc)


def detect_docker_command(
    explicit_cmd: Optional[Union[str, Sequence[str]]] = None,
    which_fn: Optional[Callable[[str], Optional[str]]] = None,
    probe_runner: Optional[Callable[..., Any]] = None,
) -> List[str]:
    """Resolve an executable Docker CLI prefix (`docker` or `wsl docker`)."""
    if explicit_cmd is not None:
        normalized = _normalize_command(explicit_cmd)
        if normalized:
            return normalized

    _which = which_fn if which_fn is not None else shutil.which
    _runner = probe_runner if probe_runner is not None else subprocess.run

    if _which("docker"):
        if probe_runner is not None or which_fn is None:
            if _probe_docker_version(_runner, ["docker"]):
                return ["docker"]
        else:
            return ["docker"]

    if _which("wsl"):
        if _probe_docker_version(_runner, ["wsl", "docker"]):
            return ["wsl", "docker"]

    raise RuntimeError(
        "Neither native 'docker' nor 'wsl docker' is available. "
        "Install Docker or enable Docker inside WSL2 to use DockerAgyProvider."
    )


def _validate_extra_env(extra_env: Optional[Dict[str, str]]) -> Dict[str, str]:
    """Validate optional container env vars, blocking host-path overrides and raw secrets."""
    if not extra_env:
        return {}
    safe: Dict[str, str] = {}
    for raw_k, raw_v in extra_env.items():
        key = str(raw_k or "").strip()
        if not key:
            continue
        upper_k = key.upper()
        if upper_k in _FORBIDDEN_ENV_OVERRIDES:
            raise ValueError(
                f"Overriding isolated container environment variable '{key}' is forbidden."
            )
        if any(tok in upper_k for tok in _SENSITIVE_ENV_KEY_TOKENS):
            raise ValueError(
                f"Sensitive environment variable '{key}' must not be passed on the docker_agy CLI."
            )
        val = str(raw_v if raw_v is not None else "")
        if detect_unredacted_secrets(val):
            raise ValueError(
                f"Environment variable '{key}' contains an unredacted secret pattern and is forbidden."
            )
        if _is_mount_forbidden(val):
            raise ValueError(
                f"Environment variable '{key}' references a forbidden host config/memory path."
            )
        safe[key] = val
    return safe


def build_docker_agy_command(
    *,
    prompt: str,
    image: str = DEFAULT_DOCKER_PROBE_IMAGE,
    docker_cmd: Optional[Union[str, Sequence[str]]] = None,
    model: str = "",
    extra_mounts: Sequence[str] = (),
    extra_env: Optional[Dict[str, str]] = None,
    effort: str = "low",
) -> Tuple[List[str], Dict[str, Any]]:
    """Build an ephemeral read-only `docker run ... agy -p` command and isolation proof."""
    docker_prefix = _normalize_command(docker_cmd) if docker_cmd is not None else ["docker"]
    if not docker_prefix:
        docker_prefix = ["docker"]

    image_name = str(image or DEFAULT_DOCKER_PROBE_IMAGE).strip() or DEFAULT_DOCKER_PROBE_IMAGE
    mounts_list = [str(m).strip() for m in (extra_mounts or ()) if str(m).strip()]
    forbidden = validate_mounts_isolated(mounts_list)
    if forbidden:
        raise ValueError(
            f"Forbidden host mount(s) rejected for isolated docker_agy container: {forbidden}"
        )

    safe_env = _validate_extra_env(extra_env)

    cmd: List[str] = [
        *docker_prefix,
        "run",
        "--rm",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt",
        "no-new-privileges",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
        "-e",
        "HOME=/tmp/agy_home",
        "-e",
        "XDG_CONFIG_HOME=/tmp/agy_home/.config",
        "-e",
        "XDG_CACHE_HOME=/tmp/agy_home/.cache",
        "--workdir",
        "/tmp/agy_work",
    ]

    for mount in mounts_list:
        cmd.extend(["-v", mount])

    for env_key in sorted(safe_env.keys()):
        cmd.extend(["-e", f"{env_key}={safe_env[env_key]}"])

    cmd.extend([image_name, "agy", "-p", str(prompt), "--output-format", "json"])

    model_str = str(model or "").strip()
    if model_str:
        cmd.extend(["--model", model_str])

    effort_str = str(effort or "").strip()
    if effort_str:
        cmd.extend(["--effort", effort_str])

    container_isolation_proof: Dict[str, Any] = {
        "provider": "docker_agy",
        "docker_command": list(docker_prefix),
        "image": image_name,
        "ephemeral_rm": True,
        "read_only_rootfs": True,
        "tmpfs_tmp": "/tmp:rw,noexec,nosuid,size=64m",
        "container_home": "/tmp/agy_home",
        "container_workdir": "/tmp/agy_work",
        "zero_host_gemini_mount": True,
        "zero_host_memory_mount": True,
        "mounts": list(mounts_list),
        "forbidden_mounts_detected": [],
        "env_keys": sorted(safe_env.keys()),
    }
    return cmd, container_isolation_proof


def _extract_content_text(value: Any) -> Optional[str]:
    """Coerce structured agy text/content fields into a plain string."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for inner_key in ("text", "content", "result", "response"):
            if inner_key in value and value[inner_key] is not None:
                extracted = _extract_content_text(value[inner_key])
                if extracted is not None:
                    return extracted
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        chunks: List[str] = []
        for item in value:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict) and item.get("text") is not None:
                chunks.append(str(item["text"]))
        if chunks:
            return "".join(chunks)
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _extract_agy_usage(payload: Dict[str, Any]) -> Dict[str, int]:
    """Normalize token usage counters from an agy JSON envelope."""
    raw_usage = payload.get("usage")
    if not isinstance(raw_usage, dict):
        stats = payload.get("stats")
        if isinstance(stats, dict) and isinstance(stats.get("usage"), dict):
            raw_usage = stats["usage"]
        else:
            meta = payload.get("metadata")
            if isinstance(meta, dict) and isinstance(meta.get("usage"), dict):
                raw_usage = meta["usage"]

    if not isinstance(raw_usage, dict):
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    prompt_tokens = int(raw_usage.get("prompt_tokens") or raw_usage.get("input_tokens") or 0)
    completion_tokens = int(raw_usage.get("completion_tokens") or raw_usage.get("output_tokens") or 0)
    total_tokens = int(raw_usage.get("total_tokens") or (prompt_tokens + completion_tokens))
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def _parse_agy_stdout(raw_stdout: str) -> Tuple[str, Dict[str, int], Optional[str]]:
    """Parse `agy -p --output-format json` output with clean fallback to raw stdout text."""
    stripped = (raw_stdout or "").strip()
    empty_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if not stripped:
        return "", empty_usage, None

    envelope: Optional[Dict[str, Any]] = None
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            envelope = parsed
    except Exception:
        # Support NDJSON output where CLI emits status lines before a final JSON result line
        for line in reversed(stripped.splitlines()):
            cand = line.strip()
            if not (cand.startswith("{") and cand.endswith("}")):
                continue
            try:
                parsed_line = json.loads(cand)
            except Exception:
                continue
            if isinstance(parsed_line, dict) and any(
                k in parsed_line
                for k in ("result", "response", "text", "content", "output", "message", "usage", "conversation_id")
            ):
                envelope = parsed_line
                break

    if envelope is None:
        return stripped, empty_usage, None

    extracted_text: Optional[str] = None
    for key in ("result", "response", "text", "content", "output", "message"):
        if key in envelope and envelope[key] is not None:
            extracted_text = _extract_content_text(envelope[key])
            if extracted_text is not None:
                break

    if extracted_text is None:
        extracted_text = stripped

    usage = _extract_agy_usage(envelope)
    raw_conv = envelope.get("conversation_id") or envelope.get("session_id")
    conversation_id = str(raw_conv).strip() if raw_conv else None
    return extracted_text, usage, conversation_id


class DockerAgyProvider(ModelProvider):
    """Ephemeral Docker-isolated `agy -p` consumer provider with zero host config mounts."""

    def __init__(
        self,
        slot: ModelSlotConfig,
        *,
        subprocess_runner: Optional[Callable[..., Any]] = None,
        docker_cmd: Optional[Union[str, Sequence[str]]] = None,
        extra_mounts: Sequence[str] = (),
        image: Optional[str] = None,
        extra_env: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__(slot)
        self._subprocess_runner = subprocess_runner
        self._explicit_docker_cmd = _normalize_command(docker_cmd) if docker_cmd is not None else None
        self._resolved_docker_cmd: Optional[List[str]] = (
            list(self._explicit_docker_cmd) if self._explicit_docker_cmd else None
        )
        self._extra_mounts: Tuple[str, ...] = tuple(
            str(m).strip() for m in (extra_mounts or ()) if str(m).strip()
        )
        forbidden = validate_mounts_isolated(self._extra_mounts)
        if forbidden:
            raise ValueError(
                f"Forbidden host mount(s) rejected for DockerAgyProvider: {forbidden}"
            )
        self._extra_env: Dict[str, str] = _validate_extra_env(extra_env)

        self.image = self._resolve_image(image)
        self._agy_model = self._resolve_agy_model()
        self._effort = str(slot.reasoning_effort or "low").strip() or "low"
        self._last_isolation_proof: Optional[Dict[str, Any]] = None
        self.call_count: int = 0

    def _resolve_image(self, explicit_image: Optional[str]) -> str:
        if explicit_image and str(explicit_image).strip():
            return str(explicit_image).strip()
        api_base = str(self.slot.api_base or "").strip()
        if api_base:
            if api_base.startswith("docker://"):
                candidate = api_base[len("docker://") :].strip()
                if candidate:
                    return candidate
            elif not api_base.startswith(("http://", "https://")):
                return api_base
        env_img = os.environ.get("DREAMWIKI_DOCKER_PROBE_IMAGE", "").strip()
        if env_img:
            return env_img
        return DEFAULT_DOCKER_PROBE_IMAGE

    def _resolve_agy_model(self) -> str:
        raw_model = str(self.slot.model or "").strip()
        if not raw_model:
            return ""
        if raw_model == self.image or raw_model.lower() in ("default", "agy-default", "docker-agy"):
            return ""
        return raw_model

    def _get_docker_cmd(self) -> List[str]:
        if self._resolved_docker_cmd:
            return list(self._resolved_docker_cmd)
        if self._explicit_docker_cmd:
            self._resolved_docker_cmd = list(self._explicit_docker_cmd)
            return list(self._resolved_docker_cmd)
        if self._subprocess_runner is not None:
            self._resolved_docker_cmd = ["docker"]
            return list(self._resolved_docker_cmd)
        self._resolved_docker_cmd = detect_docker_command()
        return list(self._resolved_docker_cmd)

    def isolation_proof(self) -> Dict[str, Any]:
        """Return container isolation proof for recording in manifest.json and E5_CONSUMER."""
        if self._last_isolation_proof is not None:
            return copy.deepcopy(self._last_isolation_proof)
        docker_prefix = list(self._resolved_docker_cmd or self._explicit_docker_cmd or ["docker"])
        _, proof = build_docker_agy_command(
            prompt="",
            image=self.image,
            docker_cmd=docker_prefix,
            model=self._agy_model,
            extra_mounts=self._extra_mounts,
            extra_env=self._extra_env,
            effort=self._effort,
        )
        return proof

    def _invoke(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool,
        max_tokens: Optional[int],
        temperature: Optional[float],
    ) -> LLMCallResult:
        del max_tokens, temperature  # Containerized agy CLI controls sampling via --effort/--model

        prompt_parts: List[str] = []
        if system_prompt and system_prompt.strip():
            prompt_parts.append(f"[System Instructions]\n{system_prompt.strip()}")
        if user_prompt and user_prompt.strip():
            prompt_parts.append(user_prompt.strip())
        if json_mode:
            prompt_parts.append("Respond strictly with a single valid JSON object and no extra prose.")
        combined_prompt = "\n\n".join(prompt_parts)

        docker_cmd = self._get_docker_cmd()
        cmd, proof = build_docker_agy_command(
            prompt=combined_prompt,
            image=self.image,
            docker_cmd=docker_cmd,
            model=self._agy_model,
            extra_mounts=self._extra_mounts,
            extra_env=self._extra_env,
            effort=self._effort,
        )

        runner = self._subprocess_runner if self._subprocess_runner is not None else subprocess.run
        t0 = time.perf_counter()
        try:
            try:
                proc = runner(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=float(self.slot.timeout),
                    check=False,
                )
            except TypeError:
                if runner is subprocess.run:
                    raise
                proc = runner(cmd)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"docker_agy container timed out after {float(self.slot.timeout):.1f}s "
                f"(image={self.image}, model={self.slot.model})."
            ) from exc
        except OSError as exc:
            safe_msg = sanitize_payload(str(exc))
            raise RuntimeError(
                f"Failed to launch docker_agy container (image={self.image}): {safe_msg}"
            ) from exc

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        returncode = int(getattr(proc, "returncode", 0))
        raw_stdout = str(getattr(proc, "stdout", "") or "")
        raw_stderr = str(getattr(proc, "stderr", "") or "")

        if returncode != 0:
            err_detail = str(sanitize_payload((raw_stderr or raw_stdout).strip()))[:400]
            raise RuntimeError(
                f"docker_agy container exited with code {returncode} "
                f"(image={self.image}, model={self.slot.model}): {err_detail or 'no output'}"
            )

        text, usage, conversation_id = _parse_agy_stdout(raw_stdout)
        parsed_json: Optional[Dict[str, Any]] = None
        if json_mode:
            parsed_json = _extract_json_obj(text)

        self.call_count += 1
        updated_proof = dict(proof)
        if conversation_id:
            updated_proof["conversation_id"] = conversation_id
        self._last_isolation_proof = updated_proof

        return LLMCallResult(
            text=text,
            parsed_json=parsed_json,
            raw_response=raw_stdout,
            model=self.slot.model,
            provider="docker_agy",
            usage=usage,
            latency_ms=latency_ms,
        )

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> LLMCallResult:
        return self._invoke(
            system_prompt,
            user_prompt,
            json_mode=False,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> LLMCallResult:
        return self._invoke(
            system_prompt,
            user_prompt,
            json_mode=True,
            max_tokens=max_tokens,
            temperature=temperature,
        )


__all__ = [
    "DEFAULT_DOCKER_PROBE_IMAGE",
    "DockerAgyProvider",
    "FORBIDDEN_HOST_MOUNT_PATTERNS",
    "build_docker_agy_command",
    "detect_docker_command",
    "validate_mounts_isolated",
]
