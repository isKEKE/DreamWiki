#!/usr/bin/env python3
"""Unified zero-dependency lifecycle hook adapter for Antigravity (AGY), Codex CLI, and Claude Code.

DreamWiki v4.1 Coordinate-First + Compaction-Epoch-Aware thin client:
- Reads server URLs, min_score (default 0.62), recall_format (default 'pointer'),
  include_recent (default true), device, and optional Bearer token from:
    1. Environment variables: MEMORY_HUB_URLS, MEMORY_HUB_MIN_SCORE,
       MEMORY_HUB_RECALL_FORMAT, MEMORY_HUB_INCLUDE_RECENT, MEMORY_HUB_DEVICE,
       MEMORY_API_TOKEN
    2. User config file: ~/.memory-hub.json
    3. Fallback default: http://127.0.0.1:8788
- For AGY, SessionStart returns `{}` (eliminating 100% of subagent L0 leakage).
  Initial L0 + 72h recent pulse injection AND post-CHECKPOINT compaction-epoch
  recovery (resetting per-session dedup & turn recall bucket) are unified in
  PreInvocation.
- Bypasses OS HTTP proxies for private LAN / Tailscale URLs and degrades silently
  to `{}` on timeout so network hiccups never interrupt an agent session.
"""

import argparse
import datetime
import hashlib
import http.client
import json
import os
import re
import socket
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CLIENT_VERSION = "4.4.0"
CONNECT_TIMEOUT_SEC = 0.35
VERSION_DRIFT_COOLDOWN_SEC = 86400
USER_CONFIG_FILE = Path.home() / ".memory-hub.json"
STATE_FILE = Path(tempfile.gettempdir()) / "memory-hub-hook-state.json"
NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
L0_TAG = "<personal_memory_l0_index>"
PULSE_TAG = "<personal_memory_recent_pulse>"
BROWSER_CKPT_MARKER = "# Browser Session Checkpoint"
STATE_BUCKETS = ("recall", "ingest", "l0_ckpt", "l0_init", "seen_coords", "pulse_cursor", "version_check")


def _parse_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    raw = str(val).strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def _detect_device() -> str:
    """Detect a clean, privacy-safe local device identifier without hardcoded hostnames or IPs."""
    env_dev = os.environ.get("MEMORY_HUB_DEVICE", "").strip()
    if env_dev:
        return env_dev[:48]
    try:
        host = socket.gethostname().strip()
        if host:
            cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", host).strip("-").lower()
            if cleaned:
                return cleaned[:48]
    except Exception:
        pass
    return "unknown"


def _load_client_config() -> Tuple[List[str], float, str, str, bool, str, int, bool, List[str], str]:
    urls: List[str] = []
    min_score = 0.62
    api_token = ""
    recall_format = "pointer"
    include_recent = True
    device = ""
    pulse_delta_cooldown_sec = 900
    pulse_delta_enabled = False
    disabled_workspaces: List[str] = []
    pointer_include_raw = "never"

    if USER_CONFIG_FILE.exists():
        try:
            cfg = json.loads(USER_CONFIG_FILE.read_text(encoding="utf-8"))
            if isinstance(cfg, dict):
                if isinstance(cfg.get("urls"), list):
                    urls = [str(u).strip().rstrip("/") for u in cfg["urls"] if str(u).strip()]
                if cfg.get("min_score") is not None:
                    min_score = float(cfg["min_score"])
                if cfg.get("token"):
                    api_token = str(cfg["token"]).strip()
                if cfg.get("recall_format"):
                    rf = str(cfg["recall_format"]).strip().lower()
                    if rf in ("pointer", "excerpt"):
                        recall_format = rf
                if "include_recent" in cfg:
                    include_recent = _parse_bool(cfg.get("include_recent"), True)
                if cfg.get("device"):
                    device = str(cfg["device"]).strip()[:48]
                if cfg.get("pulse_delta_cooldown_sec") is not None:
                    pulse_delta_cooldown_sec = max(30, int(cfg["pulse_delta_cooldown_sec"]))
                if "pulse_delta_enabled" in cfg:
                    pulse_delta_enabled = _parse_bool(cfg.get("pulse_delta_enabled"), False)
                if isinstance(cfg.get("disabled_workspaces"), list):
                    disabled_workspaces = [str(w).strip() for w in cfg["disabled_workspaces"] if str(w).strip()]
                if cfg.get("include_raw"):
                    ir = str(cfg["include_raw"]).strip().lower()
                    if ir in ("auto", "always", "never"):
                        pointer_include_raw = ir
        except Exception:
            pass

    env_urls = os.environ.get("MEMORY_HUB_URLS", "").strip()
    if env_urls:
        urls = [u.strip().rstrip("/") for u in env_urls.split(",") if u.strip()]
    if os.environ.get("MEMORY_HUB_MIN_SCORE"):
        try:
            min_score = float(os.environ["MEMORY_HUB_MIN_SCORE"])
        except Exception:
            pass
    if os.environ.get("MEMORY_API_TOKEN", "").strip():
        api_token = os.environ["MEMORY_API_TOKEN"].strip()
    env_fmt = os.environ.get("MEMORY_HUB_RECALL_FORMAT", "").strip().lower()
    if env_fmt in ("pointer", "excerpt"):
        recall_format = env_fmt
    if os.environ.get("MEMORY_HUB_INCLUDE_RECENT") is not None:
        include_recent = _parse_bool(os.environ.get("MEMORY_HUB_INCLUDE_RECENT"), include_recent)
    if os.environ.get("MEMORY_HUB_DEVICE", "").strip():
        device = os.environ["MEMORY_HUB_DEVICE"].strip()[:48]
    if os.environ.get("MEMORY_HUB_PULSE_DELTA_COOLDOWN_SEC"):
        try:
            pulse_delta_cooldown_sec = max(30, int(os.environ["MEMORY_HUB_PULSE_DELTA_COOLDOWN_SEC"]))
        except Exception:
            pass
    if os.environ.get("MEMORY_HUB_PULSE_DELTA") is not None:
        pulse_delta_enabled = _parse_bool(os.environ.get("MEMORY_HUB_PULSE_DELTA"), pulse_delta_enabled)
    env_disabled = os.environ.get("MEMORY_HUB_DISABLED_WORKSPACES", "").strip()
    if env_disabled:
        disabled_workspaces = [w.strip() for w in env_disabled.split(",") if w.strip()]
    env_inc_raw = os.environ.get("MEMORY_HUB_INCLUDE_RAW", "").strip().lower()
    if env_inc_raw in ("auto", "always", "never"):
        pointer_include_raw = env_inc_raw

    if not urls:
        urls = ["http://127.0.0.1:8788"]
    if not device:
        device = _detect_device()
    return (
        urls,
        min_score,
        api_token,
        recall_format,
        include_recent,
        device,
        pulse_delta_cooldown_sec,
        pulse_delta_enabled,
        disabled_workspaces,
        pointer_include_raw,
    )


(
    BASE_URLS,
    MIN_SCORE,
    API_TOKEN,
    RECALL_FORMAT,
    INCLUDE_RECENT,
    DEVICE_NAME,
    PULSE_DELTA_COOLDOWN_SEC,
    PULSE_DELTA_ENABLED,
    DISABLED_WORKSPACES,
    POINTER_INCLUDE_RAW,
) = _load_client_config()


def _extract_workspace(data: Optional[Dict[str, Any]]) -> str:
    if not isinstance(data, dict):
        return ""
    ws_list = data.get("workspacePaths") or []
    if isinstance(ws_list, list) and ws_list:
        first = str(ws_list[0] or "").strip()
        if first:
            return first
    return str(data.get("cwd") or data.get("workspace") or "").strip()


def _is_workspace_disabled(workspace: str = "") -> bool:
    """Return True when hooks are silenced via env var, disabled_workspaces, or .dreamwiki-ignore."""
    if _parse_bool(os.environ.get("DREAMWIKI_HOOK_SILENT"), False):
        return True
    ws_raw = str(workspace or "").strip()
    if not ws_raw:
        return False

    ws_norm = ws_raw.replace("\\", "/").rstrip("/")
    ws_low = ws_norm.lower()
    ws_base = ws_norm.rsplit("/", 1)[-1].lower() if ws_norm else ""

    for pat in DISABLED_WORKSPACES:
        p_norm = str(pat or "").strip().replace("\\", "/").rstrip("/").lower()
        if not p_norm:
            continue
        if p_norm == ws_low or p_norm == ws_base or ws_low.startswith(p_norm + "/"):
            return True

    try:
        cur = Path(ws_raw)
        if cur.is_file():
            cur = cur.parent
        if cur.is_dir():
            for _ in range(4):
                if (cur / ".dreamwiki-ignore").exists():
                    return True
                if (cur / ".git").exists() or cur.parent == cur:
                    break
                cur = cur.parent
    except Exception:
        pass
    return False


def _http_json(
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 0.7,
    retry_on_read_timeout: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if API_TOKEN:
        headers["Authorization"] = f"Bearer {API_TOKEN}"
    if data is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"

    should_retry_read = (
        bool(retry_on_read_timeout)
        if retry_on_read_timeout is not None
        else (not (method.upper() == "POST" and path.startswith("/recall")))
    )
    read_timeout = max(0.1, float(timeout))
    connect_timeout = min(CONNECT_TIMEOUT_SEC, read_timeout)

    for base in BASE_URLS:
        parsed = urllib.parse.urlsplit(f"{base}{path}")
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            continue
        conn_cls = (
            http.client.HTTPSConnection
            if parsed.scheme == "https"
            else http.client.HTTPConnection
        )
        conn = conn_cls(parsed.hostname, port=parsed.port, timeout=connect_timeout)
        try:
            conn.connect()
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            continue

        try:
            if conn.sock is not None:
                conn.sock.settimeout(read_timeout)
            req_target = parsed.path or "/"
            if parsed.query:
                req_target = f"{req_target}?{parsed.query}"
            conn.request(method, req_target, body=data, headers=headers)
            resp = conn.getresponse()
            raw_bytes = resp.read()
            if 200 <= resp.status < 300:
                raw = raw_bytes.decode("utf-8", errors="replace")
                return json.loads(raw) if raw else {}
            continue
        except (TimeoutError, socket.timeout):
            if not should_retry_read:
                return None
            continue
        except Exception:
            continue
        finally:
            try:
                conn.close()
            except Exception:
                pass
    return None


def _load_state() -> Dict[str, Any]:
    try:
        if STATE_FILE.exists():
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for bucket in STATE_BUCKETS:
                    data.setdefault(bucket, {})
                return data
    except Exception:
        pass
    return {bucket: {} for bucket in STATE_BUCKETS}


def _save_state(state: Dict[str, Any]) -> None:
    try:
        for bucket in STATE_BUCKETS:
            b = state.get(bucket)
            if isinstance(b, dict) and len(b) > 80:
                keys = list(b.keys())[-80:]
                state[bucket] = {k: b[k] for k in keys}
        STATE_FILE.write_text(json.dumps(state), encoding="utf-8")
    except Exception:
        pass


def _read_tail_lines(
    path: Path,
    max_bytes: int = 1024 * 1024,
    max_lines: int = 600,
) -> Tuple[List[bytes], bool]:
    """Read up to the last `max_bytes` / `max_lines` from a JSONL transcript without full-file reads."""
    try:
        size = path.stat().st_size
        if size <= 0:
            return [], False
        with path.open("rb") as f:
            truncated = size > max_bytes
            if truncated:
                f.seek(size - max_bytes)
            chunk = f.read()
    except OSError:
        return [], False

    lines = chunk.splitlines()
    if truncated and lines:
        # First line may start mid-record after seek
        lines = lines[1:]
    if max_lines > 0 and len(lines) > max_lines:
        lines = lines[-max_lines:]
        truncated = True
    return lines, truncated


def _extract_text_from_value(val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, dict):
        if str(val.get("type") or "").lower() in ("tool_use", "tool_result", "thinking"):
            return ""
        for k in ("text", "content"):
            inner = _extract_text_from_value(val.get(k))
            if inner:
                return inner
        return ""
    if isinstance(val, list):
        parts: List[str] = []
        for item in val:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                if str(item.get("type") or "").lower() in ("tool_use", "tool_result", "thinking"):
                    continue
                t = _extract_text_from_value(item.get("text") if item.get("text") is not None else item.get("content"))
                if t:
                    parts.append(t)
        return "\n".join(parts).strip()
    return ""


def _is_browser_checkpoint(obj: Dict[str, Any]) -> bool:
    """Return True when a CHECKPOINT record belongs to AGY's browser subagent."""
    return (
        BROWSER_CKPT_MARKER in str(obj.get("content") or "")
        or BROWSER_CKPT_MARKER in str(obj.get("summary") or "")
    )


def _scan_exchange_with_meta(lines: List[bytes]) -> Tuple[str, str, Optional[int]]:
    last_user = ""
    last_assistant = ""
    last_user_step: Optional[int] = None
    for raw_ln in reversed(lines):
        if last_user and last_assistant:
            break
        try:
            obj = json.loads(raw_ln.decode("utf-8", errors="replace"))
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue

        entry_type = str(obj.get("type") or "").strip().upper()
        if entry_type in ("CHECKPOINT", "SYSTEM_MESSAGE"):
            continue

        msg_obj = obj.get("message") if isinstance(obj.get("message"), dict) else {}
        role = str(
            obj.get("role")
            or msg_obj.get("role")
            or obj.get("type")
            or (obj.get("payload") or {}).get("role")
            or ""
        ).lower()
        if "system" in role or "checkpoint" in role:
            continue

        text = ""
        for k in ("text", "content", "message", "response"):
            text = _extract_text_from_value(obj.get(k))
            if text:
                break
        if not text and isinstance(obj.get("payload"), dict):
            for k in ("content", "text", "message"):
                text = _extract_text_from_value(obj["payload"].get(k))
                if text:
                    break
        if not text:
            continue

        if not last_assistant and any(k in role for k in ("assistant", "model", "planner")):
            last_assistant = text[:6000]
        elif not last_user and "user" in role:
            last_user = text[:4000]
            step_val = obj.get("step_index")
            if isinstance(step_val, int) and not isinstance(step_val, bool):
                last_user_step = step_val
    return last_user, last_assistant, last_user_step


def _scan_exchange_from_lines(lines: List[bytes]) -> Tuple[str, str]:
    last_user, last_assistant, _ = _scan_exchange_with_meta(lines)
    return last_user, last_assistant


def _extract_last_exchange_with_meta(transcript_path: str) -> Tuple[str, str, Optional[int]]:
    """Reverse-scan transcript tail beyond 60 lines so 90-250+ step turns never lose USER_INPUT."""
    if not transcript_path:
        return "", "", None
    p = Path(transcript_path)
    if not p.is_file():
        return "", "", None

    lines, truncated = _read_tail_lines(p, max_bytes=2 * 1024 * 1024, max_lines=1200)
    last_user, last_assistant, last_user_step = _scan_exchange_with_meta(lines)
    if (not last_user or not last_assistant) and truncated:
        wider_lines, _ = _read_tail_lines(p, max_bytes=8 * 1024 * 1024, max_lines=4000)
        w_user, w_asst, w_step = _scan_exchange_with_meta(wider_lines)
        if not last_user and w_user:
            last_user = w_user
            last_user_step = w_step
        last_assistant = last_assistant or w_asst
    return last_user, last_assistant, last_user_step


def _extract_last_exchange(transcript_path: str) -> Tuple[str, str]:
    """Reverse-scan transcript tail beyond 60 lines so 90-250+ step turns never lose USER_INPUT."""
    last_user, last_assistant, _ = _extract_last_exchange_with_meta(transcript_path)
    return last_user, last_assistant


def _compute_turn_key(user_input: str, user_step: Optional[int] = None) -> str:
    """Build a deterministic per-turn key so async subagent wakeups overwrite in-place."""
    norm_u = re.sub(r"\s+", " ", (user_input or "").strip())
    if not norm_u:
        return ""
    step_part = str(user_step) if (isinstance(user_step, int) and not isinstance(user_step, bool)) else ""
    raw = f"{step_part}|{norm_u[:2000]}"
    return "turn-" + hashlib.sha1(raw.encode("utf-8", errors="replace")).hexdigest()[:16]


def _parse_semver(ver: str) -> Optional[Tuple[int, ...]]:
    """Parse a semantic version string (e.g. '4.3.0' or 'v4.4.0-rc1') into a comparable int tuple."""
    raw = str(ver or "").strip().lstrip("vV")
    m = re.match(r"^(\d+(?:\.\d+)*)", raw)
    if not m:
        return None
    parts = [int(p) for p in m.group(1).split(".")]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def _maybe_build_drift_notice(server_version: str, state: Dict[str, Any]) -> Tuple[str, bool]:
    """Compare server client_version against local CLIENT_VERSION with 24h cooldown (zero extra RTT)."""
    sv = _parse_semver(server_version)
    cv = _parse_semver(CLIENT_VERSION)
    if sv is None or cv is None or sv <= cv:
        return "", False

    vc = state.setdefault("version_check", {})
    now_ts = int(time.time())
    last_warn_ts = int(vc.get("last_warn_ts") or 0)
    last_server_ver = str(vc.get("last_server_version") or "")
    if last_server_ver == server_version and (now_ts - last_warn_ts) < VERSION_DRIFT_COOLDOWN_SEC:
        return "", False

    vc["last_warn_ts"] = now_ts
    vc["last_server_version"] = server_version
    vc["client_version"] = CLIENT_VERSION
    base_url = BASE_URLS[0] if BASE_URLS else "http://127.0.0.1:8788"
    notice = (
        f"[DreamWiki Client Update] Local mem_hook.py ({CLIENT_VERSION}) lags server ({server_version}); "
        f"upgrade: curl -fsSL {base_url}/client/mem_hook.py -o ~/.gemini/config/memory-hub/mem_hook.py"
    )
    return notice, True


def _format_l0_block(content: str, recent_pulse: str = "", drift_notice: str = "") -> str:
    parts = [
        "<personal_memory_l0_index>",
        content.strip(),
        "</personal_memory_l0_index>",
    ]
    if recent_pulse and recent_pulse.strip():
        parts.append(PULSE_TAG)
        parts.append(recent_pulse.strip())
        parts.append("</personal_memory_recent_pulse>")
    parts.append(
        "(Loaded from the user's self-hosted Personal Memory Hub. Use memory-hub MCP tools if deeper detail is needed.)"
    )
    if drift_notice and drift_notice.strip():
        parts.append(drift_notice.strip())
    return "\n".join(parts)


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _fetch_l0_package_with_meta(
    state: Optional[Dict[str, Any]] = None,
    workspace: str = "",
) -> Tuple[str, str, bool]:
    params: List[str] = []
    if INCLUDE_RECENT:
        params.append("include_recent=true")
    ws_clean = str(workspace or "").strip()
    if ws_clean:
        params.append("workspace=" + urllib.parse.quote(ws_clean, safe=""))
    path = "/l0-index?" + "&".join(params) if params else "/l0-index"
    res = _http_json("GET", path, timeout=0.6)
    content = str((res or {}).get("content") or "").strip()
    if not content:
        return "", "", False
    recent_pulse = str((res or {}).get("recent_pulse") or "").strip() if INCLUDE_RECENT else ""
    cursor = str((res or {}).get("recent_pulse_cursor") or "").strip() if INCLUDE_RECENT else ""
    server_ver = str((res or {}).get("client_version") or "").strip()
    drift_notice = ""
    vc_dirty = False
    if server_ver and state is not None:
        drift_notice, vc_dirty = _maybe_build_drift_notice(server_ver, state)
    return _format_l0_block(content, recent_pulse, drift_notice=drift_notice), cursor, vc_dirty


def _fetch_l0_package_with_cursor() -> Tuple[str, str]:
    block, cursor, _ = _fetch_l0_package_with_meta(state=None)
    return block, cursor


def _fetch_l0_package() -> str:
    block, _ = _fetch_l0_package_with_cursor()
    return block


def _do_session_start(harness: str, data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    workspace = _extract_workspace(data)
    if _is_workspace_disabled(workspace):
        return {}
    # AGY triggers SessionStart for every subagent/Swarm worker as well; defer AGY L0
    # injection to PreInvocation (only when a real human lastUserInput exists).
    if harness == "agy":
        return {}
    state = _load_state()
    block, cursor, vc_dirty = _fetch_l0_package_with_meta(state=state, workspace=workspace)
    state_dirty = vc_dirty
    if block and INCLUDE_RECENT and isinstance(data, dict):
        conv_id = str(
            data.get("conversationId")
            or data.get("session_id")
            or data.get("sessionId")
            or ""
        ).strip()
        if conv_id:
            key = f"{harness}:{conv_id}"
            state.setdefault("pulse_cursor", {})[key] = {
                "cursor": cursor or _utc_now_iso(),
                "last_check_ts": int(time.time()),
            }
            state_dirty = True
    if state_dirty:
        _save_state(state)
    if not block:
        return {}
    return {
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": block,
        }
    }


def _transcript_has_l0(transcript_path: str) -> bool:
    """Check whether the active transcript already contains an injected SYSTEM_MESSAGE L0 block."""
    if not transcript_path:
        return False
    p = Path(transcript_path)
    if not p.is_file():
        return False

    lines, _ = _read_tail_lines(p, max_bytes=1024 * 1024, max_lines=600)
    l0_bytes = L0_TAG.encode("utf-8")
    for ln in reversed(lines):
        if b'"CHECKPOINT"' in ln:
            try:
                obj = json.loads(ln.decode("utf-8", errors="replace"))
                if (
                    isinstance(obj, dict)
                    and obj.get("type") == "CHECKPOINT"
                    and not _is_browser_checkpoint(obj)
                ):
                    return False
            except Exception:
                pass
        if b'"SYSTEM_MESSAGE"' not in ln or l0_bytes not in ln:
            continue
        try:
            obj = json.loads(ln.decode("utf-8", errors="replace"))
        except Exception:
            continue
        if (
            isinstance(obj, dict)
            and obj.get("type") == "SYSTEM_MESSAGE"
            and L0_TAG in str(obj.get("content") or "")
        ):
            return True
    return False


def _find_unrecovered_checkpoint(transcript_path: str) -> Optional[int]:
    """Return latest CHECKPOINT step_index if L0 index is missing after it, else None.

    Uses bounded tail-scanning so multi-MB transcripts avoid full-file read_bytes()
    on every PreInvocation step.
    """
    if not transcript_path:
        return None
    p = Path(transcript_path)
    if not p.is_file():
        return None

    lines, _ = _read_tail_lines(p, max_bytes=1024 * 1024, max_lines=600)
    if not lines:
        return None

    last_ckpt_idx: Optional[int] = None
    last_ckpt_step: Optional[int] = None

    for idx in range(len(lines) - 1, -1, -1):
        ln = lines[idx]
        if b'"CHECKPOINT"' not in ln:
            continue
        try:
            obj = json.loads(ln.decode("utf-8", errors="replace"))
        except Exception:
            continue
        if isinstance(obj, dict) and obj.get("type") == "CHECKPOINT":
            if _is_browser_checkpoint(obj):
                continue
            last_ckpt_idx = idx
            step_val = obj.get("step_index")
            last_ckpt_step = (
                step_val
                if isinstance(step_val, int) and not isinstance(step_val, bool)
                else idx
            )
            break

    if last_ckpt_idx is None or last_ckpt_step is None:
        return None

    l0_bytes = L0_TAG.encode("utf-8")
    for ln in lines[last_ckpt_idx + 1 :]:
        if b'"SYSTEM_MESSAGE"' not in ln or l0_bytes not in ln:
            continue
        try:
            obj = json.loads(ln.decode("utf-8", errors="replace"))
        except Exception:
            continue
        if (
            isinstance(obj, dict)
            and obj.get("type") == "SYSTEM_MESSAGE"
            and L0_TAG in str(obj.get("content") or "")
        ):
            return None

    return last_ckpt_step


def _maybe_inject_l0_agy(
    harness: str,
    event_name: str,
    data: Dict[str, Any],
    key: str,
    state: Dict[str, Any],
    user_input: str,
) -> Tuple[str, bool, bool]:
    """Unified AGY L0 + 72h pulse manager: lazy first-turn injection & CHECKPOINT epoch recovery.

    Returns (l0_block, state_dirty, epoch_reset).
    - When a new CHECKPOINT compaction epoch is detected (including mid-turn invocationNum > 0),
      atomically restores L0 + 72h pulse AND resets seen_coords + recall_bucket for this session.
    - When no CHECKPOINT is pending, lazily injects L0 + 72h pulse ONCE on the first human turn
      (requiring non-empty user_input so subagents/Swarm workers receive zero L0 injection).
    """
    if harness != "agy" or event_name != "PreInvocation":
        return "", False, False

    transcript_path = str(data.get("transcriptPath") or data.get("transcript_path") or "")
    workspace = _extract_workspace(data)

    # 1. Compaction-epoch recovery takes precedence (works even if invocationNum > 0 or lastUserInput == "")
    ckpt_step = _find_unrecovered_checkpoint(transcript_path)
    if ckpt_step is not None:
        l0_bucket = state.setdefault("l0_ckpt", {})
        prev_step = l0_bucket.get(key)
        if (
            isinstance(prev_step, int)
            and not isinstance(prev_step, bool)
            and prev_step >= ckpt_step
        ):
            return "", False, False

        block, cursor, _ = _fetch_l0_package_with_meta(state=state, workspace=workspace)
        if not block:
            return "", False, False

        now_ts = int(time.time())
        l0_bucket[key] = ckpt_step
        state.setdefault("l0_init", {})[key] = now_ts
        # Reset dedup, current-turn recall bucket, and pulse_cursor for the new compaction epoch
        state.setdefault("seen_coords", {}).pop(key, None)
        state.setdefault("recall", {}).pop(key, None)
        if INCLUDE_RECENT:
            state.setdefault("pulse_cursor", {})[key] = {
                "cursor": cursor or _utc_now_iso(),
                "last_check_ts": now_ts,
            }
        else:
            state.setdefault("pulse_cursor", {}).pop(key, None)
        return block, True, True

    # 2. Lazy first-turn L0 + 72h pulse injection strictly gated on human user_input
    if not user_input:
        return "", False, False

    l0_init = state.setdefault("l0_init", {})
    if key in l0_init:
        return "", False, False

    if _transcript_has_l0(transcript_path):
        now_ts = int(time.time())
        l0_init[key] = now_ts
        if INCLUDE_RECENT and key not in state.setdefault("pulse_cursor", {}):
            state["pulse_cursor"][key] = {
                "cursor": _utc_now_iso(),
                "last_check_ts": now_ts,
            }
        return "", True, False

    block, cursor, _ = _fetch_l0_package_with_meta(state=state, workspace=workspace)
    if not block:
        return "", False, False

    now_ts = int(time.time())
    l0_init[key] = now_ts
    if INCLUDE_RECENT:
        state.setdefault("pulse_cursor", {})[key] = {
            "cursor": cursor or _utc_now_iso(),
            "last_check_ts": now_ts,
        }
    return block, True, False


def _do_recall(harness: str, event_name: str, data: Dict[str, Any]) -> Dict[str, Any]:
    workspace = _extract_workspace(data)
    if _is_workspace_disabled(workspace):
        return {}
    conv_id = str(
        data.get("conversationId")
        or data.get("session_id")
        or data.get("sessionId")
        or f"{harness}-default"
    )
    key = f"{harness}:{conv_id}"
    state = _load_state()
    state_dirty = False
    inject_steps: List[Dict[str, Any]] = []

    user_input = str(
        data.get("lastUserInput")
        or data.get("prompt")
        or data.get("user_prompt")
        or data.get("userPrompt")
        or ""
    ).strip()

    l0_block, l0_dirty, _epoch_reset = _maybe_inject_l0_agy(
        harness, event_name, data, key, state, user_input
    )
    if l0_block:
        inject_steps.append({"systemMessage": {"systemMessage": l0_block}})
    if l0_dirty:
        state_dirty = True

    hint = ""
    if user_input:
        digest = hashlib.sha1(user_input.encode("utf-8", errors="replace")).hexdigest()[:16]
        recall_bucket = state.setdefault("recall", {})
        if recall_bucket.get(key) != digest:
            recall_bucket[key] = digest
            _save_state(state)
            state_dirty = False

            seen_bucket = state.setdefault("seen_coords", {})
            seen_entry = seen_bucket.get(key)
            if not isinstance(seen_entry, dict):
                seen_entry = {"slugs": [], "raw_refs": []}
            exclude_slugs = [str(s) for s in (seen_entry.get("slugs") or []) if s][-40:]
            exclude_raw_refs = [str(r) for r in (seen_entry.get("raw_refs") or []) if r][-40:]

            recall_payload: Dict[str, Any] = {
                "query": user_input,
                "top_k": 2 if RECALL_FORMAT == "pointer" else 3,
                "min_score": MIN_SCORE,
                "harness": "antigravity" if harness == "agy" else harness,
                "workspace": workspace,
                "device": DEVICE_NAME,
                "session_id": conv_id,
                "exclude_session_id": conv_id,
                "exclude_slugs": exclude_slugs,
                "exclude_raw_refs": exclude_raw_refs,
                "recall_format": RECALL_FORMAT,
            }
            if RECALL_FORMAT == "pointer":
                recall_payload["include_raw"] = POINTER_INCLUDE_RAW

            pulse_bucket = state.setdefault("pulse_cursor", {})
            p_entry = pulse_bucket.get(key)
            now_ts = int(time.time())
            sent_pulse_since = False
            if (
                PULSE_DELTA_ENABLED
                and INCLUDE_RECENT
                and not l0_block
                and isinstance(p_entry, dict)
                and str(p_entry.get("cursor") or "").strip()
                and (now_ts - int(p_entry.get("last_check_ts") or 0)) >= PULSE_DELTA_COOLDOWN_SEC
            ):
                recall_payload["pulse_since"] = str(p_entry["cursor"]).strip()
                p_entry["last_check_ts"] = now_ts
                sent_pulse_since = True
                state_dirty = True

            res = _http_json(
                "POST",
                "/recall",
                payload=recall_payload,
                timeout=0.8,
            )
            hint = str((res or {}).get("formatted_hint") or "").strip()

            if sent_pulse_since and isinstance(res, dict):
                new_cursor = str(res.get("pulse_cursor") or "").strip()
                if new_cursor:
                    p_entry["cursor"] = new_cursor
                    state_dirty = True
                delta_line = str(res.get("pulse_delta") or "").strip()
                if delta_line:
                    # Keep strictly 1 line [Pulse Delta] piggybacked on recall without touching L0 prefix
                    first_delta = delta_line.splitlines()[0].strip()
                    hint = f"{hint}\n{first_delta}" if hint else first_delta

            # Persist newly surfaced coordinates into the current epoch's dedup bucket
            if isinstance(res, dict):
                new_slugs = [
                    str(it.get("slug")).strip()
                    for it in (res.get("items") or [])
                    if isinstance(it, dict) and str(it.get("slug") or "").strip()
                ]
                new_raw_refs = [
                    str(rit.get("turn_uid") or rit.get("chunk_id") or "").strip()
                    for rit in (res.get("raw_items") or [])
                    if isinstance(rit, dict)
                    and str(rit.get("turn_uid") or rit.get("chunk_id") or "").strip()
                ]
                if new_slugs or new_raw_refs:
                    merged_slugs = list(dict.fromkeys(exclude_slugs + new_slugs))[-60:]
                    merged_refs = list(dict.fromkeys(exclude_raw_refs + new_raw_refs))[-60:]
                    seen_bucket[key] = {"slugs": merged_slugs, "raw_refs": merged_refs}
                    state_dirty = True

    if state_dirty:
        _save_state(state)

    if harness == "agy":
        if hint:
            inject_steps.append({"systemMessage": {"systemMessage": hint}})
        return {"injectSteps": inject_steps} if inject_steps else {}

    if not hint:
        return {}
    return {
        "hookSpecificOutput": {
            "hookEventName": event_name,
            "additionalContext": hint,
        }
    }


def _do_stop(harness: str, data: Dict[str, Any]) -> Dict[str, Any]:
    workspace = _extract_workspace(data)
    if _is_workspace_disabled(workspace):
        return {}
    if data.get("continuationActive") or data.get("stop_hook_active"):
        return {}
    reason = str(data.get("terminationReason") or "")
    if harness == "agy" and reason and reason not in ("NO_TOOL_CALL", "INJECTED_RESPONSE"):
        return {}

    transcript_path = str(data.get("transcriptPath") or data.get("transcript_path") or "")
    t_user, t_assistant, t_user_step = _extract_last_exchange_with_meta(transcript_path)
    user_input = str(
        data.get("lastUserInput")
        or data.get("prompt")
        or data.get("user_prompt")
        or t_user
        or ""
    ).strip()
    assistant_output = str(
        data.get("last_assistant_message")
        or data.get("lastAssistantMessage")
        or t_assistant
        or ""
    ).strip()

    # AGY subagent / Swarm sessions never contain a real human USER_INPUT; block Stop ingest.
    if harness == "agy" and not user_input:
        return {}

    if len(user_input) < 4 and len(assistant_output) < 20:
        return {}

    effective_step = t_user_step if (t_user and user_input[:200] == t_user[:200]) else None
    turn_key = _compute_turn_key(user_input, effective_step)

    conv_id = str(data.get("conversationId") or data.get("session_id") or data.get("sessionId") or "")
    digest = hashlib.sha1(f"{user_input}\n---\n{assistant_output}".encode("utf-8", errors="replace")).hexdigest()[:16]
    state = _load_state()
    ingest_bucket = state.setdefault("ingest", {})
    key = f"{harness}:{conv_id}"
    prev = ingest_bucket.get(key)
    if isinstance(prev, dict) and prev.get("hash") == digest:
        return {}
    ingest_bucket[key] = {"hash": digest, "ts": int(time.time())}
    _save_state(state)

    ws_list = data.get("workspacePaths") or []
    workspace = str(ws_list[0]) if ws_list else str(data.get("cwd") or "")
    payload: Dict[str, Any] = {
        "harness": "antigravity" if harness == "agy" else harness,
        "session_id": conv_id,
        "workspace": workspace,
        "device": DEVICE_NAME,
        "transcript_path": transcript_path,
        "user_input": user_input,
        "assistant_output": assistant_output,
        "metadata": {"model": data.get("modelName") or data.get("model") or "", "device": DEVICE_NAME},
    }
    if turn_key:
        payload["turn_key"] = turn_key
    _http_json(
        "POST",
        "/ingest",
        payload=payload,
        timeout=0.6,
    )
    return {}


def main() -> None:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--harness", default="agy", choices=["agy", "codex", "claude"])
    parser.add_argument("--event", default="")
    parser.add_argument("positional_event", nargs="?", default="")
    args, _ = parser.parse_known_args()

    try:
        raw = sys.stdin.read()
        data = json.loads(raw) if raw.strip() else {}
        if not isinstance(data, dict):
            data = {}
    except Exception:
        print("{}")
        return

    event = str(
        args.event
        or args.positional_event
        or data.get("hookEventName")
        or data.get("hook_event_name")
        or ""
    )

    try:
        if event == "SessionStart":
            out = _do_session_start(args.harness, data)
        elif event in ("PreInvocation", "UserPromptSubmit"):
            out = _do_recall(args.harness, event, data)
        elif event == "Stop":
            out = _do_stop(args.harness, data)
        else:
            out = {}
    except Exception:
        out = {}

    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
