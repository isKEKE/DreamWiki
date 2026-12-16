#!/usr/bin/env python3
"""Unified zero-dependency lifecycle hook adapter for Antigravity (AGY) and Codex CLI.

Reads server URLs and min_score from:
  1. Environment variables: MEMORY_HUB_URLS (comma-separated), MEMORY_HUB_MIN_SCORE
  2. User config file: ~/.memory-hub.json  ({"urls": [...], "min_score": 0.52})
  3. Fallback default: http://127.0.0.1:8788

Bypasses OS HTTP proxies for private LAN / Tailscale URLs and degrades silently
to `{}` on timeout so network hiccups never interrupt an agent session.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

USER_CONFIG_FILE = Path.home() / ".memory-hub.json"
STATE_FILE = Path(tempfile.gettempdir()) / "memory-hub-hook-state.json"
NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
L0_TAG = "<personal_memory_l0_index>"


def _load_client_config() -> Tuple[List[str], float, str]:
    urls: List[str] = []
    min_score = 0.52
    api_token = ""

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

    if not urls:
        urls = ["http://127.0.0.1:8788"]
    return urls, min_score, api_token


BASE_URLS, MIN_SCORE, API_TOKEN = _load_client_config()


def _http_json(
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 0.7,
) -> Optional[Dict[str, Any]]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if API_TOKEN:
        headers["Authorization"] = f"Bearer {API_TOKEN}"
    if data is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"

    for base in BASE_URLS:
        req = urllib.request.Request(f"{base}{path}", data=data, headers=headers, method=method)
        try:
            with NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw else {}
        except Exception:
            continue
    return None


def _load_state() -> Dict[str, Any]:
    try:
        if STATE_FILE.exists():
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("recall", {})
                data.setdefault("ingest", {})
                data.setdefault("l0_ckpt", {})
                return data
    except Exception:
        pass
    return {"recall": {}, "ingest": {}, "l0_ckpt": {}}


def _save_state(state: Dict[str, Any]) -> None:
    try:
        for bucket in ("recall", "ingest", "l0_ckpt"):
            b = state.get(bucket)
            if isinstance(b, dict) and len(b) > 80:
                keys = list(b.keys())[-80:]
                state[bucket] = {k: b[k] for k in keys}
        STATE_FILE.write_text(json.dumps(state), encoding="utf-8")
    except Exception:
        pass


def _extract_text_from_value(val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        parts: List[str] = []
        for item in val:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                t = item.get("text") or item.get("content")
                if isinstance(t, str) and t.strip():
                    parts.append(t.strip())
        return "\n".join(parts).strip()
    return ""


def _extract_last_exchange(transcript_path: str) -> Tuple[str, str]:
    if not transcript_path:
        return "", ""
    p = Path(transcript_path)
    if not p.exists():
        return "", ""
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]
    except Exception:
        return "", ""

    last_user = ""
    last_assistant = ""
    for ln in reversed(lines):
        if last_user and last_assistant:
            break
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        role = str(
            obj.get("role")
            or obj.get("type")
            or (obj.get("payload") or {}).get("role")
            or ""
        ).lower()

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
    return last_user, last_assistant


def _format_l0_block(content: str) -> str:
    return (
        "<personal_memory_l0_index>\n"
        f"{content}\n"
        "</personal_memory_l0_index>\n"
        "(Loaded from the user's self-hosted Personal Memory Hub. Use memory-hub MCP tools if deeper detail is needed.)"
    )


def _do_session_start(harness: str) -> Dict[str, Any]:
    res = _http_json("GET", "/l0-index", timeout=0.6)
    content = (res or {}).get("content", "").strip()
    if not content:
        return {}
    block = _format_l0_block(content)
    if harness == "agy":
        return {"injectSteps": [{"systemMessage": {"systemMessage": block}}]}
    return {
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": block,
        }
    }


def _find_unrecovered_checkpoint(transcript_path: str) -> Optional[int]:
    """Return latest CHECKPOINT step_index if L0 index is missing after it, else None.

    Uses a fast raw-byte pre-check so normal sessions without compactions return
    immediately in <1 ms with zero JSON parsing or HTTP calls.
    """
    if not transcript_path:
        return None
    p = Path(transcript_path)
    if not p.is_file():
        return None

    try:
        raw = p.read_bytes()
    except OSError:
        return None

    if b'"CHECKPOINT"' not in raw:
        return None

    lines = raw.splitlines()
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

    for ln in lines[last_ckpt_idx + 1 :]:
        if b'"SYSTEM_MESSAGE"' not in ln:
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


def _maybe_recover_l0(
    harness: str,
    event_name: str,
    data: Dict[str, Any],
    key: str,
    state: Dict[str, Any],
) -> Tuple[str, bool]:
    """Re-fetch L0 index once per AGY CHECKPOINT compaction step."""
    if harness != "agy" or event_name != "PreInvocation":
        return "", False

    transcript_path = str(data.get("transcriptPath") or data.get("transcript_path") or "")
    ckpt_step = _find_unrecovered_checkpoint(transcript_path)
    if ckpt_step is None:
        return "", False

    l0_bucket = state.setdefault("l0_ckpt", {})
    prev_step = l0_bucket.get(key)
    if (
        isinstance(prev_step, int)
        and not isinstance(prev_step, bool)
        and prev_step >= ckpt_step
    ):
        return "", False

    res = _http_json("GET", "/l0-index", timeout=0.6)
    content = str((res or {}).get("content") or "").strip()
    if not content:
        return "", False

    l0_bucket[key] = ckpt_step
    return _format_l0_block(content), True


def _do_recall(harness: str, event_name: str, data: Dict[str, Any]) -> Dict[str, Any]:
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

    l0_block, l0_dirty = _maybe_recover_l0(harness, event_name, data, key, state)
    if l0_block:
        inject_steps.append({"systemMessage": {"systemMessage": l0_block}})
    if l0_dirty:
        state_dirty = True

    hint = ""
    user_input = str(
        data.get("lastUserInput")
        or data.get("prompt")
        or data.get("user_prompt")
        or data.get("userPrompt")
        or ""
    ).strip()
    if user_input:
        digest = hashlib.sha1(user_input.encode("utf-8", errors="replace")).hexdigest()[:16]
        recall_bucket = state.setdefault("recall", {})
        if recall_bucket.get(key) != digest:
            recall_bucket[key] = digest
            _save_state(state)
            state_dirty = False

            ws_list = data.get("workspacePaths") or []
            workspace = str(ws_list[0]) if ws_list else str(data.get("cwd") or "")
            res = _http_json(
                "POST",
                "/recall",
                payload={
                    "query": user_input,
                    "top_k": 3,
                    "min_score": MIN_SCORE,
                    "harness": "antigravity" if harness == "agy" else harness,
                    "workspace": workspace,
                },
                timeout=0.8,
            )
            hint = str((res or {}).get("formatted_hint") or "").strip()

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
    if data.get("continuationActive") or data.get("stop_hook_active"):
        return {}
    reason = str(data.get("terminationReason") or "")
    if harness == "agy" and reason and reason not in ("NO_TOOL_CALL", "INJECTED_RESPONSE"):
        return {}

    transcript_path = str(data.get("transcriptPath") or data.get("transcript_path") or "")
    t_user, t_assistant = _extract_last_exchange(transcript_path)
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

    if len(user_input) < 4 and len(assistant_output) < 20:
        return {}

    conv_id = str(data.get("conversationId") or data.get("session_id") or data.get("sessionId") or "")
    digest = hashlib.sha1(f"{user_input}\n---\n{assistant_output[:400]}".encode("utf-8", errors="replace")).hexdigest()[:16]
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
    _http_json(
        "POST",
        "/ingest",
        payload={
            "harness": "antigravity" if harness == "agy" else harness,
            "session_id": conv_id,
            "workspace": workspace,
            "transcript_path": transcript_path,
            "user_input": user_input,
            "assistant_output": assistant_output,
            "metadata": {"model": data.get("modelName") or data.get("model") or ""},
        },
        timeout=0.6,
    )
    return {}


def main() -> None:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--harness", default="agy", choices=["agy", "codex"])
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
            out = _do_session_start(args.harness)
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
