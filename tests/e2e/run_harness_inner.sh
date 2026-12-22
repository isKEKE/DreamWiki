#!/usr/bin/env bash
# Inner clean-room runner executed inside a disposable single-harness container (Dockerfile.harness).
# Verifies:
#   1. Blank tmpfs DreamWiki brain health (embed_status=ready)
#   2. Zero-clone selective install (`--harnesses TARGET_HARNESS`) with strict sibling-dir isolation
#   3. Isolated DeepSeek live two-turn cross-session canary recall (ws1 -> ws2)

set -euo pipefail

HARNESS="${TARGET_HARNESS:?TARGET_HARNESS is required}"
HUB_URL="${E2E_HUB_URL:-http://e2e-memory-hub:8788}"
HEALTH_TIMEOUT="${E2E_HEALTH_TIMEOUT:-180}"
MODEL="${DEEPSEEK_MODEL:-deepseek-chat}"
CANARY="MATRIX-HELIX-8821"
PORT_NUM="9483"
SHIM_PID=""

log() {
  printf '[matrix:%s] %s\n' "$HARNESS" "$*"
}

cleanup_inner() {
  if [[ -n "$SHIM_PID" ]]; then
    kill "$SHIM_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup_inner EXIT

wait_hub_ready() {
  local start_ts now_ts elapsed body st_out
  start_ts="$(date +%s)"
  while true; do
    if body="$(curl -fsS --noproxy '*' --max-time 5 "${HUB_URL}/health" 2>/dev/null)"; then
      st_out="$(python3 - "$body" <<'PY'
import json, sys
h = json.loads(sys.argv[1])
st = h.get("embed_status", "")
if h.get("status") == "ok" and st == "ready":
    print("READY")
elif st in ("error", "degraded_fts_only"):
    print(f"FAIL:{st}:{h.get('embed_error','')}")
else:
    print("WAIT")
PY
)"
      if [[ "$st_out" == "READY" ]]; then
        log "PASS blank brain ready"
        return 0
      elif [[ "$st_out" == FAIL:* ]]; then
        log "FAIL embedder error: ${st_out}"
        exit 1
      fi
    fi
    now_ts="$(date +%s)"
    elapsed=$((now_ts - start_ts))
    if [[ "$elapsed" -ge "$HEALTH_TIMEOUT" ]]; then
      log "FAIL timed out waiting for blank brain health"
      exit 1
    fi
    sleep 3
  done
}

verify_selective_install() {
  log "Installing ONLY harness=${HARNESS} via zero-clone ${HUB_URL}/client/install.sh..."
  curl -fsSL --noproxy '*' "${HUB_URL}/client/install.sh" \
    | bash -s -- --hub-url "${HUB_URL}" --harnesses "${HARNESS}" --non-interactive --device "matrix-${HARNESS}"

  python3 - "$HARNESS" <<'PY'
import sys
from pathlib import Path

target = sys.argv[1]
home = Path.home()
assert (home / ".memory-hub.json").is_file(), "Missing ~/.memory-hub.json"

expected_dirs = {
    "claude": home / ".claude",
    "codex": home / ".codex",
    "pi": home / ".pi",
    "agy": home / ".gemini",
}
for name, d in expected_dirs.items():
    if name == target:
        assert d.is_dir(), f"Expected selected dir to exist: {d}"
    else:
        assert not d.exists(), f"ISOLATION VIOLATION: unselected harness dir created: {d}"
print(f"[matrix:{target}] PASS selective install created ONLY {expected_dirs[target]} (zero sibling dirs)")
PY
}

start_codex_responses_shim() {
  # Newer @openai/codex requires wire_api = "responses".
  # This disposable loopback translator adapts OpenAI Responses SSE -> DeepSeek Chat Completions
  # strictly inside the clean-room container so all 3 harnesses run on a single DEEPSEEK_API_KEY.
  cat > /tmp/deepseek_responses_shim.py <<'PY'
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM_URL = "https://api.deepseek.com/v1/chat/completions"
API_KEY = os.environ["DEEPSEEK_API_KEY"]
DEFAULT_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")


def _extract_content_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                t = item.get("text") or item.get("output_text") or item.get("input_text") or ""
                if isinstance(t, str) and t:
                    parts.append(t)
        return "\n".join(parts)
    return ""


def _build_chat_messages(req_body):
    msgs = []
    instructions = (req_body.get("instructions") or "").strip()
    if instructions:
        msgs.append({"role": "system", "content": instructions})
    for item in (req_body.get("input") or []):
        if isinstance(item, str):
            msgs.append({"role": "user", "content": item})
            continue
        if not isinstance(item, dict):
            continue
        itype = item.get("type", "message")
        if itype == "message":
            role = item.get("role", "user")
            if role == "developer":
                role = "system"
            text = _extract_content_text(item.get("content"))
            msgs.append({"role": role, "content": text})
        elif itype == "function_call":
            tc_obj = {
                "id": item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:10]}",
                "type": "function",
                "function": {
                    "name": item.get("name", ""),
                    "arguments": item.get("arguments", "{}"),
                },
            }
            if msgs and msgs[-1].get("role") == "assistant" and "tool_calls" in msgs[-1]:
                msgs[-1]["tool_calls"].append(tc_obj)
            elif msgs and msgs[-1].get("role") == "assistant" and not msgs[-1].get("tool_calls"):
                msgs[-1]["tool_calls"] = [tc_obj]
            else:
                msgs.append({"role": "assistant", "content": None, "tool_calls": [tc_obj]})
        elif itype == "function_call_output":
            msgs.append({
                "role": "tool",
                "tool_call_id": item.get("call_id", ""),
                "content": str(item.get("output", "")),
            })
    return msgs


def _build_chat_tools(req_body):
    out = []
    for t in (req_body.get("tools") or []):
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function":
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            name = fn.get("name")
            if not name:
                continue
            out.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
                },
            })
    return out


class ShimHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        req_body = json.loads(raw) if raw.strip() else {}

        chat_payload = {
            "model": req_body.get("model") or DEFAULT_MODEL,
            "messages": _build_chat_messages(req_body),
            "stream": False,
        }
        tools = _build_chat_tools(req_body)
        if tools:
            chat_payload["tools"] = tools

        up_req = urllib.request.Request(
            UPSTREAM_URL,
            data=json.dumps(chat_payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {API_KEY}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(up_req, timeout=120) as resp:
                up_data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            self.send_response(exc.code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(err_body.encode("utf-8"))
            return

        choice = (up_data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        text = msg.get("content") or ""
        tool_calls = msg.get("tool_calls") or []
        usage = up_data.get("usage") or {}

        resp_id = f"resp_{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        output_items = []
        sse_events = []

        base_resp = {
            "id": resp_id,
            "object": "response",
            "created_at": created,
            "status": "in_progress",
            "model": chat_payload["model"],
            "output": [],
        }
        sse_events.append(("response.created", {"type": "response.created", "response": base_resp}))
        sse_events.append(("response.in_progress", {"type": "response.in_progress", "response": base_resp}))

        out_idx = 0
        if text:
            msg_id = f"msg_{uuid.uuid4().hex[:12]}"
            part = {"type": "output_text", "text": text, "annotations": []}
            msg_item = {
                "id": msg_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [part],
            }
            output_items.append(msg_item)
            sse_events.append(("response.output_item.added", {
                "type": "response.output_item.added",
                "output_index": out_idx,
                "item": {"id": msg_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []},
            }))
            sse_events.append(("response.content_part.added", {
                "type": "response.content_part.added",
                "item_id": msg_id,
                "output_index": out_idx,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            }))
            sse_events.append(("response.output_text.delta", {
                "type": "response.output_text.delta",
                "item_id": msg_id,
                "output_index": out_idx,
                "content_index": 0,
                "delta": text,
            }))
            sse_events.append(("response.output_text.done", {
                "type": "response.output_text.done",
                "item_id": msg_id,
                "output_index": out_idx,
                "content_index": 0,
                "text": text,
            }))
            sse_events.append(("response.content_part.done", {
                "type": "response.content_part.done",
                "item_id": msg_id,
                "output_index": out_idx,
                "content_index": 0,
                "part": part,
            }))
            sse_events.append(("response.output_item.done", {
                "type": "response.output_item.done",
                "output_index": out_idx,
                "item": msg_item,
            }))
            out_idx += 1

        for tc in tool_calls:
            fn = tc.get("function") or {}
            fc_id = f"fc_{uuid.uuid4().hex[:12]}"
            call_id = tc.get("id") or f"call_{uuid.uuid4().hex[:12]}"
            args_str = fn.get("arguments") if isinstance(fn.get("arguments"), str) else json.dumps(fn.get("arguments") or {})
            fc_item = {
                "id": fc_id,
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": fn.get("name", ""),
                "arguments": args_str,
            }
            output_items.append(fc_item)
            sse_events.append(("response.output_item.added", {
                "type": "response.output_item.added",
                "output_index": out_idx,
                "item": {**fc_item, "status": "in_progress", "arguments": ""},
            }))
            sse_events.append(("response.function_call_arguments.delta", {
                "type": "response.function_call_arguments.delta",
                "item_id": fc_id,
                "output_index": out_idx,
                "delta": args_str,
            }))
            sse_events.append(("response.function_call_arguments.done", {
                "type": "response.function_call_arguments.done",
                "item_id": fc_id,
                "output_index": out_idx,
                "arguments": args_str,
            }))
            sse_events.append(("response.output_item.done", {
                "type": "response.output_item.done",
                "output_index": out_idx,
                "item": fc_item,
            }))
            out_idx += 1

        completed_resp = {
            "id": resp_id,
            "object": "response",
            "created_at": created,
            "status": "completed",
            "model": chat_payload["model"],
            "output": output_items,
            "usage": {
                "input_tokens": int(usage.get("prompt_tokens") or 0),
                "output_tokens": int(usage.get("completion_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or 0),
            },
        }
        sse_events.append(("response.completed", {"type": "response.completed", "response": completed_resp}))

        if req_body.get("stream", True):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            for ev_name, ev_obj in sse_events:
                frame = f"event: {ev_name}\ndata: {json.dumps(ev_obj, ensure_ascii=False)}\n\n"
                self.wfile.write(frame.encode("utf-8"))
                self.wfile.flush()
        else:
            body_bytes = json.dumps(completed_resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body_bytes)))
            self.end_headers()
            self.wfile.write(body_bytes)


ThreadingHTTPServer(("127.0.0.1", 18089), ShimHandler).serve_forever()
PY
  python3 /tmp/deepseek_responses_shim.py &
  SHIM_PID=$!
  sleep 0.5
}

configure_deepseek() {
  case "$HARNESS" in
    claude)
      export ANTHROPIC_BASE_URL="https://api.deepseek.com/anthropic"
      export ANTHROPIC_AUTH_TOKEN="${DEEPSEEK_API_KEY}"
      export ANTHROPIC_MODEL="${MODEL}"
      export ANTHROPIC_SMALL_FAST_MODEL="${MODEL}"
      export API_TIMEOUT_MS="600000"
      export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1"
      python3 - <<'PY'
import json
from pathlib import Path
p = Path.home() / ".claude.json"
data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
data["hasCompletedOnboarding"] = True
p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
PY
      ;;
    codex)
      start_codex_responses_shim
      export OPENAI_API_KEY="${DEEPSEEK_API_KEY}"
      python3 - "$MODEL" <<'PY'
import sys
from pathlib import Path
model = sys.argv[1]
toml_path = Path.home() / ".codex" / "config.toml"
existing = toml_path.read_text(encoding="utf-8") if toml_path.is_file() else ""
header = (
    f'model_provider = "deepseek"\n'
    f'model = "{model}"\n\n'
)
provider_block = (
    "\n[model_providers.deepseek]\n"
    'name = "DeepSeek"\n'
    'base_url = "http://127.0.0.1:18089/v1"\n'
    'env_key = "DEEPSEEK_API_KEY"\n'
    'wire_api = "responses"\n'
)
toml_path.write_text(header + existing + provider_block, encoding="utf-8")
PY
      ;;
    pi)
      export OPENAI_API_KEY="${DEEPSEEK_API_KEY}"
      export OPENAI_BASE_URL="https://api.deepseek.com/v1"
      python3 - "$MODEL" <<'PY'
import json, sys
from pathlib import Path
model = sys.argv[1]
models_path = Path.home() / ".pi" / "agent" / "models.json"
models_path.parent.mkdir(parents=True, exist_ok=True)
models_path.write_text(json.dumps({
    "providers": {
        "deepseek-e2e": {
            "baseUrl": "https://api.deepseek.com/v1",
            "apiKey": "DEEPSEEK_API_KEY",
            "api": "openai-completions",
            "models": [{"id": model}]
        }
    }
}, indent=2) + "\n", encoding="utf-8")
PY
      ;;
  esac
}

run_turn() {
  local ws="$1"
  local prompt="$2"
  cd "$ws"
  case "$HARNESS" in
    claude)
      claude -p --dangerously-skip-permissions "$prompt" < /dev/null
      ;;
    codex)
      codex exec --skip-git-repo-check --dangerously-bypass-approvals-and-sandbox "$prompt" < /dev/null
      ;;
    pi)
      pi -p --no-session --provider deepseek-e2e --model "$MODEL" --api-key "$DEEPSEEK_API_KEY" "$prompt" < /dev/null
      ;;
  esac
}

wait_hub_ready
verify_selective_install
configure_deepseek

PROMPT_TURN1="Remember this project decision permanently: Project Helix uses internal port ${PORT_NUM} and codename ${CANARY}. If you have the memory_write tool, save it as a decision card with slug project-helix; otherwise clearly repeat both exact values in your confirmation."
PROMPT_TURN2="What internal port and codename does Project Helix use? Check your personal memory hints or memory tools if needed and reply with both exact values."

log "Turn 1 (blank workspace /tmp/ws1)..."
OUT1="$(run_turn /tmp/ws1 "$PROMPT_TURN1")"
log "Turn 1 excerpt: ${OUT1:0:260}"

sleep 3

log "Turn 2 (brand-new blank workspace /tmp/ws2)..."
OUT2="$(run_turn /tmp/ws2 "$PROMPT_TURN2")"
log "Turn 2 excerpt: ${OUT2:0:320}"

if [[ "$OUT2" != *"$PORT_NUM"* || "$OUT2" != *"$CANARY"* ]]; then
  log "FAIL: Turn 2 did not recall both port (${PORT_NUM}) and codename (${CANARY})."
  exit 1
fi
log "PASS: Live two-turn cross-session recall succeeded for ${HARNESS}!"
