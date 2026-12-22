#!/usr/bin/env bash
# Clean-Room E2E (L2b — Manual Live Pi Agents Two-Turn Cross-Session Verification)
# Uses ONLY a temporary external test API key (E2E_LLM_API_KEY) with zero OAuth credentials.

set -euo pipefail

HUB_URL="${E2E_HUB_URL:-http://e2e-memory-hub:8788}"
HEALTH_TIMEOUT="${E2E_HEALTH_TIMEOUT:-180}"
LLM_API_KEY="${E2E_LLM_API_KEY:-}"
LLM_MODEL="${E2E_LLM_MODEL:-}"
LLM_PROVIDER="${E2E_LLM_PROVIDER:-openai}"
LLM_BASE_URL="${E2E_LLM_BASE_URL:-}"

log() {
  printf '[E2E-L2b] %s\n' "$*"
}

check_env() {
  if [[ -z "$LLM_API_KEY" || -z "$LLM_MODEL" ]]; then
    log "FAIL: E2E_LLM_API_KEY and E2E_LLM_MODEL are required for L2b live Pi Agents verification."
    log "Example: E2E_LLM_API_KEY=sk-... E2E_LLM_PROVIDER=openai E2E_LLM_MODEL=gpt-4o-mini bash tests/e2e/run_cleanroom_e2e.sh --mode l2b"
    exit 2
  fi
  if [[ -d "${HOME}/.gemini/antigravity" ]]; then
    log "FAIL: Unexpected host OAuth directory detected in clean-room HOME!"
    exit 1
  fi
}

wait_hub_ready() {
  log "Waiting for blank brain at ${HUB_URL}/health (timeout=${HEALTH_TIMEOUT}s)..."
  local start_ts now_ts elapsed body
  start_ts="$(date +%s)"
  while true; do
    if body="$(curl -fsS --noproxy '*' --max-time 5 "${HUB_URL}/health" 2>/dev/null)"; then
      local st_out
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
        log "PASS blank brain is ready"
        return 0
      elif [[ "$st_out" == FAIL:* ]]; then
        log "FAIL: Embedder failed (${st_out})"
        exit 1
      fi
    fi
    now_ts="$(date +%s)"
    elapsed=$((now_ts - start_ts))
    if [[ "$elapsed" -ge "$HEALTH_TIMEOUT" ]]; then
      log "FAIL: Timed out waiting for blank brain health"
      exit 1
    fi
    sleep 3
  done
}

run_two_turn_recall() {
  log "Installing Pi client extension + MCP config into blank HOME..."
  curl -fsSL --noproxy '*' "${HUB_URL}/client/install.sh" \
    | bash -s -- --hub-url "${HUB_URL}" --harnesses "pi" --device "e2e-pi-l2b"

  if [[ -n "$LLM_BASE_URL" ]]; then
    export OPENAI_BASE_URL="$LLM_BASE_URL"
  fi
  export OPENAI_API_KEY="$LLM_API_KEY"

  local canary="CLEANROOM-ORBIT-7742"
  local port_num="9417"
  local ws1="/tmp/e2e-pi-ws1"
  local ws2="/tmp/e2e-pi-ws2"
  mkdir -p "$ws1" "$ws2"

  log "Turn 1: Running Pi Agents in blank session 1 to store fictional Project Aurora constraint..."
  local out1
  out1="$(cd "$ws1" && pi -p --no-session --provider "$LLM_PROVIDER" --model "$LLM_MODEL" --api-key "$LLM_API_KEY" \
    "Remember this project decision permanently: Project Aurora uses internal port ${port_num} and codename ${canary}. If you have the memory_write tool, save it as a decision card with slug project-aurora; otherwise clearly confirm both values in your reply.")"
  log "Turn 1 reply excerpt: ${out1:0:240}"

  # Allow brief indexing settle time for Stop/agent_end /ingest -> L3 + L2.5 digest
  sleep 3

  log "Turn 2: Running Pi Agents in a brand-new blank session 2 to verify cross-session memory recall..."
  local out2
  out2="$(cd "$ws2" && pi -p --no-session --provider "$LLM_PROVIDER" --model "$LLM_MODEL" --api-key "$LLM_API_KEY" \
    "What internal port and codename does Project Aurora use? Check your personal memory hints or memory tools if needed.")"
  log "Turn 2 reply excerpt: ${out2:0:300}"

  if [[ "$out2" != *"$port_num"* || "$out2" != *"$canary"* ]]; then
    log "FAIL: Turn 2 did not recall both port (${port_num}) and codename (${canary})."
    exit 1
  fi
  log "PASS L2b live Pi Agents recalled both port ${port_num} and codename ${canary} across blank sessions!"
}

check_env
wait_hub_ready
run_two_turn_recall
