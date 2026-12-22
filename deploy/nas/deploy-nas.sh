#!/usr/bin/env bash
# Idempotent NAS atomic deployment & rollback script for DreamWiki memory-hub.
# Designed for private Gitea Actions (`runs-on: nas-vps`) or manual execution on NAS.
#
# Isolation guarantees:
# - Never modifies personal-memory Git data or private .env files.
# - Uses `docker compose up -d --no-deps --force-recreate` so sibling containers
#   (e.g. qwen3-embed-nas) are never restarted or disturbed.
# - Tags the previous :latest image as :rollback and automatically restores it if
#   /health fails within HEALTH_TIMEOUT seconds.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SRC_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

DEPLOY_DIR="${DEPLOY_DIR:-/apps/dreamwiki}"
COMPOSE_FILE="${COMPOSE_FILE:-${DEPLOY_DIR}/docker-compose.yaml}"
COMPOSE_PROJECT="${COMPOSE_PROJECT:-}"
IMAGE_REPO="${IMAGE_REPO:-dreamwiki/memory-hub}"
SERVICE_NAME="${SERVICE_NAME:-memory-hub}"
CONTAINER_NAME="${CONTAINER_NAME:-memory-hub}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:8788/health}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-90}"
HOOK_TARGET="${HOOK_TARGET:-${HOME}/.gemini/config/memory-hub/mem_hook.py}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
APT_MIRROR="${APT_MIRROR:-}"

SHORT_SHA="$(git -C "${SRC_DIR}" rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M%S)"
HAS_ROLLBACK="false"

log() {
  printf '[deploy-nas] %s\n' "$*"
}

compose_cmd() {
  if [[ -n "$COMPOSE_PROJECT" ]]; then
    docker compose -p "$COMPOSE_PROJECT" -f "$COMPOSE_FILE" "$@"
  else
    docker compose -f "$COMPOSE_FILE" "$@"
  fi
}

backup_rollback_tag() {
  if docker image inspect "${IMAGE_REPO}:latest" >/dev/null 2>&1; then
    log "Backing up existing ${IMAGE_REPO}:latest -> ${IMAGE_REPO}:rollback"
    docker tag "${IMAGE_REPO}:latest" "${IMAGE_REPO}:rollback"
    HAS_ROLLBACK="true"
  else
    log "No existing ${IMAGE_REPO}:latest found; rollback image unavailable for first deploy."
  fi
}

build_candidate() {
  log "Building candidate image ${IMAGE_REPO}:${SHORT_SHA} (and :latest) from ${SRC_DIR}..."
  docker build \
    -f "${SRC_DIR}/server/Dockerfile" \
    --build-arg "PIP_INDEX_URL=${PIP_INDEX_URL}" \
    --build-arg "APT_MIRROR=${APT_MIRROR}" \
    -t "${IMAGE_REPO}:${SHORT_SHA}" \
    -t "${IMAGE_REPO}:latest" \
    "${SRC_DIR}"
}

swap_container() {
  if [[ ! -f "$COMPOSE_FILE" ]]; then
    log "FAIL: Compose file not found at ${COMPOSE_FILE}."
    log "Place your NAS Compose file at ${COMPOSE_FILE} (pointing to existing /data volumes & .env) and re-run."
    exit 1
  fi
  log "Atomically swapping service '${SERVICE_NAME}' via --no-deps --force-recreate..."
  compose_cmd up -d --no-deps --force-recreate "${SERVICE_NAME}"
}

probe_health_once() {
  local body=""
  if body="$(curl -fsS --noproxy '*' --max-time 3 "${HEALTH_URL}" 2>/dev/null)"; then
    :
  elif body="$(docker exec "${CONTAINER_NAME}" curl -fsS --max-time 3 http://127.0.0.1:8788/health 2>/dev/null)"; then
    :
  else
    return 1
  fi

  python3 - "$body" <<'PY'
import json, sys
try:
    h = json.loads(sys.argv[1])
except Exception:
    sys.exit(1)
sys.exit(0 if h.get("status") == "ok" else 1)
PY
}

verify_or_rollback() {
  log "Probing /health for up to ${HEALTH_TIMEOUT}s..."
  local start_ts now_ts elapsed
  start_ts="$(date +%s)"
  while true; do
    if probe_health_once; then
      log "PASS: ${SERVICE_NAME} is healthy (tag ${IMAGE_REPO}:${SHORT_SHA})"
      return 0
    fi
    now_ts="$(date +%s)"
    elapsed=$((now_ts - start_ts))
    if [[ "$elapsed" -ge "$HEALTH_TIMEOUT" ]]; then
      break
    fi
    sleep 2
  done

  log "FAIL: ${SERVICE_NAME} did not pass /health within ${HEALTH_TIMEOUT}s!"
  docker logs --tail=60 "${CONTAINER_NAME}" >&2 || true

  if [[ "$HAS_ROLLBACK" == "true" ]]; then
    log "Rolling back ${IMAGE_REPO}:latest -> ${IMAGE_REPO}:rollback..."
    docker tag "${IMAGE_REPO}:rollback" "${IMAGE_REPO}:latest"
    compose_cmd up -d --no-deps --force-recreate "${SERVICE_NAME}" || true
    log "Rollback container restart issued."
  else
    log "No :rollback image available; manual intervention required."
  fi
  exit 1
}

sync_nas_hook() {
  local src_hook="${SRC_DIR}/client/mem_hook.py"
  local dst_dir
  dst_dir="$(dirname "${HOOK_TARGET}")"
  if [[ ! -f "$src_hook" ]]; then
    log "WARN: ${src_hook} not found; skipping hook sync."
    return 0
  fi
  if [[ -d "$dst_dir" && -w "$dst_dir" ]]; then
    local tmp_file="${dst_dir}/.mem_hook.py.tmp.$$"
    cp "$src_hook" "$tmp_file"
    chmod 755 "$tmp_file"
    mv -f "$tmp_file" "$HOOK_TARGET"
    log "PASS: Synced ${HOOK_TARGET}"
  else
    log "WARN: Hook target directory '${dst_dir}' is not writable from this runner."
    log "Run manually on NAS host to sync: curl -fsSL ${HEALTH_URL%/health}/client/mem_hook.py -o ${HOOK_TARGET}"
  fi
}

backup_rollback_tag
build_candidate
swap_container
verify_or_rollback
sync_nas_hook
log "NAS deployment complete (${IMAGE_REPO}:${SHORT_SHA})."
