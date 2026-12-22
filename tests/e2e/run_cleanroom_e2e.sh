#!/usr/bin/env bash
# Unified driver for physically isolated two-container Clean-Room E2E verification.
# Always tears down temporary containers, isolated network, and ephemeral volumes on EXIT.
#
# Usage:
#   bash tests/e2e/run_cleanroom_e2e.sh --mode l2a
#   bash tests/e2e/run_cleanroom_e2e.sh --mode l2a --image ghcr.io/iskeke/dreamwiki:latest --no-build
#   E2E_LLM_API_KEY=... E2E_LLM_MODEL=gpt-4o-mini bash tests/e2e/run_cleanroom_e2e.sh --mode l2b

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
COMPOSE_FILE="${SCRIPT_DIR}/docker-compose.e2e.yml"

MODE="l2a"
HUB_IMAGE="dreamwiki-e2e-candidate:local"
CLIENT_IMAGE="dreamwiki-e2e-client:local"
DO_BUILD="true"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
NPM_REGISTRY="${NPM_REGISTRY:-}"
APT_MIRROR="${APT_MIRROR:-}"
HF_ENDPOINT="${HF_ENDPOINT:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --image) HUB_IMAGE="$2"; shift 2 ;;
    --client-image) CLIENT_IMAGE="$2"; shift 2 ;;
    --no-build) DO_BUILD="false"; shift 1 ;;
    --pip-index-url) PIP_INDEX_URL="$2"; shift 2 ;;
    --npm-registry) NPM_REGISTRY="$2"; shift 2 ;;
    --apt-mirror) APT_MIRROR="$2"; shift 2 ;;
    --hf-endpoint) HF_ENDPOINT="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--mode l2a|l2b] [--image IMAGE] [--no-build] [--hf-endpoint URL] [--pip-index-url URL] [--npm-registry URL] [--apt-mirror URL]"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ "$MODE" != "l2a" && "$MODE" != "l2b" ]]; then
  echo "Error: --mode must be 'l2a' or 'l2b' (got '${MODE}')" >&2
  exit 1
fi

PROJECT_NAME="dreamwiki-e2e-$(date +%s)-$$"
export E2E_HUB_IMAGE="$HUB_IMAGE"
export E2E_CLIENT_IMAGE="$CLIENT_IMAGE"
export HF_ENDPOINT

cleanup() {
  local rc=$?
  if [[ "$rc" -ne 0 ]]; then
    echo "[cleanroom-e2e] Failure detected (exit=${rc}); dumping e2e-memory-hub logs:" >&2
    docker compose -p "$PROJECT_NAME" -f "$COMPOSE_FILE" logs --tail=80 e2e-memory-hub >&2 || true
  fi
  echo "[cleanroom-e2e] Tearing down isolated project ${PROJECT_NAME} (down -v --remove-orphans)..."
  docker compose -p "$PROJECT_NAME" -f "$COMPOSE_FILE" down -v --remove-orphans >/dev/null 2>&1 || true
  exit "$rc"
}
trap cleanup EXIT INT TERM

if [[ "$DO_BUILD" == "true" ]]; then
  echo "[cleanroom-e2e] Building candidate hub image ${HUB_IMAGE} from repo root..."
  docker build \
    -f "${REPO_ROOT}/server/Dockerfile" \
    --build-arg "PIP_INDEX_URL=${PIP_INDEX_URL}" \
    --build-arg "APT_MIRROR=${APT_MIRROR}" \
    -t "${HUB_IMAGE}" \
    "${REPO_ROOT}"
fi

echo "[cleanroom-e2e] Building blank clean-room client image ${CLIENT_IMAGE}..."
docker build \
  -f "${SCRIPT_DIR}/Dockerfile.client" \
  --build-arg "APT_MIRROR=${APT_MIRROR}" \
  --build-arg "NPM_REGISTRY=${NPM_REGISTRY}" \
  -t "${CLIENT_IMAGE}" \
  "${SCRIPT_DIR}"

echo "[cleanroom-e2e] Starting isolated blank brain container (project=${PROJECT_NAME})..."
docker compose -p "$PROJECT_NAME" -f "$COMPOSE_FILE" up -d e2e-memory-hub

TARGET_SCRIPT="/opt/dreamwiki-e2e/run_e2e_l2a.sh"
if [[ "$MODE" == "l2b" ]]; then
  TARGET_SCRIPT="/opt/dreamwiki-e2e/run_e2e_l2b_pi.sh"
fi

echo "[cleanroom-e2e] Running ${MODE} suite inside blank e2e-client container..."
docker compose -p "$PROJECT_NAME" -f "$COMPOSE_FILE" run --rm e2e-client bash "$TARGET_SCRIPT"

echo "[cleanroom-e2e] Clean-Room E2E (${MODE}) succeeded!"
