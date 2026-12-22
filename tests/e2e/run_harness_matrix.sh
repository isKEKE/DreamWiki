#!/usr/bin/env bash
# Zero-pollution isolated multi-Harness DeepSeek live E2E matrix driver.
# Spins up a blank tmpfs DreamWiki brain + a single-harness blank container per target
# (claude | codex | pi), verifies selective installation isolation (zero unselected dirs),
# configures DeepSeek strictly inside the disposable container, executes a two-turn
# cross-session canary recall test, and tears down all containers/networks/volumes on EXIT.
#
# Usage:
#   DEEPSEEK_API_KEY=sk-... bash tests/e2e/run_harness_matrix.sh --harness all --prune-images
#   DEEPSEEK_API_KEY=sk-... bash tests/e2e/run_harness_matrix.sh --harness claude

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
COMPOSE_FILE="${SCRIPT_DIR}/docker-compose.e2e.yml"

HARNESS_ARG="all"
HUB_IMAGE="dreamwiki-e2e-candidate:local"
DO_BUILD="true"
PRUNE_IMAGES="false"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
NPM_REGISTRY="${NPM_REGISTRY:-}"
APT_MIRROR="${APT_MIRROR:-}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
DEEPSEEK_MODEL="${DEEPSEEK_MODEL:-deepseek-chat}"
HEALTH_TIMEOUT="${E2E_HEALTH_TIMEOUT:-180}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --harness) HARNESS_ARG="$2"; shift 2 ;;
    --image) HUB_IMAGE="$2"; shift 2 ;;
    --no-build) DO_BUILD="false"; shift 1 ;;
    --prune-images) PRUNE_IMAGES="true"; shift 1 ;;
    --pip-index-url) PIP_INDEX_URL="$2"; shift 2 ;;
    --npm-registry) NPM_REGISTRY="$2"; shift 2 ;;
    --apt-mirror) APT_MIRROR="$2"; shift 2 ;;
    --hf-endpoint) HF_ENDPOINT="$2"; shift 2 ;;
    --model) DEEPSEEK_MODEL="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: DEEPSEEK_API_KEY=... $0 [--harness claude|codex|pi|all] [--image IMAGE] [--no-build] [--prune-images] [--model deepseek-chat] [--hf-endpoint URL] [--pip-index-url URL] [--npm-registry URL] [--apt-mirror URL]"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
  echo "[matrix] ERROR: DEEPSEEK_API_KEY is required for live multi-harness verification." >&2
  echo "[matrix] Example: DEEPSEEK_API_KEY=sk-... bash tests/e2e/run_harness_matrix.sh --harness all --prune-images" >&2
  exit 2
fi

case "$HARNESS_ARG" in
  all) TARGETS=(claude codex pi) ;;
  claude|codex|pi) TARGETS=("$HARNESS_ARG") ;;
  *)
    echo "[matrix] ERROR: --harness must be claude, codex, pi, or all (got '${HARNESS_ARG}')" >&2
    exit 1
    ;;
esac

ACTIVE_PROJECTS=()
BUILT_HARNESS_IMAGES=()
BUILT_HUB_IMAGE="false"

cleanup() {
  local rc=$?
  for proj in ${ACTIVE_PROJECTS[@]+"${ACTIVE_PROJECTS[@]}"}; do
    if [[ "$rc" -ne 0 ]]; then
      echo "[matrix] Dumping hub logs for failed project ${proj}:" >&2
      docker compose -p "$proj" -f "$COMPOSE_FILE" logs --tail=60 e2e-memory-hub >&2 || true
    fi
    echo "[matrix] Tearing down isolated project ${proj} (down -v --remove-orphans)..."
    docker compose -p "$proj" -f "$COMPOSE_FILE" down -v --remove-orphans >/dev/null 2>&1 || true
  done

  if [[ "$PRUNE_IMAGES" == "true" ]]; then
    for img in ${BUILT_HARNESS_IMAGES[@]+"${BUILT_HARNESS_IMAGES[@]}"}; do
      echo "[matrix] Pruning temporary harness image ${img}..."
      docker rmi -f "$img" >/dev/null 2>&1 || true
    done
    if [[ "$BUILT_HUB_IMAGE" == "true" ]]; then
      echo "[matrix] Pruning temporary candidate hub image ${HUB_IMAGE}..."
      docker rmi -f "$HUB_IMAGE" >/dev/null 2>&1 || true
    fi
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

export E2E_HUB_IMAGE="$HUB_IMAGE"
export HF_ENDPOINT

if [[ "$DO_BUILD" == "true" ]]; then
  echo "[matrix] Building candidate hub image ${HUB_IMAGE} from repo root..."
  docker build \
    -f "${REPO_ROOT}/server/Dockerfile" \
    --build-arg "PIP_INDEX_URL=${PIP_INDEX_URL}" \
    --build-arg "APT_MIRROR=${APT_MIRROR}" \
    -t "${HUB_IMAGE}" \
    "${REPO_ROOT}"
  BUILT_HUB_IMAGE="true"
fi

run_one_harness() {
  local harness="$1"
  local h_img="dreamwiki-e2e-harness-${harness}:local"
  local proj="dreamwiki-matrix-${harness}-$(date +%s)-$$"
  local net_name="${proj}_e2e-net"

  echo "[matrix:${harness}] Building disposable single-harness image ${h_img}..."
  docker build \
    -f "${SCRIPT_DIR}/Dockerfile.harness" \
    --build-arg "TARGET_HARNESS=${harness}" \
    --build-arg "APT_MIRROR=${APT_MIRROR}" \
    --build-arg "NPM_REGISTRY=${NPM_REGISTRY}" \
    -t "${h_img}" \
    "${SCRIPT_DIR}"
  BUILT_HARNESS_IMAGES+=("$h_img")

  echo "[matrix:${harness}] Starting isolated blank tmpfs brain (project=${proj})..."
  ACTIVE_PROJECTS+=("$proj")
  docker compose -p "$proj" -f "$COMPOSE_FILE" up -d e2e-memory-hub

  echo "[matrix:${harness}] Executing selective install + DeepSeek two-turn canary recall inside clean container..."
  docker run --rm \
    --network "$net_name" \
    -e "TARGET_HARNESS=${harness}" \
    -e "E2E_HUB_URL=http://e2e-memory-hub:8788" \
    -e "E2E_HEALTH_TIMEOUT=${HEALTH_TIMEOUT}" \
    -e "DEEPSEEK_API_KEY=${DEEPSEEK_API_KEY}" \
    -e "DEEPSEEK_MODEL=${DEEPSEEK_MODEL}" \
    -e "NO_PROXY=localhost,127.0.0.1,e2e-memory-hub" \
    "${h_img}" \
    bash /opt/dreamwiki-e2e/run_harness_inner.sh

  echo "[matrix:${harness}] Tearing down isolated project ${proj}..."
  docker compose -p "$proj" -f "$COMPOSE_FILE" down -v --remove-orphans >/dev/null 2>&1 || true
  # Remove from ACTIVE_PROJECTS now that it's cleaned up
  local remaining=()
  for p in ${ACTIVE_PROJECTS[@]+"${ACTIVE_PROJECTS[@]}"}; do
    if [[ "$p" != "$proj" ]]; then remaining+=("$p"); fi
  done
  ACTIVE_PROJECTS=(${remaining[@]+"${remaining[@]}"})
}

for h in "${TARGETS[@]}"; do
  run_one_harness "$h"
done

echo "[matrix] ALL SELECTED HARNESSES PASSED: ${TARGETS[*]}"
