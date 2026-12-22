#!/usr/bin/env bash
# Zero-clone thin launcher for DreamWiki cross-OS interactive TUI installer (macOS / Linux / WSL).
#
# Interactive TUI (zero-clone):
#   curl -fsSL "http://<HUB>:8788/client/install.sh" | bash -s -- --hub-url "http://<HUB>:8788"
# Non-interactive selective install:
#   curl -fsSL "http://<HUB>:8788/client/install.sh" | bash -s -- --hub-url "http://<HUB>:8788" --harnesses "claude,pi"
# Local checkout:
#   bash ./client/install.sh

set -euo pipefail

MIN_SCORE="0.62"
HUB_URL="${DREAMWIKI_HUB_URL:-}"
HAS_HARNESSES="false"
FORCE_NON_INTERACTIVE="false"
FORCE_INTERACTIVE="false"

# Scan forwarded args to extract --hub-url and detect interactive vs scripted mode
ARGS=("$@")
i=0
while [[ $i -lt ${#ARGS[@]} ]]; do
  arg="${ARGS[$i]}"
  case "$arg" in
    --hub-url)
      if [[ $((i + 1)) -lt ${#ARGS[@]} ]]; then HUB_URL="${ARGS[$((i + 1))]}"; fi
      i=$((i + 2))
      ;;
    --hub-url=*)
      HUB_URL="${arg#*=}"
      i=$((i + 1))
      ;;
    --min-score)
      if [[ $((i + 1)) -lt ${#ARGS[@]} ]]; then MIN_SCORE="${ARGS[$((i + 1))]}"; fi
      i=$((i + 2))
      ;;
    --harnesses|--harnesses=*)
      HAS_HARNESSES="true"
      if [[ "$arg" == "--harnesses" ]]; then i=$((i + 2)); else i=$((i + 1)); fi
      ;;
    --non-interactive|-y|--yes)
      FORCE_NON_INTERACTIVE="true"
      i=$((i + 1))
      ;;
    --interactive)
      FORCE_INTERACTIVE="true"
      i=$((i + 1))
      ;;
    *)
      i=$((i + 1))
      ;;
  esac
done

PYTHON_BIN=""
for candidate in python3 python; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 8) else 1)' >/dev/null 2>&1; then
      PYTHON_BIN="$candidate"
      break
    fi
  fi
done

if [[ -z "$PYTHON_BIN" ]]; then
  echo "[DreamWiki] Error: Python 3.8+ is required to run the setup wizard." >&2
  exit 1
fi

SCRIPT_DIR=""
if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

TMP_SETUP=""
cleanup() {
  if [[ -n "$TMP_SETUP" && -f "$TMP_SETUP" ]]; then
    rm -f "$TMP_SETUP"
  fi
}
trap cleanup EXIT

SETUP_SCRIPT=""
EXTRA_ARGS=()
if [[ -n "$SCRIPT_DIR" && -f "${SCRIPT_DIR}/setup.py" ]]; then
  SETUP_SCRIPT="${SCRIPT_DIR}/setup.py"
  EXTRA_ARGS+=(--client-dir "$SCRIPT_DIR")
else
  # Zero-clone path: prompt for Hub URL via /dev/tty if omitted
  if [[ -z "$HUB_URL" ]]; then
    if [[ -r /dev/tty && -w /dev/tty && "$FORCE_NON_INTERACTIVE" != "true" ]]; then
      printf "DreamWiki Hub URL [http://127.0.0.1:8788]: " > /dev/tty
      read -r HUB_URL < /dev/tty || true
      HUB_URL="${HUB_URL:-http://127.0.0.1:8788}"
      EXTRA_ARGS+=(--hub-url "$HUB_URL")
    else
      echo "[DreamWiki] Error: --hub-url is required for zero-clone install." >&2
      exit 1
    fi
  fi
  CLEAN_URL="${HUB_URL%/}"
  TMP_SETUP="$(mktemp "${TMPDIR:-/tmp}/dreamwiki-setup.XXXXXX.py")"
  if ! curl -fsSL --noproxy '*' "${CLEAN_URL}/client/setup.py" -o "$TMP_SETUP"; then
    echo "[DreamWiki] Error: Failed to download ${CLEAN_URL}/client/setup.py" >&2
    exit 1
  fi
  SETUP_SCRIPT="$TMP_SETUP"
fi

# When piped (`curl ... | bash`), stdin is not a TTY; re-attach /dev/tty for interactive TUI
# unless running scripted non-interactive installation.
USE_TTY="false"
if [[ "$FORCE_NON_INTERACTIVE" != "true" ]]; then
  if [[ "$FORCE_INTERACTIVE" == "true" || "$HAS_HARNESSES" != "true" ]]; then
    if [[ ! -t 0 && -r /dev/tty && -w /dev/tty ]]; then
      USE_TTY="true"
    fi
  fi
fi

if [[ "$USE_TTY" == "true" ]]; then
  "$PYTHON_BIN" "$SETUP_SCRIPT" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} ${ARGS[@]+"${ARGS[@]}"} < /dev/tty
else
  "$PYTHON_BIN" "$SETUP_SCRIPT" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} ${ARGS[@]+"${ARGS[@]}"}
fi
