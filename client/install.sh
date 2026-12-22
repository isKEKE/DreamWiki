#!/usr/bin/env bash
# One-command Linux / macOS / WSL installer for Personal Memory Hub client adapters.
# Example:
#   bash ./client/install.sh --hub-url "https://memory.example.com" --fallback-url "http://192.168.1.100:8788"

set -euo pipefail

HUB_URL=""
FALLBACK_URL=""
MIN_SCORE="0.62"
HARNESSES="agy,pi,codex"
API_TOKEN=""
DEVICE_NAME=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hub-url) HUB_URL="$2"; shift 2 ;;
    --fallback-url) FALLBACK_URL="$2"; shift 2 ;;
    --min-score) MIN_SCORE="$2"; shift 2 ;;
    --harnesses) HARNESSES="$2"; shift 2 ;;
    --token) API_TOKEN="$2"; shift 2 ;;
    --device) DEVICE_NAME="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 --hub-url URL [--fallback-url URL] [--min-score 0.62] [--harnesses agy,pi,codex] [--token TOKEN] [--device NAME]"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$HUB_URL" ]]; then
  echo "Error: --hub-url is required" >&2
  exit 1
fi

SCRIPT_DIR=""
if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

python3 - "$HUB_URL" "$FALLBACK_URL" "$MIN_SCORE" "$HARNESSES" "$SCRIPT_DIR" "$API_TOKEN" "$DEVICE_NAME" <<'PY'
import json
import shutil
import sys
import urllib.request
from pathlib import Path

hub_url = sys.argv[1].strip().rstrip("/")
fallback_url = sys.argv[2].strip().rstrip("/")
min_score = float(sys.argv[3])
harnesses = {h.strip().lower() for h in sys.argv[4].split(",") if h.strip()}
client_dir = Path(sys.argv[5]) if sys.argv[5] else None
api_token = sys.argv[6].strip()
device_name = sys.argv[7].strip()[:48]
home = Path.home()

urls = [hub_url] + ([fallback_url] if fallback_url and fallback_url != hub_url else [])
mcp_url = f"{hub_url}/mcp"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def install_asset(local_rel: str, remote_asset: str, dst: Path, executable: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    local_src = (client_dir / local_rel) if client_dir is not None else None
    if local_src is not None and local_src.is_file():
        shutil.copyfile(local_src, dst)
    else:
        last_err = None
        for base in urls:
            try:
                with opener.open(f"{base}/client/{remote_asset}", timeout=5) as r:
                    dst.write_bytes(r.read())
                last_err = None
                break
            except Exception as exc:
                last_err = exc
        if last_err is not None:
            raise RuntimeError(f"Could not download /client/{remote_asset} from {urls}: {last_err}")
    if executable:
        dst.chmod(0o755)

cfg_path = home / ".memory-hub.json"
cfg_data = {}
if cfg_path.exists():
    try:
        raw_cfg = cfg_path.read_text(encoding="utf-8").strip()
        if raw_cfg:
            parsed = json.loads(raw_cfg)
            if isinstance(parsed, dict):
                cfg_data = parsed
    except Exception:
        cfg_data = {}

cfg_data["urls"] = urls
cfg_data["min_score"] = min_score
if api_token:
    cfg_data["token"] = api_token
if device_name:
    cfg_data["device"] = device_name
cfg_path.write_text(json.dumps(cfg_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"[OK] Wrote {cfg_path}")

hook_dir = home / ".gemini" / "config" / "memory-hub"
hook_dst = hook_dir / "mem_hook.py"
install_asset("mem_hook.py", "mem_hook.py", hook_dst, executable=True)
print(f"[OK] Installed {hook_dst}")

def merge_json(path: Path, updater):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if path.exists():
        raw = path.read_text(encoding="utf-8").strip()
        if raw:
            data = json.loads(raw)
    updater(data)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] Merged {path}")

if "agy" in harnesses:
    merge_json(home / ".gemini" / "config" / "hooks.json", lambda d: d.__setitem__("personal-memory-hub", {
        "enabled": True,
        "SessionStart": [{"type": "command", "command": 'python3 "./memory-hub/mem_hook.py" --harness agy --event SessionStart', "timeout": 5}],
        "PreInvocation": [{"type": "command", "command": 'python3 "./memory-hub/mem_hook.py" --harness agy --event PreInvocation', "timeout": 5}],
        "Stop": [{"type": "command", "command": 'python3 "./memory-hub/mem_hook.py" --harness agy --event Stop', "timeout": 5}],
    }))
    def _agy_mcp(d):
        entry = {"url": mcp_url}
        if api_token:
            entry["headers"] = {"Authorization": f"Bearer {api_token}"}
        d.setdefault("mcpServers", {})["memory-hub"] = entry
    merge_json(home / ".gemini" / "config" / "mcp_config.json", _agy_mcp)

if "pi" in harnesses:
    pi_ext_dir = home / ".pi" / "agent" / "extensions"
    install_asset("pi/memory-hub.ts", "pi/memory-hub.ts", pi_ext_dir / "memory-hub.ts")
    print(f"[OK] Installed {pi_ext_dir / 'memory-hub.ts'}")
    def _pi_mcp(d):
        entry = {"url": mcp_url, "exposure": "direct"}
        if api_token:
            entry["headers"] = {"Authorization": f"Bearer {api_token}"}
        d.setdefault("mcpServers", {})["memory_hub"] = entry
    merge_json(home / ".pi" / "agent" / "mcp.json", _pi_mcp)

if "codex" in harnesses:
    codex_dir = home / ".codex"
    codex_dir.mkdir(parents=True, exist_ok=True)
    def _codex_hooks(d):
        hooks = d.setdefault("hooks", {})
        for ev, msg in (
            ("SessionStart", "Loading personal memory L0 index"),
            ("UserPromptSubmit", "Recalling personal memory hints"),
            ("Stop", "Capturing turn to personal memory inbox"),
        ):
            entries = hooks.setdefault(ev, [])
            marker = f"--harness codex --event {ev}"
            if not any(marker in json.dumps(e) for e in entries):
                entries.append({
                    "hooks": [{
                        "type": "command",
                        "command": f'python3 "$HOME/.gemini/config/memory-hub/mem_hook.py" {marker}',
                        "timeout": 5,
                        "statusMessage": msg,
                    }]
                })
    merge_json(codex_dir / "hooks.json", _codex_hooks)

    toml_path = codex_dir / "config.toml"
    existing = toml_path.read_text(encoding="utf-8") if toml_path.exists() else ""
    additions = []
    if "[features]" not in existing:
        additions.append("[features]\nhooks = true\n")
    elif "hooks = true" not in existing:
        print(f"[WARN] Please ensure `hooks = true` is set under [features] in {toml_path}")
    if "[mcp_servers.memory_hub]" not in existing:
        additions.append(f'[mcp_servers.memory_hub]\nurl = "{mcp_url}"\n')
    if additions:
        sep = "\n" if existing and not existing.endswith("\n") else ""
        toml_path.write_text(existing + sep + "\n".join(additions), encoding="utf-8")
        print(f"[OK] Updated {toml_path}")
    else:
        print(f"[OK] {toml_path} already configured")

ok = False
for base in urls:
    try:
        with opener.open(f"{base}/health", timeout=3) as r:
            h = json.loads(r.read().decode("utf-8"))
            print(f"[PASS] Connected to {base} (version={h.get('version')}, docs={h.get('doc_count')}, embed={h.get('embed_status')}, head={h.get('repo_head')})")
            ok = True
            break
    except Exception as e:
        print(f"[WARN] Could not reach {base}: {e}")
if not ok:
    print("[WARN] Server unreachable right now. Hooks will degrade silently until your network/Tailscale connects.")
PY
