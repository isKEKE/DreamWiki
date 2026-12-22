# 04 · Workstation Onboarding & Multi-Machine Setup

Once your DreamWiki (Personal Memory Hub) server is running (see [03 · Server Deployment Guide](03-server-deployment.md)), attaching any laptop, desktop, fresh OS installation, or WSL environment takes under 30 seconds. Workstations remain completely stateless—no local databases, embedding models, or sync engines are required.

## Prerequisites

- **Server Ready**: A running DreamWiki v4.3 instance reachable over localhost, private LAN, or Tailscale/WireGuard (`curl -fsS http://<SERVER_IP>:8788/health` returns `"status": "ok"` and `"embed_status": "ready"`).
- **Python 3.10+** (standard library only — zero `pip install` needed on the client).
- One or more supported harnesses installed:
  - **Antigravity (AGY)**
  - **Pi Agents** (`@earendil-works/pi-coding-agent`)
  - **Codex CLI**

---

## Option A · One-Command Automated Setup (Recommended)

### Linux / macOS / WSL (Zero-Clone Direct from Your Server)

DreamWiki hosts its own client scripts at `GET /client/*`, so you do **not** even need to clone the repository on new Linux/macOS/WSL machines:

```bash
curl -fsSL "https://memory.example.com/client/install.sh" | bash -s -- \
  --hub-url "https://memory.example.com" \
  --fallback-url "http://192.168.1.100:8788" \
  --harnesses "agy,pi,codex"
```

Or from a local checkout:

```bash
bash ./client/install.sh \
  --hub-url "https://memory.example.com" \
  --fallback-url "http://192.168.1.100:8788" \
  --harnesses "agy,pi,codex"
```

Optional flags: `--min-score 0.62` (default `0.62`), `--token "<MEMORY_API_TOKEN>"`, `--device "<WORKSTATION_NAME>"`.

### Windows (PowerShell)

```powershell
git clone https://github.com/isKEKE/DreamWiki.git
cd DreamWiki

# Attach all three harnesses (safe JSON/TOML merge; preserves existing entries)
.\client\install.ps1 `
  -HubUrl "https://memory.example.com" `
  -FallbackUrl "http://192.168.1.100:8788" `
  -Harnesses "agy,pi,codex"
```

Optional parameters: `-MinScore 0.62` (default `0.62`), `-Token "<MEMORY_API_TOKEN>"`, `-Device "<WORKSTATION_NAME>"`.

### What the Installer Actually Does

The installer writes **only user-global configs** (never modifying any project workspace):

| Target | Installed / Updated Path | Behavior |
| :--- | :--- | :--- |
| **Shared Client Config** | `~/.memory-hub.json` | Stores `urls` (`[HubUrl, FallbackUrl]`), `min_score` (`0.62`), and optional `"token"` / `"device"` (preserves existing overrides on re-run) |
| **Unified Hook Script** | `~/.gemini/config/memory-hub/mem_hook.py` | Zero-dependency Python adapter shared by AGY and Codex (auto-sends Bearer token if configured; detects server version drift on first L0 load with 24h throttling) |
| **Antigravity (AGY)** | `~/.gemini/config/hooks.json`<br/>`~/.gemini/config/mcp_config.json` | Safely merges `personal-memory-hub` (`SessionStart`, `PreInvocation`, `Stop`) and `memory-hub` Streamable HTTP MCP |
| **Pi Agents** | `~/.pi/agent/extensions/memory-hub.ts`<br/>`~/.pi/agent/mcp.json` | Auto-discovered global extension (`session_start`, `before_agent_start`, `agent_end`, `agent_settled`) + merges `memory_hub` MCP |
| **Codex CLI** | `~/.codex/config.toml`<br/>`~/.codex/hooks.json` | Enables `[features] hooks = true`, adds `[mcp_servers.memory_hub]`, and merges `SessionStart`, `UserPromptSubmit`, `Stop` |

At the end, the installer automatically runs a live `/health` connectivity check against your hub.

---

## Keeping Workstations in Sync (Zero-Extra-RTT Drift Guard)

Whenever your DreamWiki server upgrades to a newer `client_version`, `mem_hook.py` piggybacks on the first-turn `GET /l0-index` response (zero extra network RTT) and appends a single-line `[DreamWiki Client Update]` reminder (throttled to at most once every 24 hours).

Upgrade a workstation hook in one command straight from your hub:

```bash
# Linux / macOS / WSL
curl -fsSL https://memory.example.com/client/mem_hook.py -o ~/.gemini/config/memory-hub/mem_hook.py && chmod 755 ~/.gemini/config/memory-hub/mem_hook.py
```

```powershell
# Windows PowerShell
Invoke-WebRequest -UseBasicParsing "https://memory.example.com/client/mem_hook.py" -OutFile "$HOME\.gemini\config\memory-hub\mem_hook.py"
```

For Pi Agents extension updates:

```bash
curl -fsSL https://memory.example.com/client/pi/memory-hub.ts -o ~/.pi/agent/extensions/memory-hub.ts
```

---

## Option B · Manual Installation

1. Create `~/.memory-hub.json`:
   ```json
   {
     "urls": [
       "https://memory.example.com",
       "http://192.168.1.100:8788"
     ],
     "min_score": 0.62
   }
   ```
   > **If `MEMORY_API_TOKEN` is enabled on your server**: add `"token": "<YOUR_MEMORY_API_TOKEN>"` to `~/.memory-hub.json` (or export `MEMORY_API_TOKEN`) and add `"Authorization": "Bearer <YOUR_MEMORY_API_TOKEN>"` to your MCP headers.
2. Copy `client/mem_hook.py` (or fetch from `<HUB_URL>/client/mem_hook.py`) to `~/.gemini/config/memory-hub/mem_hook.py`.
3. Merge the snippets from `client/configs/` into your harness configs (AGY, Pi Agents, Codex CLI).

---

## Verification Checklist on the New Machine

1. **Test the Hook Directly**:
   ```bash
   # AGY SessionStart intentionally returns {} (prevents subagent L0 waste)
   echo '{"hookEventName":"SessionStart","conversationId":"smoke"}' | python3 ~/.gemini/config/memory-hub/mem_hook.py --harness agy --event SessionStart

   # AGY PreInvocation injects L0 + 72h pulse + coordinate-first pointer hints
   echo '{"hookEventName":"PreInvocation","conversationId":"smoke","lastUserInput":"Explain always-on agents"}' | python3 ~/.gemini/config/memory-hub/mem_hook.py --harness agy --event PreInvocation
   ```
2. **Test the Live Agent Experience**:
   Open a brand-new blank session in **Antigravity** or **Pi Agents** and ask about a stored concept. Confirm that L0 + 72h pulse load automatically, relevant cards surface as compact `[MemPtr]` coordinates, and `memory_read` / `memory_search_raw` MCP tools respond immediately.
3. **Inspect the Constellation UI**:
   Open `https://memory.example.com/` (or `http://127.0.0.1:8788/`) in a browser and confirm the DreamWiki constellation renders cleanly.

---

## Common New-Machine Gotchas

- **System Proxy Intercepting LAN/Tailscale Traffic (Windows)**: Desktop proxy clients (Clash / Mihomo / V2Ray) often intercept `urllib` requests to `192.168.x.x` or `100.64.0.0/10` and return HTTP 502. `mem_hook.py` explicitly uses `urllib.request.ProxyHandler({})` to bypass OS proxies.
- **Self-Signed / Internal TLS**: If your HTTPS reverse proxy uses a private CA rather than Let's Encrypt, use the direct LAN/Tailscale `http://<IP>:8788` URL in `~/.memory-hub.json` (or install the CA root into your OS trust store).
- **WSL2 + Windows Dual Setup**: Run `install.ps1` in Windows PowerShell **and** `install.sh` inside WSL2 if you launch Pi/Codex from both environments. Both point to the exact same remote server.
