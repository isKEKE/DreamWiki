# 04 · Workstation Onboarding & Multi-Machine Setup

Once your DreamWiki (Personal Memory Hub) server is running (see [03 · Server Deployment Guide](03-server-deployment.md)), attaching any laptop, desktop, fresh OS installation, or WSL environment takes under 30 seconds. Workstations remain completely stateless—no local databases, embedding models, or sync engines are required.

## Prerequisites

- **Server Ready**: A running DreamWiki v4.4 instance reachable over localhost, private LAN, or Tailscale/WireGuard (`curl -fsS http://<SERVER_IP>:8788/health` returns `"status": "ok"` and `"embed_status": "ready"`).
- **Python 3.8+** (standard library only — zero `pip install` needed on the client).
- One or more supported harnesses installed:
  - **Claude Code**
  - **Codex CLI**
  - **Pi Agents** (`@earendil-works/pi-coding-agent`)
  - **Antigravity (AGY)**
  - Any generic MCP client (Cursor / Windsurf / Cline via the TUI MCP JSON snippet)

---

## Option A · Interactive TUI & One-Command Setup (Recommended)

You can also open the DreamWiki Constellation UI in your browser and click **⌘ Connect** in the top bar to copy pre-filled commands for your server URL.

### macOS / Linux / WSL (Zero-Clone Direct from Your Server)

DreamWiki hosts its zero-dependency interactive TUI wizard (`client/setup.py`) and thin launchers at `GET /client/*`, so no `git clone` is required:

```bash
# Launch interactive TUI (auto-detects installed harnesses, lets you pick with arrow keys & Space)
curl -fsSL "https://memory.example.com/client/install.sh" | bash -s -- --hub-url "https://memory.example.com"

# Or non-interactive selective install / upgrade
curl -fsSL "https://memory.example.com/client/install.sh" | bash -s -- \
  --hub-url "https://memory.example.com" \
  --fallback-url "http://192.168.1.100:8788" \
  --harnesses "claude,codex,pi"
```

Or from a local checkout:

```bash
bash ./client/install.sh
```

Optional flags: `--min-score 0.62` (default `0.62`), `--token "<MEMORY_API_TOKEN>"`, `--device "<WORKSTATION_NAME>"`, `--dry-run`, `--print-mcp`, `--non-interactive`.

### Windows (PowerShell 5.1 / 7 — Zero-Clone)

```powershell
# Zero-clone interactive TUI (no git clone needed)
$env:DREAMWIKI_HUB_URL = "https://memory.example.com"
irm "$env:DREAMWIKI_HUB_URL/client/install.ps1" | iex
```

Or from a local checkout (interactive TUI or scripted selective install):

```powershell
.\client\install.ps1 -HubUrl "https://memory.example.com" -Harnesses "claude,codex,pi,agy"
```

Optional parameters: `-FallbackUrl`, `-MinScore 0.62` (default `0.62`), `-Token "<MEMORY_API_TOKEN>"`, `-Device "<WORKSTATION_NAME>"`, `-NonInteractive`, `-DryRun`, `-PrintMcp`.

### What the Installer Actually Does (Zero Directory Pollution)

The installer writes **only user-global configs for the harnesses you explicitly select** (never creating config directories for unselected harnesses and never modifying project workspaces):

| Target | Installed / Updated Path | Behavior |
| :--- | :--- | :--- |
| **Shared Client Config** | `~/.memory-hub.json` | Stores `urls` (`[HubUrl, FallbackUrl]`), `min_score` (`0.62`), and optional `"token"` / `"device"` (preserves existing overrides on re-run) |
| **Shared Hook (Claude / Codex)** | `~/.dreamwiki/mem_hook.py` | Zero-dependency Python adapter installed only when Claude Code or Codex CLI is selected (avoids polluting `~/.gemini`) |
| **Claude Code** | `~/.claude/settings.json`<br/>`~/.claude.json` | Safely merges `SessionStart`, `UserPromptSubmit`, `Stop` hooks and HTTP `mcpServers.memory-hub` |
| **Codex CLI** | `~/.codex/config.toml`<br/>`~/.codex/hooks.json` | Enables `[features] hooks = true`, adds `[mcp_servers.memory_hub]`, and merges `SessionStart`, `UserPromptSubmit`, `Stop` (with `commandWindows` on Windows) |
| **Pi Agents** | `~/.pi/agent/extensions/memory-hub.ts`<br/>`~/.pi/agent/mcp.json` | Auto-discovered global extension with 0-RTT 24h drift guard + merges `memory_hub` MCP |
| **Antigravity (AGY)** | `~/.gemini/config/memory-hub/mem_hook.py`<br/>`~/.gemini/config/hooks.json`<br/>`~/.gemini/config/mcp_config.json` | Safely merges `personal-memory-hub` (`SessionStart`, `PreInvocation`, `Stop`) and `memory-hub` Streamable HTTP MCP |

Before installing, `setup.py` probes `GET /health`; after installing, it runs a live local hook smoke test to verify L0 injection.

---

## Keeping Workstations in Sync (Zero-Extra-RTT Drift Guard)

Whenever your DreamWiki server upgrades to a newer `client_version`, both `mem_hook.py` (Claude Code / Codex / AGY) and `client/pi/memory-hub.ts` (Pi Agents) piggyback on the normal first-turn `GET /l0-index` response (**zero extra HTTP requests**) and emit a single-line `[DreamWiki Client Update]` reminder (throttled to at most once every 24 hours).

Re-running the exact same one-line installer command upgrades client adapters in-place while preserving all custom settings in `~/.memory-hub.json` and harness configs.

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
