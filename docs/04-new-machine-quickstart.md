# 04 · Workstation Onboarding & Multi-Machine Setup

Once the DreamWiki (Personal Memory Hub) server is deployed (see [03 · Server Deployment Guide](03-server-deployment.md)), attaching any laptop, desktop, fresh OS installation, or WSL environment takes less than three minutes. Workstations remain completely stateless—no local databases, embedding models, or sync engines are required.

## Prerequisites

- **Server Ready**: A running DreamWiki v3.1 instance reachable over your private LAN or Tailscale/WireGuard tailnet (`curl -fsS https://memory.example.com/health` or `http://<SERVER_IP>:8788/health` returns `"status": "ok"` and `"embed_status": "ready"`).
- **Python 3.10+** (standard library only — zero `pip install` needed on the client).
- One or more supported harnesses installed:
  - **Antigravity (AGY)**
  - **Pi Agents** (`@earendil-works/pi-coding-agent`)
  - **Codex CLI**

---

## Option A · One-Command Automated Setup (Recommended)

### Windows (PowerShell)

```powershell
git clone https://github.com/isKEKE/DreamWiki.git
cd DreamWiki

# Attach all three harnesses (safe JSON/TOML merge; never clobbers existing entries)
.\client\install.ps1 `
  -HubUrl "https://memory.example.com" `
  -FallbackUrl "http://192.168.1.100:8788" `
  -Harnesses "agy,pi,codex"
```

### Linux / macOS / WSL (Bash)

```bash
git clone https://github.com/isKEKE/DreamWiki.git
cd DreamWiki

bash ./client/install.sh \
  --hub-url "https://memory.example.com" \
  --fallback-url "http://192.168.1.100:8788" \
  --harnesses "agy,pi,codex"
```

### What the Installer Actually Does

The installer writes **only user-global configs** (never modifying any project workspace):

| Target | Installed / Updated Path | Behavior |
| :--- | :--- | :--- |
| **Shared Client Config** | `~/.memory-hub.json` | Stores your `urls` list (`[HubUrl, FallbackUrl]`), `min_score` (`0.52`), and optional `"token"` (when server `MEMORY_API_TOKEN` is enabled) |
| **Unified Hook Script** | `~/.gemini/config/memory-hub/mem_hook.py` | Zero-dependency Python adapter shared by AGY and Codex (automatically sends `Authorization: Bearer <token>` if configured) |
| **Antigravity (AGY)** | `~/.gemini/config/hooks.json`<br/>`~/.gemini/config/mcp_config.json` | Safely merges `personal-memory-hub` (`SessionStart`, `PreInvocation`, `Stop`) and `memory-hub` Streamable HTTP MCP |
| **Pi Agents** | `~/.pi/agent/extensions/memory-hub.ts`<br/>`~/.pi/agent/mcp.json` | Auto-discovered global extension (`session_start`, `before_agent_start`, `agent_end`, `agent_settled`) + merges `memory_hub` MCP |
| **Codex CLI** | `~/.codex/config.toml`<br/>`~/.codex/hooks.json` | Enables `[features] hooks = true`, adds `[mcp_servers.memory_hub]`, and merges `SessionStart`, `UserPromptSubmit`, `Stop` |

At the end, the installer automatically runs a live connectivity & recall smoke test against your hub.

---

## Option B · Manual Installation

If you prefer full manual control:

1. Create `~/.memory-hub.json`:
   ```json
   {
     "urls": [
       "https://memory.example.com",
       "http://192.168.1.100:8788"
     ],
     "min_score": 0.52
   }
   ```
   > **If `MEMORY_API_TOKEN` is enabled on your server**:
   > - Add `"token": "<YOUR_MEMORY_API_TOKEN>"` to `~/.memory-hub.json` (or export `MEMORY_API_TOKEN` in your shell) for `mem_hook.py`, and add `"Authorization": "Bearer <YOUR_MEMORY_API_TOKEN>"` to your Streamable HTTP MCP headers. (For private LAN/Tailnet deployments with `MEMORY_API_TOKEN=` empty, omit `"token"`.)
2. Copy `client/mem_hook.py` to `~/.gemini/config/memory-hub/mem_hook.py`.
3. Merge the snippets from `client/configs/` into your harness configs:
   - AGY: `client/configs/agy-hooks.example.json` -> `~/.gemini/config/hooks.json`, and `client/configs/agy-mcp.example.json` -> `~/.gemini/config/mcp_config.json`.
   - Pi Agents: copy `client/pi/memory-hub.ts` -> `~/.pi/agent/extensions/memory-hub.ts`, and merge `client/configs/pi-mcp.example.json` -> `~/.pi/agent/mcp.json`.
   - Codex CLI: merge `client/configs/codex-config.example.toml` -> `~/.codex/config.toml`, and `client/configs/codex-hooks.example.json` -> `~/.codex/hooks.json`.

---

## Verification Checklist on the New Machine

1. **Test the Hook Directly (Zero Guessing)**:
   ```bash
   echo '{"hookEventName":"SessionStart","conversationId":"smoke"}' | python3 ~/.gemini/config/memory-hub/mem_hook.py --harness agy --event SessionStart
   echo '{"hookEventName":"PreInvocation","conversationId":"smoke","lastUserInput":"Explain always-on agents"}' | python3 ~/.gemini/config/memory-hub/mem_hook.py --harness agy --event PreInvocation
   ```
   Confirm the first command returns `<personal_memory_l0_index>` and the second returns `[Personal Memory Recall · Soft Hints]` (including JIT epistemic guidance if an aged `volatile` card matches).
2. **Test the Live Agent Experience**:
   Open a brand-new blank session in **Antigravity** or **Pi Agents** (in *any* folder) and ask a short conceptual question related to one of your stored ideas. Verify that:
   - The session automatically receives your L0 worldview index;
   - Relevant cards surface as soft hints before generation (with 7-predicate PPR multi-hop associations);
   - The assistant naturally connects the new topic to your prior concepts.
3. **Inspect the Constellation UI**:
   Open `https://memory.example.com/` in a desktop browser and verify the **DreamWiki v3.1** knowledge constellation loads with your nodes, typed edges, and observation-age indicators.
4. **Optional — Local Obsidian Editing**:
   Clone your private `personal-memory` repo on the new machine and open it as an Obsidian vault. Whenever you edit notes manually and `git push`, call `POST https://memory.example.com/reindex?pull=true` (recomputes embeddings incrementally only for changed cards; append `&full=true` if you ever want a full-corpus rebuild).

---

## Common New-Machine Gotchas

- **System Proxy Intercepting LAN/Tailscale Traffic (Windows)**: Desktop proxy clients (Clash / Mihomo / V2Ray) often intercept `urllib` requests to `192.168.x.x` or `100.64.0.0/10` and return HTTP 502. `mem_hook.py` explicitly uses `urllib.request.ProxyHandler({})` to bypass OS proxies for local hub calls. If you also configure `https://memory.example.com` as your primary URL, ensure your local DNS / proxy bypass list treats `*.example.com` as `DIRECT`.
- **Self-Signed / Internal TLS**: If your HTTPS reverse proxy uses a private CA rather than Let's Encrypt, use the direct LAN/Tailscale `http://<IP>:8788` URL in `~/.memory-hub.json` (or install the CA root into your OS trust store).
- **WSL2 + Windows Dual Setup**: Run `install.ps1` in Windows PowerShell **and** `install.sh` inside WSL2 if you launch Pi/Codex from both environments. Both point to the exact same remote server.
- **Upgrading from v2.x to v3.0**: Workstation hooks and MCP configs are 100% backward-compatible—no reinstall is required when upgrading the server from v2.0/v2.5 to v3.0.
