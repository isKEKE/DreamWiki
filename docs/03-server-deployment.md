# 03 · Server Deployment Guide (NAS / VPS)

This guide explains how to deploy **DreamWiki (Personal Memory Hub) v3.0** from scratch on any Linux NAS, homelab server, or VPS running Docker.

> **Resource Footprint**: Runs cleanly on a lightweight CPU-only box (e.g., 2–4 cores, >= 1 GB free RAM, ~500 MB disk including the ~220 MB multilingual ONNX embedding model). Zero external database or GPU is required on the server.

---

## 1. Create Your Private Memory Data Repository

Keep your **personal memory data** completely separate from this application code repository:

1. Create a **private** Git repository named `personal-memory` on your self-hosted Gitea (or GitHub/GitLab).
2. Bootstrap it from `wiki-template/`:
   ```bash
   mkdir -p /srv/memory-hub/{app,repo,index,inbox,models,ssh}
   cp -r wiki-template/. /srv/memory-hub/repo/
   ```
3. Customize `index.md` and the example cards under `wiki/` with your own preferences and initial concepts.

---

## 2. Create a Least-Privilege SSH Deploy Key

Never put your main admin Git token inside a long-running container. Generate a dedicated SSH key scoped **only** to `personal-memory`:

```bash
ssh-keygen -t ed25519 -N "" -C "memory-hub@server" -f /srv/memory-hub/ssh/id_ed25519
chmod 700 /srv/memory-hub/ssh
chmod 600 /srv/memory-hub/ssh/id_ed25519
cat /srv/memory-hub/ssh/id_ed25519.pub
```

In your Git server's repository settings (`personal-memory -> Settings -> Deploy Keys`):
- Add the public key with **Write Access enabled** (`read_only = false`).

Push the initial seed commit from `/srv/memory-hub/repo`:

```bash
cd /srv/memory-hub/repo
git init
git checkout -B main
git config user.name "Memory Hub"
git config user.email "memory-hub@example.local"
git remote add origin ssh://git@<YOUR_GIT_HOST>:<GIT_SSH_PORT>/<YOUR_USER>/personal-memory.git
git add -A
git commit -m "bootstrap: initialize personal-memory wiki"
GIT_SSH_COMMAND="ssh -i /srv/memory-hub/ssh/id_ed25519 -o StrictHostKeyChecking=accept-new -o IdentitiesOnly=yes" \
  git push -u origin main
```

---

## 3. Copy Server Files & Configure `.env`

Copy **all** runtime server modules and the static Constellation UI into `/srv/memory-hub/app/`:

```bash
cp server/Dockerfile server/requirements.txt \
   server/indexer.py server/quarantine.py server/connectors.py \
   server/dream_worker.py server/server.py \
   /srv/memory-hub/app/
cp -r server/static /srv/memory-hub/app/static
cp server/.env.example /srv/memory-hub/.env
chmod 600 /srv/memory-hub/.env
```

Edit `/srv/memory-hub/.env` (key v3.0 knobs highlighted below):

```env
# Display / Localization / Git metadata
UI_LOCALE=en                          # en | zh-CN
MEMORY_OWNER_NAME=user
MEMORY_REPO_WEB_URL=https://git.example.com/youruser/personal-memory
GIT_USER_NAME=Memory Hub
GIT_USER_EMAIL=memory-hub@example.local
GIT_REMOTE_URL=ssh://git@git.example.com:2222/youruser/personal-memory.git

# Optional Bearer Token Authentication (v2.5+)
# Leave EMPTY for zero-friction private LAN / Tailscale access.
# Set a strong random token before exposing behind a shared or public reverse proxy.
MEMORY_API_TOKEN=

# Epistemic Governance & Zero-Burden Self-Healing (v3.0)
QUARANTINE_CORE_INDEX=true            # Always quarantine wiki/profile/* and abnormal index.md diffs
INDEX_AUTO_PASS_MAX_CHANGE_RATIO=0.20 # Auto-pass purely additive index.md appends <= 20% changed lines
VOLATILE_STALE_DAYS=60                # Trigger JIT verification hints in /recall after 60 days
VOLATILE_HALF_LIFE_DAYS=90            # Smooth decay half-life (volatile cards only; timeless/evolving stay 1.0x)
VOLATILE_DECAY_FLOOR=0.75             # Gentle floor so dormant volatile cards never disappear
ARCHIVE_RAW_TO_GIT=true               # Set false to keep raw transcripts local-only (/data/inbox/archive)

# Multilingual ONNX embedding model (~220 MB, cached in /data/models)
EMBED_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
# Optional mirror if HuggingFace direct access is slow (e.g., https://hf-mirror.com)
HF_ENDPOINT=https://huggingface.co

# Dream Worker (OpenAI-compatible endpoint)
DREAM_ENABLED=true
DREAM_API_BASE=https://api.deepseek.com/v1
DREAM_MODEL=deepseek-flash
# Optional tiered routing: cheap model for Triage, stronger model for Consolidation
# DREAM_TRIAGE_MODEL=
# DREAM_CONSOLIDATE_MODEL=
# DREAM_REASONING_EFFORT=low
# DREAM_API_PROXY=
DREAM_API_KEY=<YOUR_API_KEY>

# Cost-aware off-peak / weekend schedule (container TZ defaults to Asia/Shanghai; override in Compose)
DREAM_WEEKDAY_HOURS=0
DREAM_WEEKDAY_ALLOW_AUTO_BATCH=false
DREAM_PEAK_WINDOWS=09:00-12:00,14:00-18:00
DREAM_WEEKEND_INTERVAL_MINUTES=120
DREAM_WEEKEND_AUTO_MIN_ITEMS=6
DREAM_WEEKEND_COOLDOWN_MINUTES=90
DREAM_MAX_BATCH_ITEMS=30
DREAM_OUTPUT_LANGUAGE=English         # English | Chinese
```

> **Model Selection Notes**:
> - **Cloud Low-Cost / Tiered Models (Recommended)**: Any OpenAI-compatible chat completions API (DeepSeek, Gemini, OpenAI, etc.). You can pair a fast model in `DREAM_TRIAGE_MODEL` with a stronger synthesis model in `DREAM_CONSOLIDATE_MODEL`. Runs 24x7 even when your workstation is powered off.
> - **Local GPU Fallback**: Point `DREAM_API_BASE` to a local `llama.cpp` / Ollama / vLLM server (e.g., `http://<gpu-host>:11434/v1`) and set `DREAM_API_KEY=local`. If the GPU machine sleeps, failed dream runs leave inbox items safely queued for the next wake cycle.

---

## 4. Launch with Docker Compose

Copy `server/docker-compose.example.yaml` to your Compose directory, adjust the volume paths, `GIT_REMOTE_URL`, `TZ`, and LAN/Tailscale port bindings, then build and start:

```bash
docker compose -f docker-compose.memory-hub.yaml up -d --build
```

### Verify Startup

Wait ~10–30 seconds on the very first run while `paraphrase-multilingual-MiniLM-L12-v2` downloads into `/srv/memory-hub/models` (subsequent restarts reuse the cached model and `sha256` vector cache to become ready in ~2–5 seconds):

```bash
# If MEMORY_API_TOKEN is set, add: -H "Authorization: Bearer <YOUR_TOKEN>" to protected routes below

# 1. Check health and confirm version == "3.0.0" and embed_status == "ready" (always open)
curl -s http://<SERVER_LAN_IP>:8788/health | python3 -m json.tool

# 2. Verify hybrid + PPR recall latency, freshness_factor, and JIT hints
curl -s -X POST http://<SERVER_LAN_IP>:8788/recall \
  -H "Content-Type: application/json" \
  -d '{"query": "Explain always-on agents"}' | python3 -m json.tool

# 3. Inspect stale volatile cards & live freshness_factor
curl -s http://<SERVER_LAN_IP>:8788/audit/stale | python3 -m json.tool

# 4. Verify Dream LLM connectivity
curl -s -X POST http://<SERVER_LAN_IP>:8788/dream/test-llm | python3 -m json.tool

# 5. Verify Streamable HTTP MCP handshake (should list 10 tools)
curl -s -X POST http://<SERVER_LAN_IP>:8788/mcp \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}' | python3 -m json.tool
```

Open `http://<SERVER_LAN_IP>:8788/` (or your HTTPS reverse-proxy URL) in a browser to inspect the **DreamWiki v3.0 Constellation UI**.

---

## 5. Reverse Proxy & Security Boundary

**Never expose DreamWiki to the public internet with `MEMORY_API_TOKEN` empty.** It holds your personal notes, Dream triggers, and Git write endpoints.

Choose one of two supported network postures:

1. **Private LAN / Tailscale Zero-Friction Mode (Recommended for personal homelabs)**:
   - Bind ports exclusively to private LAN + Tailscale interfaces (or restrict your internal Nginx/Caddy reverse proxy to `192.168.0.0/16` and `100.64.0.0/10` / Tailnet ACLs).
   - Keep `MEMORY_API_TOKEN=` empty for zero-friction hook & MCP access.
2. **Shared Network / Public Reverse Proxy Mode**:
   - Set a strong random `MEMORY_API_TOKEN` in `/srv/memory-hub/.env` and configure `"token"` in workstation `~/.memory-hub.json` + `Authorization: Bearer <token>` in MCP clients.
   - All write routes, `/dream/*`, `/connectors/*`, `/quarantine/*`, `/reindex`, and `/mcp` enforce constant-time Bearer token verification while `GET /health` remains open for probes.

Additional built-in defenses:
- **Nginx Reverse Proxy Settings**: Enable `proxy_buffering off;` and `proxy_read_timeout 300s;` so Streamable HTTP MCP and `/dream/trigger` requests never time out.
- **SSRF Protection on `/connectors/clip`**: Strictly permits `http`/`https`, validates DNS-resolved IPs on every redirect hop (blocking loopback, RFC1918 private, link-local `169.254.0.0/16`, CGNAT `100.64.0.0/10`, multicast, and reserved ranges), and caps fetched payloads at 2 MB.
- **Raw Archive Privacy (`ARCHIVE_RAW_TO_GIT`)**: Set `ARCHIVE_RAW_TO_GIT=false` if you prefer only distilled Wiki cards in your Git history (redacted raw batches still archive locally under `/data/inbox/archive/`).
