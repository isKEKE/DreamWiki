# 03 · Server Deployment Guide (NAS / VPS)

This guide explains how to deploy the **Memory Hub** server from scratch on any Linux NAS, homelab server, or VPS running Docker.

> **Resource Footprint**: Runs cleanly on a lightweight CPU-only box (e.g., 2–4 cores, >= 1 GB free RAM, ~500 MB disk including the ~220 MB multilingual ONNX embedding model). No GPU is required on the server.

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

Copy `server/` files into `/srv/memory-hub/app/`:

```bash
cp server/Dockerfile server/requirements.txt server/indexer.py server/dream_worker.py server/server.py \
   /srv/memory-hub/app/
cp server/.env.example /srv/memory-hub/.env
chmod 600 /srv/memory-hub/.env
```

Edit `/srv/memory-hub/.env`:

```env
# Multilingual ONNX embedding model (~220 MB, cached in /data/models)
EMBED_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

# Optional: set to https://hf-mirror.com if HuggingFace direct access is slow
HF_ENDPOINT=https://huggingface.co

# Optional UI link displayed on the GET / status dashboard
MEMORY_REPO_WEB_URL=https://git.example.com/youruser/personal-memory

# Dream Worker (OpenAI-compatible endpoint)
DREAM_ENABLED=true
DREAM_API_BASE=https://api.deepseek.com/v1
DREAM_MODEL=deepseek-flash
DREAM_API_KEY=<YOUR_API_KEY>

# Cost-aware off-peak / weekend schedule (container TZ defaults to Asia/Shanghai; override in Compose)
DREAM_WEEKDAY_HOURS=0
DREAM_WEEKDAY_ALLOW_AUTO_BATCH=false
DREAM_PEAK_WINDOWS=09:00-12:00,14:00-18:00
DREAM_WEEKEND_INTERVAL_MINUTES=120
DREAM_WEEKEND_AUTO_MIN_ITEMS=6
DREAM_WEEKEND_COOLDOWN_MINUTES=90
DREAM_MAX_BATCH_ITEMS=30
```

> **Model Selection Notes**:
> - **Cloud Low-Cost Model (Recommended)**: Any OpenAI-compatible chat completions API (DeepSeek `deepseek-flash`, Gemini Flash, OpenAI mini, etc.). Runs 24x7 even when your workstation is powered off.
> - **Local GPU Fallback**: Point `DREAM_API_BASE` to a local `llama.cpp` / Ollama / vLLM server (e.g., `http://<gpu-host>:11434/v1`) and set `DREAM_API_KEY=local`. If the GPU machine sleeps, failed dream runs leave inbox items safely queued for the next wake cycle.

---

## 4. Launch with Docker Compose

Copy `server/docker-compose.example.yaml` to your Compose directory, adjust the volume paths, `GIT_REMOTE_URL`, `TZ`, and LAN/Tailscale port bindings, then build and start:

```bash
docker compose -f docker-compose.memory-hub.yaml up -d --build
```

### Verify Startup

Wait ~10–30 seconds on the very first run while `paraphrase-multilingual-MiniLM-L12-v2` downloads into `/srv/memory-hub/models` (subsequent restarts reuse the cached model and become ready in ~2 seconds):

```bash
# 1. Check health and confirm embed_status == "ready"
curl -s http://<SERVER_LAN_IP>:8788/health | python3 -m json.tool

# 2. Verify hybrid recall latency and results
curl -s -X POST http://<SERVER_LAN_IP>:8788/recall \
  -H "Content-Type: application/json" \
  -d '{"query": "Explain always-on agents"}' | python3 -m json.tool

# 3. Verify Dream LLM connectivity
curl -s -X POST http://<SERVER_LAN_IP>:8788/dream/test-llm | python3 -m json.tool

# 4. Verify Streamable HTTP MCP handshake
curl -s -X POST http://<SERVER_LAN_IP>:8788/mcp \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}' | python3 -m json.tool
```

---

## 5. Reverse Proxy & Private Network Access

**Never expose Memory Hub directly to the public internet without strong authentication.** It holds your personal notes and write endpoints.

Recommended network boundary:
- Bind ports exclusively to **private LAN + Tailscale** interfaces (or put it behind an internal Nginx/Caddy reverse proxy restricted to `192.168.0.0/16` and `100.64.0.0/10` / Tailnet CIDR).
- When using Nginx reverse proxy for `https://memory.example.com/`:
  - Enable `proxy_buffering off;` and `proxy_read_timeout 300s;` so both Streamable HTTP MCP and long-running `/dream/trigger` requests never time out.
  - Because the service is already isolated to your private LAN/Tailnet, you can keep `auth_policy: none` for zero-friction hook & MCP access.
