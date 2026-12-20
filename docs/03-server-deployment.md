# 03 · Server Deployment Guide (NAS / VPS)

This guide explains how to deploy **DreamWiki (Personal Memory Hub) v4.0** from scratch on any Linux NAS, homelab server, or VPS running Docker, plus optional dual-compute single-space `Qwen3-Embedding-0.6B-Q8_0` failover across a Windows GPU workstation and a 24/7 NAS CPU fallback.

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
   server/embeddings.py server/indexer.py server/health_xray.py server/quarantine.py server/connectors.py \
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

# Embedding Engine (v4.0)
# Single-container default: leave EMBED_ENDPOINTS empty for local CPU fastembed (~220 MB in /data/models).
# Dual-compute single-space failover (Windows GPU primary -> NAS CPU fallback, identical GGUF & --pooling last):
# EMBED_ENDPOINTS=http://<WIN_LAN_OR_TAILSCALE_IP>:8790/v1,http://qwen3-embed-nas:8790/v1
# EMBED_MODEL=Qwen3-Embedding-0.6B-Q8_0
EMBED_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
EMBED_ENDPOINTS=
EMBED_CONNECT_TIMEOUT_MS=300
EMBED_COOLDOWN_S=30
HF_ENDPOINT=https://huggingface.co

# L3 Lossless Cold-Tier Recall (v4.0)
L3_RAW_ENABLED=true
L3_AUTO_FALLBACK_MAX_ITEMS=2
L3_PENDING_RECALL_MIN_SCORE=0.48
L3_ARCHIVE_RECALL_MIN_SCORE=0.52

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

# 1. Check health and confirm version == "4.0.0" and embed_status == "ready" (always open)
curl -s http://<SERVER_LAN_IP>:8788/health | python3 -m json.tool

# 2. Verify hybrid + PPR recall latency, matched_section, freshness_factor, and L3 fallback
curl -s -X POST http://<SERVER_LAN_IP>:8788/recall \
  -H "Content-Type: application/json" \
  -d '{"query": "Explain always-on agents"}' | python3 -m json.tool

# 3. Verify explicit L3 lossless cold-tier search
curl -s -X POST http://<SERVER_LAN_IP>:8788/raw/search \
  -H "Content-Type: application/json" \
  -d '{"query": "port 7600", "top_k": 5}' | python3 -m json.tool

# 4. Inspect stale volatile cards & live freshness_factor
curl -s http://<SERVER_LAN_IP>:8788/audit/stale | python3 -m json.tool

# 5. Verify Dream LLM connectivity
curl -s -X POST http://<SERVER_LAN_IP>:8788/dream/test-llm | python3 -m json.tool

# 6. Verify Streamable HTTP MCP handshake (should list 11 tools including memory_search_raw)
curl -s -X POST http://<SERVER_LAN_IP>:8788/mcp \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}' | python3 -m json.tool
```

Open `http://<SERVER_LAN_IP>:8788/` (or your HTTPS reverse-proxy URL) in a browser to inspect the **DreamWiki v4.0 Constellation UI**.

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

---

## 6. Optional v4.0 Dual-Compute Single-Space `Qwen3-Embedding` Failover (Windows GPU + NAS CPU)

For top-tier bilingual CJK+English semantic precision at **\$0 cloud cost** without forcing your Windows PC to stay on 24/7:

1. **Use the exact same GGUF & pooling on both nodes**: Place identical SHA-256 `Qwen3-Embedding-0.6B-Q8_0.gguf` files on your Windows GPU workstation (`D:\tools\qwen3-embed\`) and your NAS (`/srv/memory-hub/models/`), running `llama-server --embeddings --pooling last` on both.
2. **Windows zero-window auto-start**:
   ```powershell
   powershell -ExecutionPolicy Bypass -File client\embed-win\install_win_embed.ps1 -InstallDir D:\tools\qwen3-embed -StartNow
   ```
   Pause/resume anytime before heavy 3A gaming or ComfyUI runs via:
   ```powershell
   powershell -ExecutionPolicy Bypass -File client\embed-win\toggle_win_embed.ps1 -Action toggle
   ```
3. **NAS 24/7 CPU fallback**: Start the optional `qwen3-embed-nas` sibling service (`-t 3` leaves headroom for other NAS workloads):
   ```bash
   docker compose --profile qwen3-cpu up -d
   ```
4. **Verify vector-space parity (`cosine > 0.999`) before enabling**:
   ```bash
   python client/embed-win/verify_embed_parity.py \
     --primary http://127.0.0.1:8790/v1 \
     --fallback http://<NAS_LAN_IP>:8790/v1 \
     --min-cosine 0.999
   ```
5. **Configure ordered failover in `/srv/memory-hub/.env`**:
   ```env
   EMBED_MODEL=Qwen3-Embedding-0.6B-Q8_0
   EMBED_ENDPOINTS=http://<WIN_LAN_OR_TAILSCALE_IP>:8790/v1,http://qwen3-embed-nas:8790/v1
   EMBED_CONNECT_TIMEOUT_MS=300
   EMBED_COOLDOWN_S=30
   ```
   When Windows is online, DreamWiki hits the RTX GPU (~3–8 ms); when Windows powers off, the 300ms fast-fail circuit-breaker routes seamlessly to `qwen3-embed-nas` (~200 ms) in the exact same vector space with zero backfill drift.

---

## 7. Optional v4.2 Decoupled Clean-Room Deep Dream Surgeon Container

The server remains a lightweight single container with **zero** extra LLMs. To run periodic global deduplication, contradiction resolution, and anti-bloat splitting using an external strong agent (default `AGY` + idle `Claude Opus 5.5` quota, pluggable to `pi` / `codex`):

1. **Build the Clean-Room image** (never copies host credentials or personal hooks; `AGY_DISABLE_HOST_HOOKS=1` is baked in):
   ```bash
   docker build -f surgeon/Dockerfile -t dreamwiki-surgeon:latest .
   ```
   Pass `--build-arg SURGEON_AGENT_INSTALL_CMD="..."` if bundling a Linux agent CLI inside the image.
2. **Freeze a Day-0 baseline & extract sanitized 7-day golden queries**:
   ```bash
   curl -s -X POST http://<SERVER_IP>:8788/audit/baseline \
     -H "Content-Type: application/json" -d '{"days":7,"save":true,"label":"day0"}' > day0_baseline.json
   python surgeon/verify_gates.py extract-golden \
     --brain-dir ~/.gemini/antigravity/brain --days 7 --out golden_queries.json
   ```
3. **Run an isolated dry-run cycle** (automatically checks the triple-AND gate, clones to `deep-dream/YYYY-MM-DD`, and runs Gate 1 + Gate 2 without touching `main`):
   ```bash
   python surgeon/runner.py \
     --hub-url http://<SERVER_IP>:8788 \
     --repo-url ssh://git@<YOUR_GIT_HOST>:2222/<USER>/personal-memory.git \
     --golden-queries golden_queries.json \
     --output-dir ./surgeon_runs/latest \
     --dry-run
   ```
   See `surgeon/docker-compose.surgeon.example.yaml` for standalone named-volume auth (`surgeon_auth`) and 3-day cron scheduling. After manually approving and merging an isolated branch into `main`, refresh the server watermark via `POST /audit/surgeon-watermark`.
