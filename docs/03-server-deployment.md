# 03 · Server Deployment Guide (Turnkey GHCR / NAS / VPS)

This guide covers deploying **DreamWiki (Personal Memory Hub) v4.3** in two clean tiers:

1. **30-Second Turnkey Single-Container Quickstart (Recommended for most users)** — pull the prebuilt multi-arch GHCR image (`linux/amd64`, `linux/arm64`) with zero manual directory setup or local compilation. Empty `/data/repo` volumes auto-bootstrap safely from the bundled `wiki-template/`.
2. **Advanced Self-Hosted & Hybrid Topology** — bind-mount a private `personal-memory` Git repo, enable same-host `--profile qwen3-cpu`, or wire cross-machine Windows RTX GPU -> NAS CPU failover via `.env`.

> **Resource Footprint**: Runs cleanly on a lightweight CPU-only box (2–4 cores, >= 1 GB free RAM, ~500 MB disk including the ~220 MB built-in `fastembed` ONNX model). Zero external database or GPU is required on the server.

---

## 1. 30-Second Turnkey Quickstart (GHCR Prebuilt Image)

No cloning of `wiki-template/`, no manual `mkdir`, and no `.env` file is required to get started:

```bash
curl -fsSLO https://raw.githubusercontent.com/isKEKE/DreamWiki/main/docker-compose.yml
docker compose up -d
```

What happens automatically on first boot:
- Pulls `ghcr.io/iskeke/dreamwiki:latest` (multi-arch `amd64`/`arm64`).
- Detects that `/data/repo` is completely empty and safely copies `wiki-template/` into `/data/repo` with an initial local Git commit (`bootstrapped: true`). **Existing non-empty repos are strictly skipped and never overwritten.**
- Starts built-in CPU `fastembed` (`paraphrase-multilingual-MiniLM-L12-v2`) and binds safely to `127.0.0.1:8788`.
- Serves the Constellation UI at `http://127.0.0.1:8788/` and hosts ready-to-fetch client adapters at `/client/{mem_hook.py,install.sh,install.ps1,pi/memory-hub.ts}`.

To expose on a private LAN or Tailscale IP (never public internet without `MEMORY_API_TOKEN`):

```bash
DREAMWIKI_BIND=192.168.1.100:8788 docker compose up -d
```

### Verify Startup

Wait ~10–30 seconds on the very first run while `fastembed` downloads into the `dreamwiki_models` volume (subsequent restarts reuse cached vectors and become ready in ~2–5 seconds):

```bash
# 1. Check health: confirm status == "ok", version == "4.3.0", client_version == "4.3.0", embed_status == "ready"
curl -fsS http://127.0.0.1:8788/health | python3 -m json.tool

# 2. Verify Streamable HTTP MCP handshake (should list all 12 tools)
curl -fsS -X POST http://127.0.0.1:8788/mcp \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}' | python3 -m json.tool
```

Then attach your workstations with a single command straight from the running server (see [04 · Workstation Onboarding](04-new-machine-quickstart.md)):

```bash
curl -fsSL http://127.0.0.1:8788/client/install.sh | bash -s -- --hub-url http://127.0.0.1:8788
```

---

## 2. Production NAS / VPS Setup (Private `personal-memory` Git Repo)

For long-term personal knowledge ownership, bind-mount your own **private** `personal-memory` Git repository and keep server-local `.env` secrets outside Git.

### 2.1 Prepare Your Private Data Repository & Deploy Key

1. Create a **private** Git repository named `personal-memory` on your self-hosted Gitea (or GitHub/GitLab).
2. Generate a least-privilege SSH deploy key scoped **only** to `personal-memory`:
   ```bash
   mkdir -p /srv/memory-hub/{repo,index,inbox,models,ssh}
   ssh-keygen -t ed25519 -N "" -C "memory-hub@server" -f /srv/memory-hub/ssh/id_ed25519
   chmod 700 /srv/memory-hub/ssh
   chmod 600 /srv/memory-hub/ssh/id_ed25519
   cat /srv/memory-hub/ssh/id_ed25519.pub
   ```
3. Add the public key under `personal-memory -> Settings -> Deploy Keys` with **Write Access enabled**.
4. Either let DreamWiki auto-bootstrap an empty `/srv/memory-hub/repo` on first startup, or clone your existing `personal-memory` repo into `/srv/memory-hub/repo` before starting (auto-bootstrap automatically skips any non-empty directory).

### 2.2 Configure `.env` & Compose

Use `server/docker-compose.example.yaml` as your template (it builds from repository root `context: ..` with `dockerfile: server/Dockerfile`, or pulls `ghcr.io/iskeke/dreamwiki:latest`) and copy `server/.env.example` to `.env`:

```bash
cp server/.env.example /srv/memory-hub/.env
chmod 600 /srv/memory-hub/.env
```

Key `.env` knobs:

```env
# Display / Localization / Git metadata
UI_LOCALE=en                          # en | zh-CN
MEMORY_OWNER_NAME=user
MEMORY_REPO_WEB_URL=https://git.example.com/youruser/personal-memory
GIT_USER_NAME=Memory Hub
GIT_USER_EMAIL=memory-hub@example.local
GIT_REMOTE_URL=ssh://git@git.example.com:2222/youruser/personal-memory.git

# Optional Bearer Token Authentication
# Leave EMPTY for zero-friction private LAN / Tailscale access.
# Set a strong random token before exposing behind a shared or public reverse proxy.
MEMORY_API_TOKEN=

# Safe Empty-Repo Auto-Bootstrap (strictly skips non-empty repos)
DREAMWIKI_AUTO_BOOTSTRAP=true

# Embedding Engine (Single-Container Default vs. Cross-Machine Failover)
# Default: leave EMBED_ENDPOINTS empty for local CPU fastembed (~220 MB in /data/models).
# Cross-machine failover: EMBED_ENDPOINTS=http://<WIN_LAN_OR_TAILSCALE_IP>:8790/v1,http://qwen3-embed-nas:8790/v1
EMBED_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
EMBED_ENDPOINTS=
EMBED_CONNECT_TIMEOUT_MS=300
EMBED_COOLDOWN_S=30
HF_ENDPOINT=https://huggingface.co

# Dream Worker & L2.5 Session Digester (OpenAI-compatible endpoint)
DREAM_ENABLED=true
DREAM_API_BASE=https://api.deepseek.com/v1
DREAM_MODEL=deepseek-flash
DREAM_API_KEY=<YOUR_API_KEY>
DIGEST_ENABLED=true
```

Build or pull from the repository root:

```bash
docker compose -f server/docker-compose.example.yaml up -d --build
```

---

## 3. Reverse Proxy & Security Boundary

**Never expose DreamWiki to the public internet with `MEMORY_API_TOKEN` empty.**

1. **Private LAN / Tailscale Zero-Friction Mode (Recommended for homelabs)**:
   - Bind exclusively to private LAN / Tailnet interfaces (or restrict your internal reverse proxy to RFC1918 / Tailnet subnets) and keep `MEMORY_API_TOKEN=` empty.
2. **Shared Network / Public Reverse Proxy Mode**:
   - Set a strong random `MEMORY_API_TOKEN` in `.env` and pass `--token` to `install.sh` / `-Token` to `install.ps1`.
   - All write routes, `/recall`, `/l0-index`, `/cards`, `/graph`, `/dream/*`, `/quarantine/*`, `/audit/*`, and `/mcp` enforce constant-time Bearer token verification, while read-only `GET /health`, `GET /`, and whitelisted `GET /client/*` scripts remain accessible for onboarding and probes.

Additional built-in defenses:
- **Nginx Reverse Proxy Settings**: Enable `proxy_buffering off;` and `proxy_read_timeout 300s;` for Streamable HTTP `/mcp` and `/dream/trigger`.
- **SSRF Protection on `/connectors/clip`**: Strictly permits `http`/`https`, validates resolved IPs on every redirect hop, and caps fetched payloads at 2 MB.
- **Raw Archive Privacy (`ARCHIVE_RAW_TO_GIT`)**: Set `ARCHIVE_RAW_TO_GIT=false` to keep raw turns local-only under `/data/inbox/archive/`.

---

## 4. Optional Topology Extensions (`profiles` & Cross-Machine GPU Failover)

The **exact same** DreamWiki container image scales from single-container `fastembed` to dual-compute `Qwen3-Embedding-0.6B-Q8_0` without rebuilding:

1. **Same-Host CPU Sidecar (`--profile qwen3-cpu`)**:
   Place `Qwen3-Embedding-0.6B-Q8_0.gguf` into your `/models` volume and start the sibling service:
   ```bash
   docker compose --profile qwen3-cpu up -d
   ```
   Set `EMBED_ENDPOINTS=http://qwen3-embed-nas:8790/v1` and `EMBED_MODEL=Qwen3-Embedding-0.6B-Q8_0`.
2. **Cross-Machine Windows RTX GPU + NAS CPU Failover**:
   Install the zero-window Windows `llama-server` (`--embeddings --pooling last`) and verify vector parity (`cosine > 0.999`):
   ```powershell
   powershell -ExecutionPolicy Bypass -File client\embed-win\install_win_embed.ps1 -InstallDir D:\tools\qwen3-embed -StartNow
   python client\embed-win\verify_embed_parity.py --primary http://127.0.0.1:8790/v1 --fallback http://<NAS_LAN_IP>:8790/v1 --min-cosine 0.999
   ```
   Configure ordered failover in `.env`:
   ```env
   EMBED_MODEL=Qwen3-Embedding-0.6B-Q8_0
   EMBED_ENDPOINTS=http://<WIN_LAN_OR_TAILSCALE_IP>:8790/v1,http://qwen3-embed-nas:8790/v1
   EMBED_CONNECT_TIMEOUT_MS=300
   EMBED_COOLDOWN_S=30
   ```

---

## 5. Automated CI/CD & Clean-Room E2E Verification

- **Private Gitea NAS Auto-Deploy (`.gitea/workflows/deploy.yml` + `deploy/nas/deploy-nas.sh`)**:
  Runs full offline pytest on PRs and `main`, backs up `:latest` -> `:rollback`, swaps only `memory-hub` with `--no-deps --force-recreate` (never disturbing `qwen3-embed-nas` or `.env`), auto-rolls back if `/health` fails within 30s, and syncs NAS `mem_hook.py` when mounted writable.
- **Public GitHub Actions (`.github/workflows/ci-release.yml`)**:
  Runs full pytest, executes a physically isolated two-container Clean-Room L2a E2E (`tmpfs` blank brain + clean client container, guaranteed `down -v` teardown), and publishes multi-arch `ghcr.io/iskeke/dreamwiki` images on `v*` tags.
- **Run Clean-Room E2E Locally**:
  ```bash
  # Zero-cost full onboarding + hooks + 12 MCP tools + Quarantine + Pi extension load
  bash tests/e2e/run_cleanroom_e2e.sh --mode l2a

  # Optional live two-turn Pi Agents verification (temporary test API key, zero OAuth)
  E2E_LLM_API_KEY="sk-..." E2E_LLM_MODEL="gpt-4o-mini" bash tests/e2e/run_cleanroom_e2e.sh --mode l2b
  ```

---

## 6. Optional Decoupled Clean-Room Deep Dream Surgeon Container

The main server remains a lightweight single container with zero extra agent CLIs. To run periodic global deduplication and contradiction resolution independently (built on demand, excluded from routine server CI):

```bash
docker build -f surgeon/Dockerfile -t dreamwiki-surgeon:latest .
```

See `surgeon/docker-compose.surgeon.example.yaml` for standalone named-volume auth (`surgeon_auth`) and scheduled runs.
