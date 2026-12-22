# 07 · Dual-Channel CI/CD, Turnkey GHCR Releases & Clean-Room E2E

DreamWiki ships a **zero-pollution release and onboarding verification pipeline** built around three invariants:

1. **One Generic Image, Zero Topology Hardcoding**: `server/Dockerfile` builds from the repository root context and bundles runtime server modules, `static/` Constellation UI, whitelisted client adapters (`client/`), and `wiki-template/`. The exact same image serves a 30-second single-container `fastembed` quickstart, a same-host `--profile qwen3-cpu` sidecar, or a cross-machine Windows RTX GPU -> NAS CPU failover deployment configured purely via `.env` and Compose.
2. **Physically Isolated Clean-Room Verification Before Publishing**: Every packaging/client change and every release tag is verified inside an ephemeral two-container sandbox (`tmpfs` blank brain + blank non-root client container on a private bridge network) that tears down unconditionally via `trap EXIT` `docker compose down -v`. Production memory data and host credentials are never mounted.
3. **Atomic Self-Hosted Rollout with Automatic Rollback**: Self-hosted NAS/VPS deployments back up `:latest` to `:rollback`, swap only `memory-hub` with `--no-deps --force-recreate` (never disturbing sibling embedding containers or `.env`), and automatically restore `:rollback` if `/health` fails.

---

## 1. End-to-End Release & Verification Topology

```mermaid
flowchart LR
    subgraph SRC["Single Code Source"]
        REPO["DreamWiki Repo<br/>server/ · client/ · wiki-template/ · tests/e2e/"]
    end

    subgraph GH["Public GitHub Actions (.github/workflows/ci-release.yml)"]
        GH_TEST["unit-test<br/>Python 3.12 · bash -n · 91 offline pytest"]
        GH_L2A["cleanroom-e2e-l2a<br/>Isolated 2-container onboarding gate"]
        GH_PUB["publish-ghcr (on v* tags)<br/>Buildx linux/amd64 + linux/arm64"]
        GH_L2B["cleanroom-e2e-l2b (manual)<br/>Live Pi Agents with temp API key"]
    end

    subgraph SELF["Self-Hosted Gitea Actions (Optional Private Homelab)"]
        GT_TEST["test (glibc python:3.12-slim)<br/>bash -n · 91 offline pytest"]
        GT_DEP["deploy-nas (on main)<br/>:rollback -> build -> --no-deps -> /health"]
    end

    subgraph E2E["Ephemeral Clean-Room Sandbox (tests/e2e/)"]
        HUB_E2E["e2e-memory-hub<br/>Candidate image + tmpfs /data/{repo,index,inbox}"]
        CLI_E2E["e2e-client (non-root blank HOME)<br/>Python 3 + curl + Pi CLI + L2a/L2b scripts"]
    end

    subgraph OUT["Delivery Targets"]
        GHCR["ghcr.io/iskeke/dreamwiki<br/>:X.Y.Z · :X.Y · :latest"]
        PROD["Self-Hosted NAS / VPS<br/>Existing /data volumes + .env untouched"]
    end

    REPO -->|"PR / Push / Tag v*"| GH_TEST
    GH_TEST --> GH_L2A
    GH_L2A -->|"Spins up isolated e2e-net"| HUB_E2E
    CLI_E2E <-->|"Zero-clone install + hooks + 12 MCP + Pi ext"| HUB_E2E
    GH_L2A -->|"Tag v* green"| GH_PUB --> GHCR
    GH_L2B -. "workflow_dispatch" .-> HUB_E2E

    REPO -->|"Private PR / main merge"| GT_TEST --> GT_DEP --> PROD
```

---

## 2. Turnkey Packaging & Safe Empty-Repo Bootstrap

### Root Build Context & `.dockerignore`
- `server/Dockerfile` builds from repository root (`docker build -f server/Dockerfile .`), keeping `COPY server/requirements.txt` in an independent cached layer so code-only changes rebuild in ~3–5 seconds.
- Optional build arguments `PIP_INDEX_URL` and `APT_MIRROR` keep default builds upstream-clean on GitHub Actions while accelerating regional self-hosted builds.
- Root `.dockerignore` strips `.git/`, tests, docs, eval data, local `.env*`, and caches—shrinking the build context to ~650 KB.

### Triple-Guarded Empty-Repo Bootstrap (`server/server.py`)
When `DREAMWIKI_AUTO_BOOTSTRAP=true` (default), `ensure_bootstrap_repo()` runs before `MemoryIndex` initializes:

1. **Switch guard**: Immediately skips when `DREAMWIKI_AUTO_BOOTSTRAP` is false (`0`/`false`/`no`/`off`).
2. **Repository marker guard**: Immediately skips if `.git`, `index.md`, or `wiki/` already exists.
3. **Non-empty directory guard**: Immediately skips if any non-system file or directory exists (ignoring only `lost+found` and `.DS_Store`).

Only when `/data/repo` is genuinely empty does DreamWiki copy the bundled `/app/wiki-template/`, create the canonical subdirectories, and initialize a local Git repository on `main` (`bootstrapped: true` in `GET /health`). Existing production `personal-memory` repositories report `bootstrapped: false` and are never modified.

### Server-Hosted `/client/*`, External User CD & Zero-Extra-RTT Drift Guard
- `GET /client/{asset:path}` exposes strictly five read-only whitelisted files (`mem_hook.py`, `setup.py`, `install.sh`, `install.ps1`, `pi/memory-hub.ts`) with `X-DreamWiki-Client-Version` and strict path-traversal rejection (`404` on any non-whitelisted path or `..`).
- `GET /health` and `GET /l0-index` both return `client_version`.
- Both `client/mem_hook.py` (Claude Code / Codex / AGY) and `client/pi/memory-hub.ts` (Pi Agents) compare `client_version` from the normal first-turn `GET /l0-index` response against local `CLIENT_VERSION` (**zero extra HTTP requests**). When the local adapter lags behind the server, it appends a 1-line `[DreamWiki Client Update]` upgrade hint, throttled to once per 24 hours.
- Constellation UI provides a **⌘ Connect** modal (`#connectModal`) with auto-populated host commands for macOS/Linux/WSL, Windows PowerShell (`irm | iex`), and Docker Compose upgrades.
- Root `docker-compose.yml` includes an opt-in `profiles: ["auto-update"]` Watchtower sidecar locked to `--label-enable --cleanup` so it updates **only** containers carrying `com.centurylinklabs.watchtower.enable=true` (`memory-hub`).

---

## 3. Physically Isolated Clean-Room E2E (`tests/e2e/`)

Traditional unit tests verify internal functions, but cannot catch broken `Dockerfile` copies, CRLF shell scripts, missing `install.sh` flags, or TypeScript extension import breaks in a clean user environment. The Clean-Room E2E harness solves this without touching any host files.

### Isolation Invariants (Enforced by `server/tests/test_ci_contracts.py`)
- **Zero host personal mounts**: `tests/e2e/docker-compose.e2e.yml` mounts `/data/repo`, `/data/index`, and `/data/inbox` as RAM-backed `tmpfs` and stores the downloaded embedding model in an ephemeral compose-scoped volume (`e2e_models`).
- **Private bridge network**: Both containers communicate exclusively over a per-run bridge network (`e2e-net`) isolated from any production network.
- **Blank non-root client**: `tests/e2e/Dockerfile.client` installs Python 3, `curl`, `git`, `bash`, and `@earendil-works/pi-coding-agent` (`pi` CLI), then switches to a clean non-root user (`HOME=/home/e2euser`) with zero mounted credentials.
- **Guaranteed teardown**: `tests/e2e/run_cleanroom_e2e.sh` allocates a unique compose project ID (`dreamwiki-e2e-<timestamp>-<pid>`) and binds `trap cleanup EXIT INT TERM` to run `docker compose down -v --remove-orphans`, guaranteeing zero residual containers, networks, or volumes even on failure.

### Two Verification Tiers: L2a (Automated, \$0) vs. L2b (Manual Live Pi)

| Tier | Script | Cost & Trigger | What It Verifies |
| :--- | :--- | :--- | :--- |
| **L2a** | `tests/e2e/run_e2e_l2a.sh` | **\$0** · Automatic on PRs touching packaging/client/e2e & on every `v*` tag | Blank brain `bootstrapped=True` + `embed_status=ready`; `/client/*` 200 whitelist & 404 traversal block; zero-clone `curl /client/install.sh \| bash` (`min_score=0.62`, AGY/Pi/Codex config generation); AGY `SessionStart` (`{}`), `PreInvocation` (L0 injection), `Stop` (`/ingest`); Codex `SessionStart`; `/mcp` `initialize` + all 12 tools + `memory_write` -> cross-session `/recall` -> `memory_read`; Quarantine clip routing; live `pi --version` + loading & invoking `~/.pi/agent/extensions/memory-hub.ts` via `jiti`; Constellation UI HTML |
| **L2b** | `tests/e2e/run_e2e_l2b_pi.sh` | Low-cost temp API key · Manual `workflow_dispatch` only (zero OAuth) | Installs Pi extension & MCP into blank `$HOME`, runs Turn 1 `pi -p --no-session` to store a random canary project constraint, then runs Turn 2 in a brand-new blank session and asserts the model recalls both canary values across sessions |

### Running Clean-Room E2E Locally

```bash
# L2a: Zero-cost full onboarding & closed-loop E2E (builds candidate image from current checkout)
bash tests/e2e/run_cleanroom_e2e.sh --mode l2a

# L2a against a published GHCR image (skipping local server build)
bash tests/e2e/run_cleanroom_e2e.sh --mode l2a --image ghcr.io/iskeke/dreamwiki:latest --no-build

# Optional regional mirrors for faster local Docker builds & fastembed download
bash tests/e2e/run_cleanroom_e2e.sh --mode l2a \
  --pip-index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --npm-registry https://registry.npmmirror.com \
  --apt-mirror http://mirrors.tuna.tsinghua.edu.cn \
  --hf-endpoint https://hf-mirror.com

# L2b: Manual live two-turn Pi Agents verification (temporary test API key, zero OAuth)
E2E_LLM_API_KEY="sk-..." \
E2E_LLM_PROVIDER="openai" \
E2E_LLM_MODEL="gpt-4o-mini" \
bash tests/e2e/run_cleanroom_e2e.sh --mode l2b

# Multi-Harness DeepSeek Clean-Room Matrix (Claude Code + Codex CLI + Pi Agents)
# Spins up a disposable single-harness container per target, verifies selective install isolation,
# runs two-turn cross-session canary recall via DeepSeek, and prunes temporary containers/images on EXIT.
DEEPSEEK_API_KEY="sk-..." \
bash tests/e2e/run_harness_matrix.sh --harness all --prune-images
```

---

## 4. Public GitHub Actions & GHCR Release (`.github/workflows/ci-release.yml`)

- **`unit-test`**: Runs on every PR and push to `main` / `v*` tags — installs `server/requirements.txt` + `pytest`, checks `bash -n` on all Linux scripts, and runs the full offline regression & CI contract suite (`server/tests`, `client/tests`, `surgeon/tests`, `eval/tests`).
- **`cleanroom-e2e-l2a`**: Runs automatically when PRs/pushes modify `server/`, `client/`, `wiki-template/`, `tests/e2e/`, `docker-compose.yml`, or `.dockerignore`, and **unconditionally** on every `v*` tag.
- **`publish-ghcr`**: Runs only after both `unit-test` and `cleanroom-e2e-l2a` pass on `refs/tags/v*`. Uses QEMU + Docker Buildx to build and push multi-arch (`linux/amd64`, `linux/arm64`) images to `ghcr.io/iskeke/dreamwiki` tagged with exact semver (`X.Y.Z`), minor (`X.Y`), and `latest`.
- **`cleanroom-e2e-l2b`**: Manual `workflow_dispatch` (`e2e_mode=l2b`) reading `secrets.E2E_LLM_API_KEY` and `vars.E2E_LLM_MODEL` (never storing personal OAuth credentials).

---

## 5. Self-Hosted Atomic Deploy & Rollback (`deploy/nas/deploy-nas.sh`)

For homelab NAS / VPS deployments using self-hosted Gitea Actions (or local SSH automation):

1. **Keep production state outside Git**: Place a host-local Compose file (e.g., `/apps/dreamwiki/docker-compose.yaml`) and `chmod 600` `.env` pointing to your persistent `/data/{repo,index,inbox,models,ssh}` volumes.
2. **Atomic swap with automatic rollback**:
   - Tags the existing `:latest` image as `:rollback`.
   - Builds the candidate image from the repository root (`:<short-sha>` and `:latest`).
   - Runs `docker compose up -d --no-deps --force-recreate memory-hub` so sibling containers (`qwen3-embed-nas`, reverse proxies, Gitea) experience **zero** downtime.
   - Polls `/health` (falling back to `docker exec memory-hub curl -fsS http://127.0.0.1:8788/health` when run inside a runner container) up to `HEALTH_TIMEOUT` seconds (default `90s` to accommodate large SQLite L3 vector loads on NAS CPUs).
   - If `/health` fails, prints container tail logs, restores `:rollback` -> `:latest`, restarts `memory-hub` with `--no-deps`, and exits non-zero.
   - Optionally syncs `client/mem_hook.py` when the host hook directory is mounted writable; otherwise prints the exact 1-line `curl .../client/mem_hook.py` sync command without failing the deploy.
3. **Why `dreamwiki-surgeon` stays out of routine CI**: The decoupled Deep Dream surgeon image (`surgeon/Dockerfile`) bundles heavy Node/CLI tooling and is built on demand so routine `memory-hub` deployments stay fast (3–5s cached rebuilds).
