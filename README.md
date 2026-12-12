<div align="center">

# DreamWiki

**A local-first, cross-harness personal memory server (Personal Memory Hub) that gives every AI coding agent a persistent, user-owned brain.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](server/Dockerfile)
[![MCP: Streamable HTTP](https://img.shields.io/badge/MCP-Streamable%20HTTP-059669.svg)](#mcp-tools)
[![Recall: ~10ms CPU](https://img.shields.io/badge/Recall-~10ms%20CPU--Only-6366F1.svg)](#architecture)
[![Storage: Git + Markdown](https://img.shields.io/badge/Source%20of%20Truth-Git%20%2B%20Markdown-111827.svg)](#architecture)
[![Ko-fi: Fuel the Eval Harness](https://img.shields.io/badge/Ko--fi-Fuel%20the%20Eval%20Harness-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/keke9527)

**English** · [简体中文](README.zh-CN.md)

[Why It Exists](#why-personal-memory-hub) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Supported Harnesses](#supported-harnesses) · [MCP Tools](#mcp-tools) · [Documentation](#documentation)

</div>

---

## Why Personal Memory Hub?

Modern AI coding agents excel at reasoning and tool execution, yet long-term collaboration still breaks down in two ways:

1. **Repo docs are not personal memory.** `AGENTS.md`, `CLAUDE.md`, and `.learnings/` encode project conventions and error avoidance. They do not capture your evolving ideas, cross-project mental models, or personal taste. Without implicit recall, asking a fresh session *"Explain always-on agents"* yields a generic textbook answer instead of anchoring the concept to your own ongoing prototypes.
2. **Cloud memory creates vendor lock-in.** Accumulating months of brainstorming inside a proprietary chat history ties your personal context to one vendor. Switching harnesses or models resets the relationship to zero.

**Personal Memory Hub** decouples long-term memory from every agent harness. Your knowledge lives in a **private Git repository of plain Markdown files**, indexed by a **lightweight self-hosted server**, consolidated asynchronously by a **sleep-time Dream Worker**, and injected seamlessly into **Antigravity (AGY), Pi Agents, and Codex CLI**.

| Capability | Static Repo Docs (`AGENTS.md`) | Proprietary Cloud Memory | **Personal Memory Hub** |
| :--- | :---: | :---: | :---: |
| Human-readable & Git-versioned | Yes | No | **Yes (Markdown Wiki)** |
| Implicit pre-prompt associative recall | No | Yes | **Yes (~6–15 ms CPU)** |
| Works across multiple harnesses & models | Partial | No (Vendor-locked) | **Yes (AGY / Pi / Codex / MCP)** |
| Automated sleep-time consolidation | No | Opaque | **Yes (Auditable `git diff`)** |
| Zero-dependency workstation onboarding | N/A | Login only | **Yes (One-command script)** |

> **Design Principle**: Plain-text Markdown in Git is the sole Source of Truth. Search indexes are disposable caches. Agent harnesses are interchangeable execution shells.

---

## Key Features

- **Local-First & Portable Micro-Ontology**: Every memory card is Obsidian-compatible Markdown with safe YAML frontmatter (`yaml.safe_dump`), bi-temporal timestamps (`valid_from`, `updated`, `superseded_by`), **Trust × Volatility epistemic metadata** (`trust`, `volatility`, `verified_at`), `[[wikilinks]]`, and **7 action-oriented typed predicate edges** (`depends_on`, `implements`, `governs`, `evolves_from`, `supersedes`, `inspires`, `relates_to`).
- **Dual-Tier Sovereign Memory & Zero-Amnesia L3 Cold-Tier (v4.0)**:
  - **Matched `## Section` Recall**: Returns the exact highest-matching Markdown section (`matched_section` + heading) instead of truncating cards to the first 340 header chars.
  - **Real-Time L3 Cold-Tier + Sovereign Precedence**: Immediately indexes `/ingest` turns into `raw_pending` (eliminating the ~18h daytime amnesia window before nightly Dream) and incrementally indexes archived `raw/YYYY-MM/*.jsonl` + `inbox/archive/` using Turn-Pair contextual-envelope sliding windows (never chopping long Assistant replies). Default implicit recall (`include_raw="auto"`) keeps L1 governed cards strictly authoritative—suppressing historical raw logs when an authoritative L1 card matches, appending at most 1–2 explicitly disclaimed L3 fallback items only when L1 lacks strong hits, and exposing full-power filtered cold-tier drill-down via `POST /raw/search` and the 11th MCP tool `memory_search_raw`.
  - **Unified Single-Space Dual-Compute Embedding & Persistent SQLite Store**: Adds pluggable `EmbeddingProvider` (`server/embeddings.py`) supporting ordered `EMBED_ENDPOINTS` failover (e.g., Windows RTX 4060Ti primary with 300ms fast-fail & 30s cooldown -> 24/7 NAS CPU `qwen3-embed-nas` running the identical `Qwen3-Embedding-0.6B-Q8_0.gguf` & `--pooling last`), `float16` SQLite `chunk_embeddings` persistence (zero recomputation on restart), asymmetric `embed_query`/`embed_documents` instruction prefixes, model-profiled anti-drift cosine calibration + RRF fusion, and `fastembed` zero-config single-container fallback. Ships zero-window Windows auto-start scripts and Win/NAS cosine parity verifier under `client/embed-win/`.
- **Zero-Burden Self-Healing Epistemic Governance (v3.0 → v4.0)**:
  - **Smooth Time-Decay & JIT Verification (No Manual Chore)**: Classifies cards by trust (`user_verified` T3 / `self_conversation` T2 / `external_untrusted` T1) and volatility (`timeless` V0 / `evolving` V1 / `volatile` V2). `timeless` and `evolving` cards stay at `1.0x` permanently (zero vacation amnesia); only `volatile` external observations smoothly decay (`VOLATILE_HALF_LIFE_DAYS=90`, floored at `VOLATILE_DECAY_FLOOR=0.75`) and emit **Just-In-Time (JIT) verification hints** in `/recall` so the active coding agent verifies docs or treats old empirical notes as prior checklists on demand.
  - **Automatic Dream Metabolism & Write-Time Wikilink Guard**: During consolidation, Dream retrieves high-similarity conflict candidates to emit `supersedes` links automatically, auto-refreshes `verified_at` on substantive first-party updates, and deterministically validates/prunes dangling `[[wikilink]]` and `relations` targets in Stage 4 (preserving inline/fenced code examples).
  - **Tiered Quarantine Isolation**: External clips (`/connectors/clip` & `memory_clip`) and `wiki/profile/*` always stage into `/data/index/quarantine/` with heuristic prompt-injection checks; `index.md` uses a 4-gate tiered guardrail—purely additive safe updates (`<= INDEX_AUTO_PASS_MAX_CHANGE_RATIO`, no removed `[[slug]]`, zero injection flags) auto-pass so L0 never freezes when you rarely open the web UI, while deletions or large/risky diffs still quarantine.
  - **Optional Quick Verify & Stale Audit**: `POST /cards/{slug}/verify` remains available as a 1-click optional shortcut; `GET /audit/stale` inspects aged `volatile` cards with live `freshness_factor`.
- **Sub-20 ms Bilingual Hybrid + `numpy` PPR Multi-Hop Recall (CPU-Only)**: Fuses ASCII + CJK n-gram SQLite FTS5 (with signed-BM25 normalization preventing small-corpus negative-IDF inversion, pre-filter `eligible_slugs` scoping, and strict project-scoped `episodes/` isolation across FTS5 & PPR), incremental `sha256`-cached section-chunked ONNX embeddings (`paraphrase-multilingual-MiniLM-L12-v2`, single-card updates recompute only changed cards; `POST /reindex?full=true` forces full rebuild), smooth `volatile` freshness weighting, and weighted directed **Personalized PageRank (PPR)** multi-hop diffusion (~0.5 ms in pure `numpy`)—no graph database or GPU required.
- **Causal Capability Regression & 4-Layer Reverse-Audit Harness (v3.1+)**: Ships a standalone, zero-new-dependency verification wind tunnel under [`eval/`](eval/) (`python -m eval.cli run | replay | diff | audit | longmemeval | matrix`) featuring physically isolated empty-brain sandboxes (zero Git remotes, zero host config/personal repo access), deterministic virtual clock (`as_of_date`) time compression, 7 open fictional-persona L2 positive/guardrail scenarios, a curated 30-question LongMemEval-S stratified slice adapter, real-time USD budget circuit-breaking (`--max-budget-usd`, thinking-token aware), 5-family live model matrix orchestration with zero-Dream `Frozen Brain Replay`, an ephemeral read-only Docker `agy -p` consumer probe, content-addressed redacted causal evidence packs (`E1`–`E6`), a stateless 4-layer reverse auditor (`VERIFIED` / `CONTESTED` / `INVALID`), and sanitized `VERIFIED`-only baseline summaries under `eval/baselines/`.
- **Interactive Dark Optical-Glass Constellation UI (v4.0)**: Built-in zero-CDN 60fps Canvas knowledge constellation at `/` (`UI_LOCALE=en|zh-CN`) with live PPR multi-hop photon-pulse visualization, active embedding endpoint & L3 chunk HUD telemetry, objective observation-age rings & decay gauges (`freshness_factor`) for aged `V2` nodes, hollow subtle glow rings for `T1` external nodes, conditional top-bar `⚠ Review N` pill + Quarantine diff/risk review modal (auto-hidden when 0), and slide-over Markdown/2-hop inspector.
- **Hardened Single-Container Security**: Global Git `RLock` preventing concurrent `.git/index.lock` races, optional `MEMORY_API_TOKEN` Bearer auth middleware (open when empty for private LAN/Tailnet; enforced on write/admin/MCP routes while keeping `GET /health` open), SSRF protection on `/connectors/clip` (http/https only, blocks loopback/private/link-local/CGNAT IPs across redirects, 2 MB body hard cap), cross-category slug collision guard (`409 Conflict`), and `ARCHIVE_RAW_TO_GIT=true|false` privacy toggle.
- **Dual-Channel Harness Integration**:
  - **Push (Implicit Hooks)**: Injects a compact L0 worldview index at session start, surfaces top-K soft hints before prompts (guarded by a Quiet Gate and score threshold), and captures turns asynchronously on stop.
  - **Pull (Streamable HTTP MCP)**: Native `/mcp` endpoint (11 tools, including `memory_search_raw` for L3 cold-tier drill-down) for deep card reads, raw transcript search, graph traversal, explicit writes, Quarantine review, stale auditing, card re-verification, and on-demand consolidation.
- **4-Stage Sleep-Time Consolidation ("Dream Worker")**: Runs on a cost-aware off-peak/weekend schedule or manual trigger using any OpenAI-compatible LLM (supports tiered `DREAM_TRIAGE_MODEL` / `DREAM_CONSOLIDATE_MODEL`, `DREAM_REASONING_EFFORT`, and `DREAM_API_PROXY`). Enforces anti-echo-chamber & anti-injection guardrails, merges existing cards without losing history, commits to Git, and refreshes embeddings incrementally.
- **Multi-Machine Ready**: Deploy one lightweight Docker container on a home server, NAS, or VPS; attach any desktop, laptop, or WSL environment in minutes with zero local model downloads.

---

## Architecture

```mermaid
flowchart LR
    subgraph CLIENT["Any Workstation (Windows / macOS / Linux / WSL)"]
        H["Harnesses<br/>Antigravity · Pi Agents · Codex CLI"]
        A["Thin Adapters (Zero Heavy Deps)<br/>mem_hook.py · memory-hub.ts"]
        H <--> A
    end

    subgraph HUB["Self-Hosted Memory Hub (Single Docker Container · :8788)"]
        API["FastAPI Server + Native MCP (/mcp)<br/>REST Recall/Ingest + Constellation UI + Connectors"]
        IDX["Derived Hybrid Index (~10-20ms)<br/>Bilingual FTS5 · Section ONNX · Typed numpy PPR"]
        WIKI["Canonical Markdown Wiki (Git)<br/>L0 index.md · L1 wiki/ · L2 episodes/ · raw/"]
        DREAM["Dream Worker (4-Stage Auto-Dream)<br/>Triage · Merge · Guardrails · Git Push"]
        GIT["Private Git Server<br/>(Gitea / GitHub / GitLab)"]

        API <--> IDX
        API <--> WIKI
        DREAM --> WIKI
        DREAM --> IDX
        WIKI <--> GIT
    end

    A -- "SessionStart: GET /l0-index<br/>Before Prompt: POST /recall<br/>Turn End: async POST /ingest" --> API
    H <-- "On-Demand Tools (Streamable HTTP MCP)" --> API
```

### The Four Building Blocks

| Component | Role | Implementation |
| :--- | :--- | :--- |
| **1. Canonical Wiki** | Durable, human-editable Source of Truth | Private Git repo (`index.md`, `wiki/`, `episodes/`, `raw/`, `SCHEMA.md`) |
| **2. Hybrid + PPR Index** | Disposable sub-20 ms multi-hop search cache | SQLite FTS5 + `fastembed` ONNX (`multilingual-MiniLM-L12-v2`) + 7-predicate `numpy` PPR graph |
| **3. Dream Worker** | Zero-friction offline memory synthesis | 4-stage pipeline with path/length/redaction guards & automated Git commits |
| **4. Thin Adapters** | Cross-harness Push + Pull bridge | Stdlib-only Python hook (`mem_hook.py`) + Pi TypeScript extension + `/mcp` |

---

## Quickstart

Setting up Personal Memory Hub takes two steps: **deploy the server once**, then **attach as many workstations as you like**.

### Step 1 · Deploy the Server (Home Server / NAS / VPS)

1. Create a **private** Git repository (e.g., `personal-memory`) and seed it from [`wiki-template/`](wiki-template/).
2. Generate a repository-scoped writable SSH Deploy Key for the container.
3. Copy [`server/`](server/) to your server, configure `.env` from [`server/.env.example`](server/.env.example), and start the container:

```bash
cp server/.env.example .env
chmod 600 .env
# Edit .env: set GIT_REMOTE_URL, DREAM_API_BASE, DREAM_MODEL, and DREAM_API_KEY
docker compose -f server/docker-compose.example.yaml up -d --build
```

Verify the server is healthy (`embed_status: "ready"`):

```bash
curl -s http://<SERVER_IP>:8788/health
```

> Full step-by-step instructions (including SSH Deploy Key setup, reverse proxy, and Tailscale configuration) are in [docs/03-server-deployment.md](docs/03-server-deployment.md).

### Step 2 · Attach Any Workstation

Clone this repository on any Windows, macOS, Linux, or WSL machine and run the installer. It safely merges global configs (never clobbering existing MCP servers or hooks) and verifies live connectivity.

**Windows (PowerShell):**
```powershell
git clone https://github.com/isKEKE/DreamWiki.git
cd DreamWiki
.\client\install.ps1 -HubUrl "https://memory.example.com" -FallbackUrl "http://192.168.1.100:8788"
```

**Linux / macOS / WSL:**
```bash
git clone https://github.com/isKEKE/DreamWiki.git
cd DreamWiki
bash ./client/install.sh --hub-url "https://memory.example.com" --fallback-url "http://192.168.1.100:8788"
```

> Client scripts read `~/.memory-hub.json` and enforce short timeouts (500–800 ms) with silent fallback—if the server is ever unreachable, your coding sessions remain unaffected. See [docs/04-new-machine-quickstart.md](docs/04-new-machine-quickstart.md).

---

## Supported Harnesses

| Harness | Implicit L0 Injection | Pre-Prompt Soft Recall | Async Turn Capture | Active MCP Tools |
| :--- | :--- | :--- | :--- | :--- |
| **Antigravity (AGY)** | `SessionStart` (`hooks.json`) | `PreInvocation` (per-turn dedup) | `Stop` (`hooks.json`) | `mcp_config.json` (`/mcp`) |
| **Pi Agents** | `session_start` + `before_agent_start` | `before_agent_start` (`systemPrompt`) | `agent_end` + `agent_settled` | `mcp.json` (`/mcp`) |
| **Codex CLI** | `SessionStart` (`hooks.json`) | `UserPromptSubmit` (`hooks.json`) | `Stop` (`hooks.json`) | `config.toml` (`/mcp`) |
| **Any MCP Client** | Via `memory_index` tool | Via `memory_search` tool | Via `memory_write` tool | Streamable HTTP `/mcp` |

---

## MCP Tools

The server implements the MCP Streamable HTTP (`2025-03-26`) protocol natively at `POST /mcp`:

| Tool | Description |
| :--- | :--- |
| `memory_index` | Read the compact L0 worldview index (`index.md`). |
| `memory_search` | Run hybrid semantic + keyword + weighted directed `numpy` PPR multi-hop search. |
| `memory_read` | Read the full Markdown content, typed outbound/inbound relations, and backlinks of a card. |
| `memory_graph` | Inspect a card's typed relations & 2-hop PPR neighborhood, or fetch full graph stats. |
| `memory_write` | Create/update a card (with safe YAML, optional typed `relations`, and `trust`/`volatility`/`verified_at`), append `log.md`, incrementally refresh embeddings, and push to Git. |
| `memory_dream` | Inspect Dream Worker status, test LLM connectivity, preview (`dry_run`), trigger consolidation, or sync Gitea (`gitea_sync`). |
| `memory_clip` | Quickly clip an SSRF-guarded URL, excerpt, or fleeting note into the Quarantine review queue (never auto-merged into `wiki/`). |
| `memory_quarantine` | List, approve, or discard pending Quarantine items (external clips and high-blast-radius `index.md` / `wiki/profile/*` diff proposals). |
| `memory_verify_card` | Re-verify a card (`verified_at` -> today, `trust` -> `user_verified`) while preserving Markdown body and `relations:` verbatim. |
| `memory_audit_stale` | List stale `volatile` cards exceeding `VOLATILE_STALE_DAYS` (default 60 days) that should be re-verified. |

---

## Repository Layout

```text
DreamWiki/
├── README.md                           # English documentation (this file)
├── README.zh-CN.md                     # Simplified Chinese documentation
├── LICENSE                             # MIT License
├── docs/
│   ├── 01-design-philosophy.md         # Motivation, 4 memory types & design principles
│   ├── 02-architecture.md              # System diagrams, recall math & 4-stage Dream pipeline
│   ├── 03-server-deployment.md         # Self-hosted Docker, Deploy Key & reverse proxy guide
│   ├── 04-new-machine-quickstart.md    # Multi-machine onboarding & troubleshooting
│   ├── 05-operations-and-tuning.md     # Threshold calibration, production lessons & migration
│   └── 06-causal-eval-harness.md       # Causal capability regression harness & 4-layer reverse audit
├── eval/
│   ├── scenarios/                      # 7 open, zero-privacy L2 timeline scenarios (positive + guardrail pairs)
│   ├── datasets/ & matrices/           # LongMemEval-S 30q stratified adapter & 5-family budget-capped matrix specs
│   ├── baselines/                      # Sanitized, VERIFIED-only aggregate milestone summaries (v3.1-wave2-summary.*)
│   ├── docker/ & docker_probe.py       # Ephemeral read-only Docker `agy -p` probe (zero host config mount)
│   ├── budget.py / matrix.py / ...     # Hard budget circuit-breaker, sandbox, virtual clock, Replay & CLI
│   ├── auditor.py                      # Independent 4-layer reverse auditor (L1-L4 -> VERIFIED / CONTESTED / INVALID)
│   └── tests/                          # Offline regression, budget-guard, container-isolation & tamper test suites
├── server/
│   ├── Dockerfile                      # Single Python 3.12 container image
│   ├── requirements.txt
│   ├── indexer.py                      # Safe YAML, bilingual FTS5, incremental sha256 ONNX, 7-predicate PPR, epistemic recall
│   ├── quarantine.py                   # Isolation queue, heuristic prompt-injection risk detector & unified diff generator
│   ├── connectors.py                   # Gitea incremental sync & SSRF-guarded Web/Text Quick-Clip (2MB cap -> Quarantine)
│   ├── dream_worker.py                 # 4-stage consolidator, tiered models, anti-echo-chamber & core-index Quarantine gate
│   ├── server.py                       # FastAPI REST API, optional Bearer auth, Git RLock, 10 MCP tools & Constellation UI
│   ├── static/index.html               # Zero-CDN 60fps dark optical-glass constellation UI (en/zh-CN, aging halos & review modal)
│   ├── tests/test_dreamwiki_v25.py     # Pytest regression suite for v2.5 hardening, SSRF, auth, Quarantine & MCP
│   ├── tests/test_dreamwiki_v30.py     # Pytest regression suite for v3.0 smooth decay, JIT recall, Dream metabolism & tiered index guard
│   ├── docker-compose.example.yaml     # Parameterized Compose template
│   └── .env.example                    # Parameterized environment template
├── wiki-template/                      # Starter template for a private personal-memory Git repo
└── client/
    ├── mem_hook.py                     # Unified zero-dep hook adapter (AGY & Codex)
    ├── pi/memory-hub.ts                # Global Pi Agents extension
    ├── configs/                        # Reference config snippets for all supported harnesses
    ├── install.ps1                     # One-command Windows workstation installer
    └── install.sh                      # One-command Linux / macOS / WSL workstation installer
```

> **Testing & Causal Capability Regression**: Alongside server unit tests (`server/tests/`), [`eval/`](eval/) provides an isolated, virtual-clock capability regression wind tunnel (`python -m eval.cli run | replay | diff | audit | longmemeval | matrix`) with 7 open L2 scenarios, a curated LongMemEval-S 30-question slice, `--max-budget-usd` real-time billing circuit-breakers, 5-family matrix + Docker `agy -p` probe support, Frozen Brain Replay, a 4-layer reverse auditor, and sanitized `VERIFIED`-only baseline outputs (`eval/baselines/v3.1-wave2-summary.md`). See [06 · Causal Capability Regression & Reverse-Audit Harness](docs/06-causal-eval-harness.md).

---

## Documentation

All in-depth engineering specifications and runbooks live in [`docs/`](docs/):

1. **[01 · Design Philosophy & First Principles](docs/01-design-philosophy.md)** — Why repo rules and vanilla RAG miss implicit personal memory, and how five memory paradigms collapse into four practical components.
2. **[02 · Technical Architecture & Diagrams](docs/02-architecture.md)** — Full topology, sequence diagrams, bilingual FTS5 + section-chunked embedding scoring, Quiet Gate rules, and Dream consolidation internals.
3. **[03 · Server Deployment Guide](docs/03-server-deployment.md)** — Deploying the container on a NAS/VPS, scoping Git Deploy Keys, configuring DeepSeek / OpenAI-compatible models, and private network exposure.
4. **[04 · Workstation Onboarding](docs/04-new-machine-quickstart.md)** — Attaching new Windows, Linux, macOS, or WSL machines in minutes, plus proxy and TLS troubleshooting.
5. **[05 · Operations, Tuning & Lessons Learned](docs/05-operations-and-tuning.md)** — Production calibration notes (section chunking, `0.52` recall threshold, reasoning-model token budgets), Git auditing, disaster recovery, and migrating legacy cloud chat exports.
6. **[06 · Causal Capability Regression & Reverse-Audit Harness](docs/06-causal-eval-harness.md)** — Isolated empty-brain wind tunnel, virtual clock (`as_of_date`), 7 open L2 scenarios, real-time budget circuit-breaker, curated LongMemEval-S slice, 5-family matrix & Docker `agy -p` probe, Frozen Brain Replay, 4-layer reverse audit, and `VERIFIED`-only `eval/baselines/` summaries.

---

## Security & Privacy

- **Private Network Boundary + Optional Bearer Auth**: Bind the hub to LAN / Tailscale / WireGuard interfaces for zero-friction private access (`MEMORY_API_TOKEN=` empty). For shared or reverse-proxied public deployments, set `MEMORY_API_TOKEN` to enforce constant-time `Authorization: Bearer <token>` on all write, `/dream/*`, `/connectors/*`, `/quarantine/*`, `/reindex`, and `/mcp` endpoints while keeping `GET /health` open for probes.
- **SSRF & Payload Hardening**: `/connectors/clip` allows only `http`/`https`, validates DNS resolution on every redirect hop to reject loopback, RFC1918 private, link-local (`169.254.0.0/16`), CGNAT (`100.64.0.0/10`), multicast, and reserved IPs, and caps fetched responses at 2 MB.
- **Tiered Quarantine & Prompt-Injection Defense**: External clips (`T1`), `wiki/profile/*` edits, and destructive/large/risky `index.md` diffs stage into Quarantine with heuristic injection detection rather than mutating canonical files silently, while purely additive safe `index.md` updates pass the 4-gate check automatically.
- **Raw Archive Privacy Trade-Off (`ARCHIVE_RAW_TO_GIT`)**: Defaults to `true` so redacted raw transcripts are versioned in `raw/YYYY-MM/` for full provenance. Set `ARCHIVE_RAW_TO_GIT=false` if you want only distilled wiki cards committed to Git (raw batches still archive locally under `/data/inbox/archive/`).
- **Least-Privilege Git Access & Redaction**: Use a repository-scoped SSH Deploy Key; `/ingest`, `/cards`, `/connectors/clip`, and the Dream Worker strip API keys, Bearer tokens, passwords, and private key blocks before writing to disk.

---

## ☕ Fuel the Eval Wind Tunnel (Sponsor)

DreamWiki runs locally for **$0/month** — no cloud lock-in, no SaaS tax, no subscription traps.

**The catch:** toy 100k-token chat benchmarks are way too polite. Real coding agents burn **millions to tens of millions of tokens** of messy diffs, stack traces, and half-baked ideas — and torture-testing a memory engine at that scale across frontier LLM families burns real API credits fast (even our smaller 30-question audited matrix cost `$6.0042`, and my wallet flinched).

If DreamWiki saved you time, sparked an idea, or you just want to watch frontier models sweat through harder, noisier benchmarks, consider tossing a few API tokens into the wind tunnel:

- **Current Community Goal ($50):** Unlock our next open benchmark — a **10M+ token high-noise coding-agent stress corpus + LongMemEval-M (~1.5M tok/case)** — to hunt down real consolidation drift and retrieval edge cases, with every 4-layer reverse-audited report published openly under [`eval/baselines/`](eval/baselines/).

👉 **[Sponsor API Tokens on Ko-fi](https://ko-fi.com/keke9527)** *(100% goes to API credits & caffeine; zero corporate overhead.)*

---

## License

Released under the [MIT License](LICENSE).
