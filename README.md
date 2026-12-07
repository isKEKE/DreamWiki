<div align="center">

# Personal Memory Hub

**A local-first, cross-harness memory server that gives every AI coding agent a persistent, user-owned brain.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](server/Dockerfile)
[![MCP: Streamable HTTP](https://img.shields.io/badge/MCP-Streamable%20HTTP-059669.svg)](#mcp-tools)
[![Recall: ~10ms CPU](https://img.shields.io/badge/Recall-~10ms%20CPU--Only-6366F1.svg)](#architecture)
[![Storage: Git + Markdown](https://img.shields.io/badge/Source%20of%20Truth-Git%20%2B%20Markdown-111827.svg)](#architecture)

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

- **Local-First & Portable Micro-Ontology**: Every memory card is Obsidian-compatible Markdown with bi-temporal YAML frontmatter (`valid_from`, `updated`, `superseded_by`), `[[wikilinks]]`, and **7 action-oriented typed predicate edges** (`depends_on`, `implements`, `governs`, `evolves_from`, `supersedes`, `inspires`, `relates_to`).
- **Sub-20 ms Bilingual Hybrid + `numpy` PPR Multi-Hop Recall (CPU-Only)**: Fuses ASCII + CJK n-gram SQLite FTS5, section-chunked multilingual ONNX embeddings (`paraphrase-multilingual-MiniLM-L12-v2`), and weighted directed **Personalized PageRank (PPR)** multi-hop diffusion (~0.5 ms in pure `numpy`) with explainable paths—no graph database or GPU required.
- **Interactive Dark Optical-Glass Constellation UI**: Built-in zero-CDN 60fps Canvas knowledge constellation at `/` with live PPR multi-hop photon-pulse visualization, clickable category/predicate filters, slide-over Markdown & 2-hop inspector, Quick-Clip modal, and Dream/Connector console.
- **Lightweight Built-In Connectors**: Incremental Gitea repository sync (`/connectors/gitea/sync`) and Web/Text Quick-Clip (`/connectors/clip` + `memory_clip` MCP tool) right inside the same container.
- **Dual-Channel Harness Integration**:
  - **Push (Implicit Hooks)**: Injects a compact L0 worldview index at session start, surfaces top-K soft hints before prompts (guarded by a Quiet Gate and score threshold), and captures turns asynchronously on stop.
  - **Pull (Streamable HTTP MCP)**: Native `/mcp` endpoint for deep card reads, graph traversal, explicit writes, and on-demand consolidation.
- **4-Stage Sleep-Time Consolidation ("Dream Worker")**: Runs on a daily schedule, queue threshold, or manual trigger using any OpenAI-compatible LLM (e.g., DeepSeek, OpenAI, Gemini, or local Ollama/llama.cpp). Filters noise, loads existing cards before merging, guards against corruption, commits to Git, and refreshes the index.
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
git clone https://github.com/<your-org>/personal-memory-hub.git
cd personal-memory-hub
.\client\install.ps1 -HubUrl "https://memory.example.com" -FallbackUrl "http://192.168.1.100:8788"
```

**Linux / macOS / WSL:**
```bash
git clone https://github.com/<your-org>/personal-memory-hub.git
cd personal-memory-hub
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
| `memory_write` | Create/update a card (with optional typed `relations`), append `log.md`, rebuild index, and push to Git. |
| `memory_dream` | Inspect Dream Worker status, test LLM connectivity, preview (`dry_run`), trigger consolidation, or sync Gitea (`gitea_sync`). |
| `memory_clip` | Quickly clip a URL (auto-fetched readable text), excerpt, or fleeting note straight into Inbox. |

---

## Repository Layout

```text
personal-memory-hub/
├── README.md                           # English documentation (this file)
├── README.zh-CN.md                     # Simplified Chinese documentation
├── LICENSE                             # MIT License
├── docs/
│   ├── 01-design-philosophy.md         # Motivation, 4 memory types & design principles
│   ├── 02-architecture.md              # System diagrams, recall math & 4-stage Dream pipeline
│   ├── 03-server-deployment.md         # Self-hosted Docker, Deploy Key & reverse proxy guide
│   ├── 04-new-machine-quickstart.md    # Multi-machine onboarding & troubleshooting
│   └── 05-operations-and-tuning.md     # Threshold calibration, production lessons & migration
├── server/
│   ├── Dockerfile                      # Single Python 3.12 container image
│   ├── requirements.txt
│   ├── indexer.py                      # Bilingual FTS5 + section ONNX + 7-predicate numpy PPR + Quiet Gate
│   ├── connectors.py                   # Lightweight Gitea incremental sync & Web/Text Quick-Clip connectors
│   ├── dream_worker.py                 # 4-stage sleep-time consolidator + typed relations + off-peak scheduler
│   ├── server.py                       # FastAPI REST API + Streamable HTTP MCP + Connectors + Constellation UI
│   ├── static/index.html               # Zero-CDN 60fps dark optical-glass interactive knowledge constellation UI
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

---

## Documentation

All in-depth engineering specifications and runbooks live in [`docs/`](docs/):

1. **[01 · Design Philosophy & First Principles](docs/01-design-philosophy.md)** — Why repo rules and vanilla RAG miss implicit personal memory, and how five memory paradigms collapse into four practical components.
2. **[02 · Technical Architecture & Diagrams](docs/02-architecture.md)** — Full topology, sequence diagrams, bilingual FTS5 + section-chunked embedding scoring, Quiet Gate rules, and Dream consolidation internals.
3. **[03 · Server Deployment Guide](docs/03-server-deployment.md)** — Deploying the container on a NAS/VPS, scoping Git Deploy Keys, configuring DeepSeek / OpenAI-compatible models, and private network exposure.
4. **[04 · Workstation Onboarding](docs/04-new-machine-quickstart.md)** — Attaching new Windows, Linux, macOS, or WSL machines in minutes, plus proxy and TLS troubleshooting.
5. **[05 · Operations, Tuning & Lessons Learned](docs/05-operations-and-tuning.md)** — Production calibration notes (section chunking, `0.52` recall threshold, reasoning-model token budgets), Git auditing, disaster recovery, and migrating legacy cloud chat exports.

---

## Security & Privacy

- **Private Network Boundary**: Bind the hub exclusively to LAN / Tailscale / WireGuard interfaces or place it behind a private reverse proxy. Do not expose port `8788` directly to the public internet without authentication.
- **Least-Privilege Git Access**: Use a dedicated SSH Deploy Key restricted solely to your private `personal-memory` repository rather than a global account token.
- **Automatic Credential Redaction**: Both `/ingest` and the Dream Worker strip common API keys, Bearer tokens, passwords, and private key blocks before writing to disk or committing to Git.
- **Hard Guardrails on AI Writes**: Dream consolidation cannot delete cards, cannot write outside whitelisted directories, and rejects malformed or shrunken `index.md` updates.

---

## License

Released under the [MIT License](LICENSE).
