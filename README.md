<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-light.svg" />
  <img alt="DreamWiki — Local-First Personal Memory Hub for AI Coding Agents" src="docs/assets/hero-dark.svg" width="100%" />
</picture>

<br />

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-0ea5e9?style=flat-square&labelColor=0f172a)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-38bdf8?style=flat-square&labelColor=0f172a)](server/Dockerfile)
[![GHCR: amd64 / arm64](https://img.shields.io/badge/GHCR-amd64%20%7C%20arm64-06b6d4?style=flat-square&labelColor=0f172a)](docker-compose.yml)
[![MCP: 12 Tools](https://img.shields.io/badge/MCP-Streamable%20HTTP%20(12%20Tools)-10b981?style=flat-square&labelColor=0f172a)](#supported-harnesses--mcp)
[![Recall: ~10ms CPU](https://img.shields.io/badge/Recall-~10ms%20CPU--Only-818cf8?style=flat-square&labelColor=0f172a)](#architecture)
[![Ko-fi: Fuel the Eval Wind Tunnel](https://img.shields.io/badge/Ko--fi-Fuel%20the%20Eval%20Wind%20Tunnel-f43f5e?style=flat-square&labelColor=0f172a&logo=ko-fi&logoColor=white)](https://ko-fi.com/keke9527)

<br />

**English** · [简体中文](README.zh-CN.md)

[Why DreamWiki](#why-dreamwiki) · [Capabilities](#core-capabilities) · [Architecture](#architecture) · [Benchmarks](#verified-benchmarks) · [Quickstart](#quickstart) · [Harnesses & MCP](#supported-harnesses--mcp) · [Docs](#documentation)

<br />

<img src="docs/assets/constellation-demo.gif" alt="DreamWiki v4.0 Live Multi-Hop PPR Knowledge Constellation UI (Synthetic Demo Data)" width="100%" />

<sub><em>Built-in 60fps dark optical-glass constellation UI (zero CDN) running on synthetic demo data: live 2-hop PPR photon pulses, L3 raw chunk counter, and V2 aging rings.</em></sub>

</div>

---

## Why DreamWiki?

AI coding agents are great at reasoning inside one session, yet long-term collaboration breaks down in two places:

- **Repo rules are not personal memory.** `AGENTS.md` and `CLAUDE.md` capture repo conventions—not your evolving mental models, cross-project prototypes, or engineering taste.
- **Cloud memory locks you in.** Months of context trapped inside one vendor's black box vanish the moment you switch harnesses or models.

<table>
<tr>
<th width="50%">Without DreamWiki — Fresh Session</th>
<th width="50%">With DreamWiki — Implicit ~10ms Recall</th>
</tr>
<tr>
<td>
<sub>You ask: <code>"Explain always-on agents"</code></sub><br /><br />
The agent recites a generic textbook definition, unaware of your ongoing prototypes, architectural constraints, or yesterday's design debate.
</td>
<td>
<sub>You ask: <code>"Explain always-on agents"</code></sub><br /><br />
Your session prefix carries your compact L0 worldview + 72h recent pulse, while pre-prompt recall nudges with 1–2 sparse coordinate pointers (zero self-echo) so strong models pull exact L1 sections or L3 turns on demand via MCP.
</td>
</tr>
</table>

| Capability | Static Repo Docs (`AGENTS.md`) | Proprietary Cloud Memory | **DreamWiki** |
| :--- | :---: | :---: | :---: |
| Human-readable & Git-versioned | Yes | No (Opaque) | **Yes (Markdown Wiki)** |
| Implicit pre-prompt multi-hop recall | No | Yes | **Yes (~6–20 ms CPU)** |
| Works across harnesses & models | Partial | No (Vendor-locked) | **Yes (Claude Code / Codex / Pi / AGY / MCP)** |
| Auditable sleep-time consolidation | No | No | **Yes (`git diff` every run)** |
| Zero-dependency workstation setup | N/A | Login only | **Yes (One-command script)** |

> [!IMPORTANT]
> **Design Principle:** Plain-text Markdown in your private Git repository is the sole Source of Truth. Search indexes are disposable caches. Agent harnesses are interchangeable execution shells.

---

## Core Capabilities

<table>
<tr>
<td width="50%" valign="top">

**Git + Markdown Micro-Ontology**  
Every memory card is Obsidian-compatible Markdown with safe YAML frontmatter, bi-temporal metadata, `[[wikilinks]]`, and 7 action-oriented directed predicates.  
→ [Design Philosophy](docs/01-design-philosophy.md)

</td>
<td width="50%" valign="top">

**Dual-Tier + L2.5 Sovereign Memory (L1 + L2.5 + L3)**  
Matches exact `## Section` excerpts on governed L1 cards, synthesizes debounced L2.5 rolling session digests (upgrading the 72h pulse + 1-line `[Pulse Delta]`), and indexes L3 raw turns in real time with L1 sovereignty preserved.  
→ [Architecture](docs/02-architecture.md)

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Clean-Room Sub-25ms Matrix Recall + `numpy` PPR (v4.4)**  
Vectorizes L3/L2.5 similarity via cached NumPy `Q @ R.T` GEMM, defaults mid-turn `PreInvocation` to high-confidence pure L1 (`cal_vec >= 0.55` + PPR 1-hop `inspires`/`governs`), and keeps explicit `memory_search_raw` forensic drill-down intact.  
→ [Architecture & Scoring](docs/02-architecture.md)

</td>
<td width="50%" valign="top">

**Raw-SSOT Buoys, Live L0 & REM Deep Dream Surgeon**  
120s debounced sidecar attaches 3 objective buoys (`outcome`/`has_spark`/`artifact_refs`) without copying external docs; L1 `l0_summary` deterministically compiles `index.md` with workspace soft-focus; dual-channel X-Ray unlocks Opus 5.5 High Deep Dream for anti-poisoning metabolism + controlled REM cross-domain sparks (`<=3` `inspires` edges).  
→ [Operations & Tuning](docs/05-operations-and-tuning.md)

</td>
</tr>
<tr>
<td width="50%" valign="top">

**30s Turnkey GHCR Image & Pluggable Embeddings**  
Starts in one command with prebuilt `amd64`/`arm64` GHCR images and safe empty-repo `wiki-template/` auto-bootstrap—or scales seamlessly via `--profile qwen3-cpu` and cross-machine RTX GPU → NAS CPU failover (`cosine > 0.999`).  
→ [Deployment Guide](docs/03-server-deployment.md) · [CI/CD & Clean-Room E2E](docs/07-ci-and-cleanroom-e2e.md)

</td>
<td width="50%" valign="top">

**Clean-Room Hooks + 13 MCP Tools + Drift Guard (v4.4)**  
Thin hooks split connect/read timeouts (zero replay on slow `POST /recall`), support workspace opt-out (`disabled_workspaces`/`.dreamwiki-ignore`/`DREAMWIKI_HOOK_SILENT=1`), pass `workspace` for L0 soft-focus, and `/mcp` exposes 13 tools including `memory_audit_health` & `memory_flag_stale`.  
→ [Workstation Onboarding](docs/04-new-machine-quickstart.md) · [Tuning & Audit](docs/05-operations-and-tuning.md)

</td>
</tr>
</table>

---

## Architecture

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/arch-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/arch-light.svg" />
  <img alt="DreamWiki v4.0 Architecture Diagram" src="docs/assets/arch-dark.svg" width="100%" />
</picture>
</div>

| Building Block | Role | Implementation |
| :--- | :--- | :--- |
| **1. Canonical Wiki** | Durable, human-editable Source of Truth | Private Git repo (`index.md`, `wiki/`, `episodes/`, `raw/`, `SCHEMA.md`) |
| **2. Dual-Tier Index** | Disposable sub-20ms multi-hop search cache | SQLite FTS5 + persistent `float16` vectors + 7-predicate `numpy` PPR + L3 cold-tier |
| **3. Dream Worker** | Zero-friction offline synthesis & hygiene | 4-stage pipeline with conflict detection, wikilink pruning, Quarantine gates & Git push |
| **4. Thin Adapters** | Cross-harness Push + Pull bridge | Stdlib Python hook (`mem_hook.py`) + Pi TypeScript extension + native `/mcp` |

---

## Verified Benchmarks

DreamWiki ships an isolated, virtual-clock **Causal Eval Harness** ([`eval/`](eval/)) with a stateless **4-Layer Reverse Auditor** (`VERIFIED` / `CONTESTED` / `INVALID`) and real-time USD budget circuit-breakers.

| Benchmark / Metric | Result | Notes |
| :--- | :--- | :--- |
| **Pre-Prompt Hybrid + PPR Latency** | **`~6–20 ms`** | Pure CPU FTS5 + section vectors + `numpy` PPR (`~0.5 ms`) |
| **L2 7-Scenario Governance Suite** | **`90.0%` pass** (`100%` Whitebox) | Across Gemini / Qwen / GPT-4.1 / Claude (`50.0%` without governance) |
| **LongMemEval-S 30q Exact-Turn Uplift** | **`Recall@1: 48.1% → 66.7%`** | **`Recall@5: 96.3%`** with dual-tier L1+L3 & unified local embeddings (`$0` cloud spend) |
| **Audit Provenance** | **`13/13 VERIFIED`** | Sanitized aggregate reports archived in [`eval/baselines/`](eval/baselines/) |

> Full methodology, reproduction CLI (`python -m eval.cli`), and verified baseline tables live in [06 · Causal Eval Harness](docs/06-causal-eval-harness.md) and [`eval/baselines/v3.1-wave2-summary.md`](eval/baselines/v3.1-wave2-summary.md).

---

## Quickstart

Deploy the hub **once**, then attach as many workstations as you want in under two minutes.

### 1. Start the Server in 30 Seconds (Prebuilt GHCR Image)

Pull the multi-arch `ghcr.io/iskeke/dreamwiki:latest` image—no repo cloning, manual directory creation, or `.env` required. Empty `/data/repo` volumes safely auto-bootstrap from `wiki-template/` (existing repos are strictly skipped):

```bash
curl -fsSLO https://raw.githubusercontent.com/isKEKE/DreamWiki/main/docker-compose.yml
docker compose up -d
curl -fsS http://127.0.0.1:8788/health
```

### 2. Attach Any Workstation (Zero-Clone Interactive TUI on macOS / Windows / Linux)

DreamWiki hosts a zero-dependency interactive TUI setup wizard (`client/setup.py`) at `/client/*` — or open the Constellation UI (`http://127.0.0.1:8788`) and click **⌘ Connect** to copy the exact command for your host. It auto-detects installed harnesses, lets you pick only what you use (zero unused directories created), merges configs non-destructively, and runs a live smoke test:

```bash
# macOS / Linux / WSL — zero git clone needed (launches interactive TUI)
curl -fsSL http://127.0.0.1:8788/client/install.sh | bash -s -- --hub-url http://127.0.0.1:8788
```

```powershell
# Windows (PowerShell 5.1 / 7) — zero git clone needed (launches interactive TUI)
$env:DREAMWIKI_HUB_URL="http://127.0.0.1:8788"; irm "$env:DREAMWIKI_HUB_URL/client/install.ps1" | iex
```

Optional automatic server rolling updates (strictly label-scoped to `memory-hub`, never touching other containers):

```bash
docker compose --profile auto-update up -d
```

> For binding a private `personal-memory` Git repository, SSH Deploy Keys, Tailscale/HTTPS reverse proxy, optional `--profile qwen3-cpu` / cross-machine GPU failover, and Clean-Room E2E CI/CD, see [03 · Server Deployment](docs/03-server-deployment.md), [04 · Workstation Onboarding](docs/04-new-machine-quickstart.md), and [07 · CI/CD & Clean-Room E2E](docs/07-ci-and-cleanroom-e2e.md).

---

## Supported Harnesses & MCP

| Harness | L0 Worldview Injection | Pre-Prompt Soft Recall | Async Turn Capture | Active MCP Tools |
| :--- | :--- | :--- | :--- | :--- |
| **Claude Code** | `SessionStart` (`L0 + 72h pulse`, 0-RTT drift guard) | `UserPromptSubmit` (`pointer`, session dedup) | `Stop` (nested JSONL tail scan) | `~/.claude.json` (`/mcp`) |
| **Codex CLI** | `SessionStart` (`L0 + 72h pulse`, 0-RTT drift guard) | `UserPromptSubmit` (`pointer`, session dedup) | `Stop` | `config.toml` (`/mcp`) |
| **Pi Agents** | `session_start` (`L0 + 72h pulse`, 0-RTT drift guard) | `before_agent_start` (`pointer`, session dedup) | `agent_end` / `agent_settled` | `mcp.json` (`/mcp`) |
| **Antigravity (AGY)** | Lazy `PreInvocation` (`L0 + 72h pulse`, zero subagent waste, `CHECKPOINT` auto-recovery) | `PreInvocation` (`pointer`, epoch dedup, zero self-echo) | `Stop` (unbounded tail scan) | `mcp_config.json` (`/mcp`) |
| **Any MCP Client** | `memory_index` | `memory_search` | `memory_write` | Streamable HTTP `/mcp` (generic snippet in TUI) |

<details>
<summary><strong>Inspect all 13 native Streamable HTTP MCP tools (<code>POST /mcp</code>)</strong></summary>

<br />

| Tool | Purpose |
| :--- | :--- |
| `memory_index` | Read the compact L0 worldview index (`index.md`). |
| `memory_search` | Run hybrid semantic + FTS5 + 7-predicate `numpy` PPR multi-hop recall. |
| `memory_search_raw` | Explicitly drill down into L3 cold-tier raw conversation transcripts by query, date, or workspace. |
| `memory_read` | Read full Markdown body, epistemic metadata, and outbound/inbound relations of a card (accepts `target` or `slug`). |
| `memory_graph` | Inspect a card's typed relations & 2-hop PPR neighborhood, or fetch full graph stats. |
| `memory_write` | Create/update a card with safe YAML & typed relations, refresh embeddings, and push to Git. |
| `memory_dream` | Check Dream Worker status, test LLM connectivity, preview (`dry_run`), consolidate, or sync Git repos. |
| `memory_clip` | Clip an SSRF-guarded URL or fleeting note into the Quarantine queue (never mutates `wiki/` directly). |
| `memory_quarantine` | List, approve, or reject pending external clips and high-blast-radius diff proposals. |
| `memory_verify_card` | Re-verify a card (`verified_at` → today, `trust` → `user_verified`) while preserving body and edges. |
| `memory_audit_stale` | List aged `volatile` cards with live `freshness_factor` metrics. |
| `memory_audit_health` | Run the 0-LLM quantile-adaptive brain X-Ray (including linked recency skew & flagged cards) and inspect the dual-channel Deep Dream trigger gate. |
| `memory_flag_stale` | Flag an outdated or superseded card directly into the X-Ray negative-feedback queue for Deep Dream metabolism. |

</details>

<details>
<summary><strong>Security & privacy boundaries</strong></summary>

<br />

- **Private Network + Optional Bearer Auth**: Keep `MEMORY_API_TOKEN` empty for zero-friction LAN / Tailscale / WireGuard access, or set it to enforce constant-time Bearer auth across all write, admin, and `/mcp` routes (`GET /health` remains open for probes).
- **SSRF & Prompt-Injection Defense**: `/connectors/clip` allows only `http`/`https`, validates resolved IPs on every redirect hop (blocking private/loopback/link-local/CGNAT ranges), caps responses at 2 MB, and routes untrusted clips & risky diffs into Quarantine with heuristic injection checks.
- **Raw Archive Privacy Control**: Toggle `ARCHIVE_RAW_TO_GIT=false` to keep raw turn archives strictly local to the container while versioning only distilled Markdown cards in Git.
- **Least-Privilege Git & Secret Redaction**: Uses a single-repo SSH Deploy Key and redacts API keys, Bearer tokens, passwords, and private key blocks before writing to disk.

</details>

---

## Documentation

All engineering specifications, tuning lessons, and deployment runbooks live in [`docs/`](docs/):

| Guide | What You'll Find |
| :--- | :--- |
| **[01 · Design Philosophy](docs/01-design-philosophy.md)** | Why repo rules and vanilla RAG miss personal memory, and the 4-component convergence |
| **[02 · Technical Architecture](docs/02-architecture.md)** | Sequence diagrams, dual-tier L1/L3 recall math, Quiet Gate, and 4-stage Dream internals |
| **[03 · Server Deployment](docs/03-server-deployment.md)** | Docker setup, Deploy Keys, reverse proxy, and optional multi-endpoint embedding failover |
| **[04 · Workstation Onboarding](docs/04-new-machine-quickstart.md)** | Multi-machine setup for Windows, macOS, Linux, and WSL plus TLS/proxy troubleshooting |
| **[05 · Operations & Tuning](docs/05-operations-and-tuning.md)** | Threshold calibration, epistemic governance tuning, Git recovery, and chat history migration |
| **[06 · Causal Eval Harness](docs/06-causal-eval-harness.md)** | Isolated empty-brain wind tunnel, virtual clock, LongMemEval-S adapter, and 4-layer reverse audit |
| **[07 · CI/CD & Clean-Room E2E](docs/07-ci-and-cleanroom-e2e.md)** | Turnkey GHCR multi-arch releases, safe bootstrap, client drift guard, NAS atomic rollback, and isolated two-container E2E |

> **Repository Modules:** [`server/`](server/) (FastAPI hub, hybrid+PPR indexer, L2.5 digester, 0-LLM X-Ray, Dream Worker, UI) · [`client/`](client/) (workstation hooks, Pi extension, installers) · [`surgeon/`](surgeon/) (decoupled Clean-Room Deep Dream surgeon & Gate 1–3) · [`tests/e2e/`](tests/e2e/) (isolated Clean-Room L2a/L2b E2E) · [`wiki-template/`](wiki-template/) (starter memory repo) · [`eval/`](eval/) (causal benchmark & audit harness) · [`docs/`](docs/) (guides & assets).

---

## ☕ Fuel the Eval Wind Tunnel (Sponsor)

DreamWiki runs locally for **$0/month** — no cloud lock-in, no SaaS tax, no subscription traps.

**The catch:** toy 100k-token chat benchmarks are way too polite. Real coding agents burn **millions to tens of millions of tokens** of messy diffs, stack traces, and half-baked ideas — and torture-testing a memory engine at that scale across frontier LLM families burns real API credits fast (even our smaller 30-question audited matrix cost `$6.0042`, and my wallet flinched).

If DreamWiki saved you time, sparked an idea, or you just want to watch frontier models sweat through harder, noisier benchmarks, consider tossing a few API tokens into the wind tunnel:

- **Current Community Goal ($50):** Unlock our next open benchmark — a **10M+ token high-noise coding-agent stress corpus + LongMemEval-M (~1.5M tok/case)** — to hunt down real consolidation drift and retrieval edge cases, with every 4-layer reverse-audited report published openly under [`eval/baselines/`](eval/baselines/).

👉 **[Sponsor API Tokens on Ko-fi](https://ko-fi.com/keke9527)** *(100% goes to API credits & caffeine; zero corporate overhead.)*

---

## License

Released under the [MITNC-1.0 License](LICENSE).

---

## Star History

<a href="https://www.star-history.com/#isKEKE/DreamWiki&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=isKEKE/DreamWiki&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=isKEKE/DreamWiki&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=isKEKE/DreamWiki&type=Date" />
 </picture>
</a>
