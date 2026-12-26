# 01 · Design Philosophy & First Principles

## 1. The Core Observation: "Raising an Agent"

When base LLMs converge in raw coding and reasoning capability, **context density about the user** becomes the decisive differentiator.

Two real-world observations motivated DreamWiki (Personal Memory Hub):

1. **The Implicit Association Moment**: In consumer chat products with global memory, you can start a fresh session and ask a terse conceptual question such as *"Explain always-on agents."* Instead of returning a generic textbook definition, the assistant spontaneously maps the concept onto your own past brainstorms—e.g., connecting *Always-on Runtime* to your persona-agent concept on one branch and your multi-agent pipeline idea on the other. Understanding happens instantly through **Analogical Mapping**: anchoring a new abstract idea onto coordinates that already exist in your personal mental model.
2. **The Private Context Gravity Well**: Even mediocre enterprise assistants become disproportionately useful when wired into an organization's private knowledge graph (emails, docs, architecture history, team decisions). Conversely, a frontier coding agent that wakes up with amnesia every session has to re-learn who you are, how you think, and what you are incubating.

From this follows a practical conclusion: **an AI agent can be "raised" over time**. It becomes dramatically smarter not because its model weights change, but because its representation of *your* ideas, taste, terminology, rejected paths, and active projects compounds every week.

---

## 2. Why Existing Coding-Agent Memory Mechanisms Fall Short

Most coding harnesses already provide project instructions (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`), repo maps (`.memory/`), and self-improvement logs (`.learnings/`, `/learn`). Why do they still fail to produce the "it truly knows me" experience?

Because memory splits into **four distinct categories**, and coding harnesses only cover the first two:

| Memory Category | What It Holds | Typical Coding-Harness Tool | Status Before DreamWiki |
| :--- | :--- | :--- | :--- |
| **1. Repo State Memory** | Directory tree, tech stack, active branch/focus | `.memory/context.md`, `project-map.md` | Covered (repo-scoped, static) |
| **2. Procedural & Correction Memory** | Workflows, style rules, "never repeat mistake X" | `AGENTS.md`, Skills, `.learnings/`, `/learn` | Covered (negative constraints & SOPs) |
| **3. Personal Profile & Taste** | Thinking style, aesthetic floor, infra boundaries, preferences | Missing | Scattered or absent |
| **4. Idea Constellation & Episodic History** | Half-formed brainstorms, incubating prototypes, mental models, conceptual links, why old paths were abandoned | Missing | Trapped in unread raw chat logs |

Beyond content mismatch, existing mechanisms hit **three structural bottlenecks**:

1. **High Write Friction**: During fast brainstorming in a personal sandbox workspace, humans will never pause every five minutes to maintain tidy Markdown schemas. Any memory system that depends primarily on manual note-taking dies within two weeks.
2. **The Always-On vs. Pull-Only Dilemma**:
   - *Always-on instruction files* (`AGENTS.md`) have strict context budgets and degrade attention when bloated with months of notes.
   - *Pull-only tools* (Skills, MCP search) only fire when the model realizes it should look something up. When you casually ask *"Explain always-on agents"*, nothing tells a fresh model that it already knows about your persona-agent project—**the model does not know what it knows**.
3. **Cloud Vendor Lock-In**: Accumulating six months of ideas inside a single vendor's cloud memory creates a switching trap. Moving from Codex to Antigravity, Pi Agents, or Claude Code resets your "raised" companion back to a stranger.

---

## 3. Architectural Synthesis: Five Theoretical Layers -> Four Practical Parts

To escape vendor lock-in while reproducing—and improving upon—implicit global memory, DreamWiki synthesizes ideas from five leading 2025–2026 agent memory paradigms:

| Paradigm / Project | Idea Adopted | Trade-Offs Avoided |
| :--- | :--- | :--- |
| **Karpathy LLM Wiki** | Immutable `raw/` archive + LLM-compiled `wiki/` + `index.md` + `log.md` + `SCHEMA.md` in plain Markdown | Pure grep-only search (weak on cross-lingual semantic analogy) |
| **OpenViking (L0/L1/L2)** | Progressive disclosure: compact L0 worldview index -> L1 topical cards -> L2 full episodes/raw logs | Heavy dedicated virtual-FS server stack for a single-user setup |
| **Graphiti (Zep)** | Bi-temporal metadata (`valid_from`, `updated`, `superseded_by`) + 7-predicate micro-ontology so evolving opinions preserve lineage | Running a heavy external graph database (Neo4j/FalkorDB) for a personal brain |
| **Anthropic Auto-Dream & Letta Sleep-Time Compute** | Asynchronous 4-stage offline consolidation (Orientation -> Gather/Triage -> Consolidate -> Guarded Apply & Reindex) during idle hours | Doing heavy LLM synthesis synchronously on the hot interaction path |
| **Local Hybrid Search (SQLite FTS5 + ONNX + `numpy` PPR)** | Local-first, zero-cloud bilingual keyword + incremental `sha256` section-chunked ONNX + weighted directed Personalized PageRank (PPR) multi-hop retrieval | Slow CPU cross-encoder rerankers or LLM query expansion inside latency-sensitive pre-prompt hooks |

### Collapsing Complexity into 4 Concrete Components

In day-to-day operation, the entire design reduces to **four simple, orthogonal parts**:

1. **The Notebook (Canonical Source of Truth)**: A private Git repository of plain Markdown files (`personal-memory`). Human-readable, editable in Obsidian or any editor, auditable via `git diff`, and completely independent of any AI vendor or database.
2. **The Search Engine (Disposable Derived Cache)**: A fast local hybrid index (bilingual SQLite FTS5 + `sha256`-cached section-chunked multilingual ONNX embeddings + 7-predicate weighted directed `numpy` PPR + smooth `volatile` freshness decay) running in memory on a lightweight 24x7 home server/VPS. If deleted, it rebuilds from the Markdown repo in ~1–2 seconds.
3. **The Night-Shift Archivist (Dream Worker)**: A scheduled background worker that reads raw captured conversation turns from an inbox queue, filters noise, retrieves high-similarity conflict candidates, merges durable insights into existing cards (emitting `supersedes` links and auto-refreshing `verified_at` on substantive empirical updates), runs tiered `index.md` / `profile/*` guardrails, commits and pushes to Git, and refreshes the index incrementally.
4. **The Adapters (Dual-Channel Push + Pull)**: Ultra-thin harness hooks/extensions (Push: L0 on start, top-K soft hints with JIT epistemic guidance before prompts, async capture on stop) paired with a standard Streamable HTTP MCP endpoint (Pull: deep reads, explicit graph traversal, immediate writes, Quarantine review, stale audit, quick clip, and manual dream trigger).

---

## 4. Epistemic Hygiene & Zero-Burden Self-Healing (v2.5 -> v3.0)

Once a personal memory system runs for months, **two subtle failure modes** emerge that plain RAG never solves:

1. **Prior Poisoning & Echo Chambers**: Fast-moving external observations—such as *"Model X cannot handle long tool chains"* or *"Framework Y breaks on Windows"*—quickly go stale as upstream ecosystems ship fixes. If injected verbatim alongside timeless personal preferences, an agent treats a 4-month-old limitation as eternal law and prematurely vetoes better solutions. Worse, unverified Assistant guesses or untrusted clipped web pages can silently inject false facts or prompt-injection payloads into long-term memory.
2. **The Human-Review Trap**: Asking a busy user to manually audit dense, compressed Wiki cards every 60 days—and click "re-verify" buttons or approve every routine `index.md` append—fails in practice. High-density technical claims often require real experiments or checking live vendor docs; humans do not have the bandwidth to patrol old notes, so review queues pile up and the L0 index freezes.

DreamWiki v3.0 solves both problems by shifting epistemic freshness into the **data plane** (inspired by HTTP *Stale-While-Revalidate* and human associative memory):

- **Trust × Volatility Classification**: Every card carries `trust` (`user_verified` T3 / `self_conversation` T2 / `external_untrusted` T1) and `volatility` (`timeless` V0 / `evolving` V1 / `volatile` V2) plus `verified_at`.
- **Vacation-Safe Smooth Decay (`volatile` Only)**: `timeless` and `evolving` cards stay at **`1.0x` permanently**—taking a month off never causes amnesia. Only `volatile` external observations smoothly decay with a configurable exponential half-life (`VOLATILE_HALF_LIFE_DAYS=90`) and a gentle floor (`VOLATILE_DECAY_FLOOR=0.75`), so older external notes never vanish or become unsearchable—they simply yield naturally when fresher conclusions exist on the same topic.
- **Just-In-Time (JIT) Verification on Read**: Rather than nagging the user in advance, `/recall` attaches lightweight JIT verification guidance only when an aged `volatile` card (`> 60d`) or `external_untrusted` note actually enters context—instructing the active agent to check current official docs for API/model specs or treat past empirical findings as a checklist to validate when relevant.
- **Self-Healing Metabolism on Write**: During overnight consolidation, Dream automatically retrieves high-similarity existing cards to detect conflicts (`supersedes`) and automatically refreshes `verified_at` whenever a first-party user conversation substantively updates a card's body—while strictly forbidding cosmetic edits or external-only inputs from washing timestamps.
- **Tiered Quarantine Guardrails**: External `T1` clips and high-impact `wiki/profile/*` edits always stage into Quarantine with heuristic prompt-injection checks. Meanwhile, `index.md` passes through a **4-gate tiered evaluator**—purely additive, bounded, injection-free updates auto-pass so L0 never freezes even if you rarely open the web UI, while deletions, large rewrites (`> 20%`), or suspicious payloads are blocked for human review.

---

## 5. Coordinate-First Strong-Model Recall & Compaction Resilience (v4.1)

A 4-day real-world production trace (140 agent sessions, 339 human turns) revealed an architectural mismatch when pairing classic RAG-style pre-prompt injection with modern frontier coding models:

- **Per-Turn Blind Excerpt Push Backfires on Strong Models**: Pushing ~3 KB of card excerpts and L3 raw snippets on 90%+ of turns injects noise, causes same-session L3 self-echo (~44.5% of L3 hits), burns prompt cache efficiency, and accelerates hitting host context compaction limits.
- **Strong Models Prefer Coordinates Over Force-Fed Prose**: Frontier models excel at scanning a compact, prefix-cacheable map (`L0 index` + a deterministic zero-LLM `72h recent pulse`) and deciding *when* to pull full cards or raw transcripts via MCP (`memory_read` / `memory_search_raw`).
- **Two Modes for Two Model Tiers**:
  - **`pointer` (Client Default in v4.1)**: Clients request high-threshold (`min_score=0.62`), session-deduplicated, self-echo-free (`exclude_session_id`) sparse pointers—at most 2 lines (`<= 320` chars total) with compact JIT staleness/T1 tags. Routine turns stay completely silent; high-confidence cross-session hits act as a 1-line nudge to call MCP.
  - **`excerpt` (Server Backward-Compatible Default / Weak-Model Escape Hatch)**: Servers keep `excerpt` as the default `/recall` contract (preserving existing integrations and `eval/` baselines). Users running smaller or lower-reasoning models that hesitate to issue extra MCP tool calls can flip `recall_format` to `"excerpt"` in `~/.memory-hub.json` or `MEMORY_HUB_RECALL_FORMAT=excerpt`.
- **Compaction-Epoch Awareness**: Long coding sessions trigger lossy host context compactions (`CHECKPOINT` in AGY) that wipe previously injected L0 maps and recalled pointers. Client hooks treat each `CHECKPOINT` as a new **compaction epoch**: atomically restoring `L0 + 72h pulse`, clearing per-session coordinate dedup caches to eliminate "ghost deduplication", and keeping explicit MCP `memory_search_raw` unfiltered by session so the model can always recover earlier in-session details after compaction.

---

## 6. Two-Layer Metabolism, Clean-Room Recall & REM Deep Dream (v4.2 -> v4.4)

Running DreamWiki continuously across real multi-room coding days exposed three structural lessons beyond single-turn recall:

1. **Slow Structural Drift Requires Separate "Eyes" and "Hands" (v4.2)**: Nightly Dream handles day-to-day incremental consolidation, yet over weeks cards can still bloat, duplicate across phrasing variants, or drift out of sync with `index.md`. Rather than embedding another autonomous agent inside the lightweight server container, DreamWiki splits long-term hygiene into **zero-LLM quantile X-Ray "Eyes"** (`server/health_xray.py` + 7-day zero-privacy telemetry) and an optional, physically decoupled **Clean-Room Docker Surgeon "Hands"** (`surgeon/`) gated by pre-merge hard-fact & shadow A/B recall checks (Gate 1 + Gate 2) and 7-day cycle verification (Gate 3).
2. **Voice Dictation & Debounced L2.5 Working Pulse (v4.3)**: Long multi-clause spoken prompts (`>55` chars) can optionally split into 2–4 clauses in one batched embedding call (Voice Clause-MaxSim, opt-in via env in v4.4), while the **Stop-hook debounced L2.5 `SessionDigester`** compresses each active room into a compact rolling status digest (`<= 72` chars in v4.4) upgrading the 72h pulse.
3. **Clean-Room Mid-Turn Discipline, Raw-SSOT Objective Buoys & REM Cross-Domain Sparks (v4.4)**: Six days of production telemetry showed that aggressive mid-turn pushing (weak `[MemPtr?]` hints, automatic L3 raw fallback, cross-room `[Pulse Delta]`, and 4-clause fan-out) introduced >95% mid-turn noise and timeout retries, while a static `index.md` + structural-only X-Ray gate prevented the Opus Surgeon from retiring stale toolchain decisions. In v4.4, DreamWiki strictly guards the **Two-Stage Clean-Room Relay**:
   - **Mid-turn stays whisper-quiet**: Default `PreInvocation` narrows to high-confidence pure L1 (`cal_vec >= 0.55` + PPR 1-hop `inspires`/`governs`), splits connect vs. read timeouts so slow requests never replay to backup URLs, and supports per-workspace opt-out (`disabled_workspaces` / `.dreamwiki-ignore` / `DREAMWIKI_HOOK_SILENT=1`). Strong models read fresh L0 and pull details autonomously via MCP (`direct_read_ratio`).
   - **Raw remains the sole SSOT**: Rather than duplicating external project docs into the memory repo, the 120s debounced sidecar attaches 3 objective post-hoc buoys (`outcome`, `has_spark`, `artifact_refs`) to SQLite `session_digests` as soft priors for nightly Dream.
   - **Live L0 + Unlocked Dual-Mission Opus Deep Dream**: L1 `l0_summary` deterministically compiles `index.md` (automatically retiring `superseded_by` cards), `/l0-index?workspace=...` adds `[current]` soft focus without hiding cross-project cards, and a dual-channel X-Ray gate (Semantic Metabolism + Structural Emergency, plus linked recency skew & `memory_flag_stale`) unlocks `Opus 5.5 High` Deep Dream for both anti-poisoning metabolism and controlled REM cross-domain sparks (`<= 3` `inspires` edges per cycle).

---

## 7. Non-Negotiable Design Rules

1. **Git Markdown is the Sole Source of Truth**: Databases, embeddings, and queues are ephemeral; your Markdown repository (serialized strictly via `yaml.safe_dump` under a global Git `RLock`) is forever.
2. **Zero Blocking on the Hot Path**: Client hooks enforce strict short timeouts (500–800 ms) and degrade silently to `{}` if the server is unreachable. Your coding flow must never stall because of memory infrastructure.
3. **Zero Periodic Human Maintenance**: Freshness, conflict resolution, and safe L0 growth must self-heal automatically during normal use; human review is reserved exclusively for untrusted external inputs (`T1`), `wiki/profile/*`, and destructive/anomalous `index.md` diffs.
4. **Soft Hints, Never Bossy Orders**: Implicitly recalled snippets are framed as optional context hints (with explicit JIT caution for aged `volatile` or `T1` items)—models weave them in naturally when helpful and ignore them during routine debugging.
5. **Defense-in-Depth Hygiene**: Quiet Gate filters noise on recall; redaction strips secrets before touching disk or Git; SSRF & 2 MB guards protect URL clipping; optional `MEMORY_API_TOKEN` Bearer auth secures shared or public reverse-proxied deployments while keeping private LAN/Tailnet zero-friction.
6. **Global Brain, Scoped Knowledge**: Adapters install globally on every workstation rather than tying to a single workspace. Cards carry a `scope` (`global`, `incubator`, or `project:<name>`) so sandbox brainstorming and isolated production repos coexist cleanly without polluting each other.
