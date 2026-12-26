# 02 · Technical Architecture & System Diagrams

## 1. End-to-End Topology

DreamWiki (Personal Memory Hub) intentionally separates **stateless workstations** (Windows / macOS / Linux / WSL) from a **single always-on container** hosted on a lightweight home NAS, homelab server, or VPS.

- **Why keep the search engine & Dream Worker on a 24x7 NAS/VPS?**
  - Embedding models stay warm in RAM, avoiding multi-second cold starts on every hook invocation (~6–20 ms steady-state server latency).
  - Sleep-time consolidation runs even while your laptop/desktop is powered off.
  - Every workstation, WSL environment, or future autonomous agent connects to the exact same brain over LAN or Tailscale.
- **Why keep clients ultra-thin?**
  - No local model downloads, no Node/Python heavy dependencies, no local database sync conflicts. Onboarding a brand-new PC takes one script and <3 minutes.

```mermaid
flowchart TB
    subgraph WORKSTATIONS["Workstations (Windows / Linux / macOS / WSL)"]
        direction LR
        AGY["Antigravity (AGY)<br/>hooks.json + mcp_config.json"]
        PI["Pi Agents<br/>extensions/memory-hub.ts + mcp.json"]
        CDX["Codex CLI<br/>hooks.json + config.toml"]
        HOOK["Unified Adapter<br/>mem_hook.py (stdlib only)"]
        AGY --> HOOK
        CDX --> HOOK
    end

    subgraph GATEWAY["Private Network / Reverse Proxy"]
        GW["HTTPS Reverse Proxy + Private DNS / Tailscale<br/>Private LAN/Tailnet Zero-Friction or Optional Bearer Auth"]
    end

    subgraph HUB["DreamWiki Container (Single Python 3.12 Docker Service · v4.4.0)"]
        direction TB
        HTTP["FastAPI Server (:8788) + Optional Bearer Auth + Git RLock<br/>/ (UI) · /health · /client/* · /l0-index?workspace&include_recent=true · /pulse-delta · /recall · /raw/search · /ingest<br/>/cards/{slug}/{verify,flag-stale} · /graph · /quarantine/* · /audit/{stale,health,sparks,telemetry,baseline,surgeon-watermark} · /connectors/* · /mcp"]
        RET["Clean-Room Matrix Recall + L2.5 Sidecar (indexer.py + embeddings.py + session_digester.py)<br/>Cached NumPy Q@R.T · Pure L1 High-Confidence Gate · 3 Objective Buoys · Live L0 Compiler<br/>7-Predicate numpy PPR + float16 SQLite Vectors + Decision 21d Volatile Decay"]
        XRAY["0-LLM Brain X-Ray & Auto-Bootstrap (health_xray.py + server.py)<br/>P98 Dupes · Linked Recency Skew · Flagged Stale · Dual-Channel Surgeon Gate · Safe Bootstrap"]
        QUAR["Quarantine & Tiered Gate (quarantine.py)<br/>/data/index/quarantine/ · Injection Detector<br/>4-Gate index.md Auto-Pass Evaluator"]
        CONN["Connectors (connectors.py)<br/>Gitea Incremental Sync · SSRF-Guarded Quick-Clip (2MB Cap)"]
        INBOX["Redacted Inbox Queue<br/>inbox/pending/*.json -> archive/ | failed_batches/"]
        DREAM["Dream Worker + Scheduler (dream_worker.py)<br/>Daily Episode Merge · JSON Repair+Retry · Poison Quarantine · [[wikilink]] Pruning"]
        REPO["Local Git Clone<br/>index.md · wiki/ · episodes/ · raw/ · SCHEMA.md"]

        HTTP <--> RET
        HTTP <--> XRAY
        HTTP --> INBOX
        HTTP <--> REPO
        HTTP <--> QUAR
        HTTP <--> CONN
        CONN --> QUAR
        CONN --> INBOX
        INBOX --> DREAM
        DREAM <--> RET
        DREAM --> QUAR
        DREAM <--> REPO
        QUAR --> REPO
    end

    subgraph EXTERNAL["Backing Services (Optional Extensions)"]
        GIT["Self-Hosted Git (Gitea / GitHub)<br/>Private Repo: personal-memory<br/>Scoped Writable Deploy Key"]
        LLM["OpenAI-Compatible Dream & Triage LLM<br/>(Tiered Triage / Consolidate or Local GPU)"]
        SURG["Optional Clean-Room Surgeon (surgeon/)<br/>Decoupled Container · Gate 1-3 Verified"]
    end

    HOOK -- "HTTP JSON (<800ms · 0-RTT Drift Guard)" --> GW
    PI -- "HTTP JSON + MCP" --> GW
    AGY -. "Streamable HTTP MCP (/mcp, 13 tools)" .-> GW
    CDX -. "Streamable HTTP MCP (/mcp, 13 tools)" .-> GW
    GW --> HTTP
    REPO <-- "SSH Push/Pull" --> GIT
    DREAM -- "2-Stage JSON Consolidation" --> LLM
    SURG -. "Isolated deep-dream/* Branch PR" .-> GIT
```

---

## 2. Online Path: Dual-Channel Recall & Capture Sequence

Every user turn follows a deterministic Push + Pull lifecycle:

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant H as Harness (AGY / Pi / Codex)
    participant A as Thin Adapter (mem_hook.py / memory-hub.ts)
    participant S as DreamWiki Server (:8788)

    Note over H,S: Session Initialization (Lazy First Turn on AGY, Session Start on Pi/Codex)
    H->>A: First human PreInvocation / session_start / SessionStart
    A->>S: GET /l0-index?include_recent=true (timeout 600ms)
    S-->>A: Compact index.md + 72h L2.5 pulse + recent_pulse_cursor + client_version
    A-->>H: Inject L0 + 72h Pulse (+ 24h-throttled drift notice if local hook lags)

    Note over U,S: Active Turn (Coordinate-First Recall + Optional [Pulse Delta])
    U->>H: "Explain always-on agents" (or long multi-clause spoken prompt)
    H->>A: PreInvocation / UserPromptSubmit / before_agent_start
    A->>A: Deduplicate same-turn prompt hash + check 15m pulse_since cooldown
    A->>S: POST /recall {query, top_k=2, min_score=0.62, recall_format=pointer, exclude_session_id, pulse_since?}
    S->>S: Quiet Gate -> Voice Clause-MaxSim (if >55c) -> FTS5 + float16 Dense + 7-Pred PPR + Decay (~6-20ms)
    S-->>A: <=2 Sparse Pointers ([MemPtr] / [MemPtr?]) + optional 1-line [Pulse Delta]
    A-->>H: Inject hidden systemMessage / append systemPrompt

    opt Agent wants full card, L3 raw transcript, graph, X-Ray, clip, Quarantine review, or write (Pull Channel)
        H->>S: POST /mcp (12 Streamable HTTP MCP tools incl. memory_search_raw & memory_audit_health)
        S-->>H: Full Markdown card / L3 raw turns / typed 2-hop graph / X-Ray / Quarantine / Git commit
    end

    H-->>U: Personalized response anchored in user's own concepts

    Note over H,S: Turn Teardown (Zero-Friction Capture + L2.5 Rolling Digest)
    H->>A: Stop / agent_settled
    A->>S: POST /ingest {harness, session_id, turn_key, workspace, user_input, assistant_output}
    S->>S: Regex redaction + in-place turn_key dedup -> inbox/pending/*.json + instant L3 index + debounced L2.5 SessionDigester
    S-->>A: 202 Accepted
```

### Dual-Channel Read Architecture (v4.1): Coordinate-First & Compaction-Epoch Recovery

In `v4.1`, online recall separates **prefix orientation** from **per-turn associative nudging**:

1. **Lazy Prefix Orientation (`L0 + 72h Recent Pulse`)**:
   - `GET /l0-index?include_recent=true` deterministically aggregates recent `episodes` and unconsolidated `raw_pending` session topics (zero LLM calls, `<= 10` lines / `<= 850` chars) alongside `index.md`.
   - For **AGY**, `SessionStart` returns `{}` so subagents and Swarm workers (which have no human `lastUserInput`) incur **0 KB** of L0 overhead. Both first-turn lazy L0 injection and post-`CHECKPOINT` compaction recovery are unified inside `PreInvocation`.
2. **Sparse Coordinate Pointers & Zero Self-Echo**:
   - Client hooks default to `recall_format="pointer"` and `min_score=0.62`, passing `exclude_session_id` (eliminating same-session L3 self-echo in automatic recall) plus `exclude_slugs` / `exclude_raw_refs` (preventing repeated hints within the same epoch).
   - Server `/recall` keeps `excerpt` as its backward-compatible default (overridable per request or via `MEMORY_RECALL_FORMAT`), while `pointer` emits at most 2 compact coordinate lines (`<= 320` chars total) with inline JIT staleness/T1 badges pointing to `memory_read` or `memory_search_raw`.
   - Explicit `POST /raw/search` and MCP `memory_search_raw` intentionally **do not** exclude the current session by default, acting as a lossless detail-recovery lifeline after context compaction.
3. **Compaction-Epoch Recovery & Unbounded `Stop` Tail Scan**:
   - When `mem_hook.py` detects a new AGY `CHECKPOINT` via bounded tail scanning (including mid-turn `invocationNum > 0`), it atomically restores `L0 + 72h pulse` and resets that session's `seen_coords` and turn `recall` buckets—preventing "ghost deduplication" where wiped coordinates would stay suppressed.
   - `Stop` extraction reverse-scans beyond the legacy 60-line limit (skipping `CHECKPOINT` and `SYSTEM_MESSAGE` entries) so 90–250+ step coding turns still capture the real `USER_INPUT` and final assistant reply cleanly.

### Cross-Harness Event Mapping

All harnesses converge onto the same server contract through minimal formatting shims:

| Unified Action | Antigravity (AGY) | Pi Agents | Codex CLI |
| :--- | :--- | :--- | :--- |
| **Inject L0 + 72h Pulse** | Lazy in `PreInvocation` (`SessionStart` returns `{}` to block subagent leakage; auto-recovers on `CHECKPOINT`) | `session_start` cache + `before_agent_start` (`systemPrompt`) | `SessionStart` (`hookSpecificOutput.additionalContext`) |
| **Pre-Prompt Sparse Pointer** | `PreInvocation` (`lastUserInput`, `pointer`, `min_score=0.62`, epoch-scoped dedup) | `before_agent_start` (`event.prompt`, `pointer`, session dedup) | `UserPromptSubmit` (`prompt`, `pointer`, session dedup) |
| **Async Capture to Inbox** | `Stop` (unbounded bounded-tail scan skipping `CHECKPOINT`/`SYSTEM_MESSAGE`) | `agent_end` + `agent_settled` | `Stop` (`transcript_path` / `last_assistant_message`) |
| **On-Demand Tools** | Streamable HTTP MCP (`~/.gemini/config/mcp_config.json`) | Streamable HTTP MCP (`~/.pi/agent/mcp.json`) | Streamable HTTP MCP (`~/.codex/config.toml`) |

---

## 3. Hybrid + PPR Recall & Epistemic Decay Engine (`server/indexer.py`)

Running on a modest 4-core CPU without a GPU requires careful algorithmic choices so that **bilingual (English + Chinese) multi-hop cross-concept association** stays under ~20 ms while preventing outdated external claims from dominating recall.

### Five-Stage Retrieval & Freshness Pipeline

1. **Quiet Gate (Pre-Filter)**
   - Immediately short-circuits (`skipped: true`, ~0.1 ms) when a prompt is:
     - Shorter than 4 characters;
     - An exact chitchat/acknowledgement phrase (`ok`, `thanks`, `continue`, or short CJK equivalents);
     - A single-line shell command (`git ...`, `docker ...`, `ssh ...`, etc.);
     - A multi-line error stack trace.
2. **Bilingual FTS5 Keyword Search (Signed BM25 & Pre-Filter Scoping)**
   - `tokenize_bilingual()` emits lowercase ASCII tokens (plus hyphen sub-tokens) **and** CJK 2-grams + 3-grams, weighted across `title` (4.0), `tags` (2.5), and `body` (1.0).
   - Candidate eligibility (`eligible_slugs`) is computed **before** FTS5 normalization: archived/superseded cards (when `filter_superseded=True`) are excluded up front, and under `scope_filter` L2 `episodes/` require an exact `scope` match while L1 `wiki/` cards match `{scope_filter, "global"}`.
   - `_normalize_fts_rows()` normalizes signed relevance (`-bm25()`) separately for L1 `wiki/` and L2 `episodes/` so negative FTS5 IDF on small/dense corpora (`df > N/2`) never causes sign inversion and retired/global-episode hits cannot crush active card scores.
3. **Incremental `sha256`-Cached Section-Chunked ONNX Embeddings**
   - Model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-dim, ~220 MB, via `fastembed` / ONNX Runtime CPU).
   - Each card is split at `## ` H2 headings (plus a title+tags+snippet lead chunk) and max-pooled so multi-topic cards preserve sharp sub-topic recall.
   - Each card's chunks are cached against a `sha256` content fingerprint in memory/index state: single-card updates recompute embeddings **only for new or modified cards** (>20x faster than full rebuilds). Use `POST /reindex?full=true` to force a full-corpus recomputation.
   - Cosine similarity $v_{\text{raw}}$ is linearly calibrated from `[0.30, 0.75]` into `[0.0, 1.0]`.
4. **7-Predicate Micro-Ontology & Weighted Directed `numpy` PPR**
   - Direct lexical score $f_s$ and semantic score $v_s$ fuse as:
     - Both present: $\min(1.0,\ 0.62 v_s + 0.38 f_s + 0.08)$
     - Semantic only: $0.90 v_s$
     - Keyword only: $0.55 f_s$
   - Typed `relations:` edges (`depends_on`, `implements`, `governs`, `evolves_from`, `supersedes`, `inspires`, `relates_to`) plus legacy `[[wikilinks]]` build a weighted directed graph in pure `numpy`.
   - Top seed cards diffuse activation across 2+ hops via Personalized PageRank (~0.3–1.3 ms CPU), surfacing structurally linked concepts without needing an external graph database.
   - Both direct scoring and PPR expansion enforce the same precomputed `eligible_slugs` filter (`status != abandoned`, `superseded_by` excluded unless `include_archived=true`, and strict `episodes/` scoping under `scope_filter`).
5. **Smooth `volatile` Time-Decay & JIT Epistemic Hints (v3.0)**
   - Every card resolves `(trust, volatility, verified_at, age_days, is_stale, freshness_factor)` via `compute_epistemic_state()` (with 100% backward-compatible defaults for legacy cards).
   - **Freshness factor**:
     - `timeless` (V0) and `evolving` (V1) cards are locked at **`freshness_factor = 1.0`** permanently (vacation-safe: zero decay on personal taste, principles, or active projects).
     - `volatile` (V2) cards decay smoothly by exponential half-life clamped to a gentle floor:
       $$\text{freshness\_factor} = \text{floor} + (1 - \text{floor}) \cdot 0.5^{\,\text{age\_days} / \text{half\_life\_days}}$$
       Defaults: `VOLATILE_HALF_LIFE_DAYS=90`, `VOLATILE_DECAY_FLOOR=0.75` (`0d -> 1.00x`, `30d -> ~0.95x`, `90d -> 0.875x`, `365d -> ~0.765x`, asymptotic floor `0.75x`).
   - Direct and PPR scores are multiplied by `freshness_factor`, so newer conclusions on the same topic naturally outrank older volatile notes while dormant notes stay discoverable.
   - When a recalled card is an aged `volatile` observation (`age_days > VOLATILE_STALE_DAYS`, default `60`) or `external_untrusted` (`T1`), `formatted_hint` attaches a **Just-In-Time (JIT) verification cue** reminding the active coding agent to check current official docs for specs/API limits or treat older empirical findings as a checklist rather than an absolute veto.

---

## 4. Offline Path: 4-Stage Self-Healing "Dream Worker" (`server/dream_worker.py`)

Raw conversation logs never pollute online recall directly. Instead, an asynchronous worker compiles them into clean Wiki cards with automatic conflict resolution, substantive timestamp refresh, and tiered Quarantine guardrails:

```mermaid
flowchart TD
    Q["inbox/pending/*.json<br/>(Batch up to 30 turns, grouped by session)"] --> S1["Stage 1 · Orientation<br/>Load SCHEMA.md, index.md, and existing card catalog"]
    S1 --> S2["Stage 2 · Triage (LLM Call #1 · DREAM_TRIAGE_MODEL)<br/>Filter noise vs. durable signal;<br/>select existing slugs + planned topics"]
    S2 -- "worth_recording = false" --> ARCH_SKIP["Archive batch (ARCHIVE_RAW_TO_GIT toggle)<br/>Append dream-skip to log.md -> Git RLock Push"]
    S2 -- "worth_recording = true" --> CONF["Conflict Candidate Retrieval<br/>Query local index for up to 3 high-similarity<br/>non-episode cards (total context capped at 10)"]
    CONF --> S3["Stage 3 · Consolidate (LLM Call #2 · DREAM_CONSOLIDATE_MODEL)<br/>Read selected + conflict cards; resolve dates to YYYY-MM-DD;<br/>emit structured upserts, typed relations (incl. supersedes),<br/>and evidence_updated flag under anti-injection delimiters"]
    S3 --> S4["Stage 4 · Guarded Apply (under Git RLock)"]
    S4 --> G1["Guard 1: Safe yaml.safe_dump + category/slug whitelist + redaction"]
    G1 --> G2["Guard 2: Anti-echo-chamber (no auto user_verified/validated)<br/>+ Substantive non-external verified_at auto-refresh"]
    G2 --> G3{"Core File Tiered Routing<br/>(QUARANTINE_CORE_INDEX=true)"}
    G3 -- "wiki/profile/*" --> QUAR_STORE["Stage diff into /data/index/quarantine/<br/>with heuristic injection risk tags"]
    G3 -- "index.md -> evaluate_index_change()" --> GATE{"4-Gate Check:<br/>0 deleted [[slug]] / <=20% lines /<br/>10-160 lines & >=40% len / risk==none"}
    GATE -- "Pass (purely additive safe update)" --> APPLY["Write index.md + normal wiki/ cards"]
    GATE -- "Fail (deletion / large diff / risk)" --> QUAR_STORE
    APPLY --> FINAL["Archive raw (toggleable) -> Update log.md<br/>Incremental ONNX Reindex -> Git Commit & Push"]
    QUAR_STORE --> FINAL
```

### Trigger Conditions (Cost-Aware Off-Peak & Weekend Scheduler)
- **Weekdays (Mon–Fri, Off-Peak Only)**: Strictly blocks automated runs during configured peak windows (`DREAM_PEAK_WINDOWS`, default `09:00-12:00,14:00-18:00` local time) and runs a midnight consolidation sweep at `DREAM_WEEKDAY_HOURS` (default `00:00`), draining up to 3 batches of 30 turns.
- **Weekends (Sat–Sun, All-Day Off-Peak)**: Runs at higher frequency—automatically triggering whenever `pending >= 6` (after a `90`-minute cooldown) or periodically every `120` minutes while pending items exist, plus a midnight sweep.
- **Manual / On-Demand**: `POST /dream/trigger` (supports `?dry_run=true`) or via the MCP tool `memory_dream` (always runs immediately regardless of time window).

### Atomicity, Concurrency & Failure Safety
- All Git mutations (`/cards`, `/cards/{slug}/verify`, `/reindex?pull=true`, Dream Worker, `/quarantine/*/approve`) serialize through a unified `threading.RLock`, eliminating `.git/index.lock` race conditions.
- If the LLM API errors, times out, or produces invalid JSON, **no files are modified and pending inbox items remain untouched** for the next retry.
- Budget-truncated batches archive **only** the turns actually included in the consolidation prompt, leaving remaining turns in `inbox/pending/` for the next cycle.
- Every successful consolidation creates a clean Git commit on `main`, auditable via `git diff` and reversible via `git revert`.

---

## 5. Canonical Wiki Data Model (`personal-memory` Repo)

```text
personal-memory/
├── SCHEMA.md                          # Editorial constitution for Dream Worker & agents (v3.0)
├── index.md                           # L0 Worldview Index (<= 150 lines, ~600-800 tokens)
├── log.md                             # Append-only audit log
├── wiki/                              # L1 Canonical Markdown Cards
│   ├── profile/                       # User preferences, principles, constraints (Quarantine-protected)
│   ├── ideas/                         # Incubating concepts & prototypes
│   ├── concepts/                      # Mental models & cross-domain frameworks
│   ├── projects/                      # Active/graduated projects & infra anchors
│   └── decisions/                     # Technical decisions, trade-offs & lessons learned
├── episodes/                          # L2 Date-stamped high-density session summaries
└── raw/                               # Optional immutable redacted JSONL transcripts (ARCHIVE_RAW_TO_GIT)
```

Standard v3.0 frontmatter on every `wiki/` card (serialized strictly via `yaml.safe_dump`):

```yaml
---
title: Card Title
status: exploring           # idea | exploring | validated | spun-off | active | abandoned
scope: global               # global | incubator | project:<name>
trust: self_conversation    # user_verified (T3) | self_conversation (T2) | external_untrusted (T1)
volatility: evolving        # timeless (V0) | evolving (V1) | volatile (V2)
verified_at: 2026-12-12     # Last human verification or valid empirical observation date
updated: 2026-12-12
valid_from: 2026-06-01
superseded_by: null         # Slug of newer card if deprecated
tags: [concept, agent-architecture]
related: ["[[other-card]]"]
relations:
  - { to: other-card, type: implements }  # depends_on | implements | governs | evolves_from | supersedes | inspires | relates_to
---
```

> Note: `freshness_factor` is computed dynamically at runtime from `volatility` and `verified_at`—it is never written back to Markdown files, keeping Git diffs clean.

---

## 6. HTTP & MCP API Surface

### Optional Bearer Auth Middleware
- When `MEMORY_API_TOKEN` is empty (default for private LAN/Tailnet): all routes allow zero-friction access.
- When `MEMORY_API_TOKEN` is set: all write routes plus `/recall`, `/l0-index`, `/pulse-delta`, `/cards`, `/graph`, `/raw/*`, `/dream/*`, `/connectors/*`, `/quarantine/*`, `/audit/*`, `/reindex`, and `/mcp` enforce constant-time `Authorization: Bearer <token>`, while read-only `GET /health`, `GET /`, and whitelisted `GET /client/*` scripts remain open for probes and onboarding.

### REST Endpoints
- `GET /` — Self-contained zero-CDN **60fps Dark Optical-Glass Knowledge Constellation UI** (`UI_LOCALE=en|zh-CN`, live PPR photon-pulse visualizer, `V2` observation-age rings & `freshness_factor` gauges, `T1` hollow rings, conditional Quarantine review modal, and slide-over Markdown/2-hop inspector).
- `GET /health` — JSON health check (`version: "4.4.0"`, `client_version: "4.4.0"`, `bootstrapped`, `repo_head`, `doc_count`, `edge_count`, `stale_count`, `volatile_*`, `l3_archive_*`, `l25_digests`, `session_digester`, `index_auto_pass_max_ratio`, `default_recall_format`, `recent_pulse_hours`, `auth_enabled`, `embed_status`, `l3_raw_*`, `pending_inbox`, `pending_quarantine`, `dream` & `connectors` status).
- `GET /client/{asset:path}` — Read-only whitelisted client distribution (`mem_hook.py`, `setup.py`, `install.sh`, `install.ps1`, `pi/memory-hub.ts`) with `X-DreamWiki-Client-Version` header and strict path-traversal rejection (`404`).
- `GET /l0-index` — Cached `index.md` text plus `client_version`; optional `?workspace=<path>` adds `[current]` soft focus without hiding cross-project cards; optional `?include_recent=true&recent_hours=72` appends upgraded 72h pulse and `recent_pulse_cursor`.
- `GET /pulse-delta` — Returns a 1-line `[Pulse Delta]` summary and updated `pulse_cursor` for cross-room activity newer than `?since=<cursor>` (excluding `exclude_session_id`).
- `POST /recall` — Matrix-vectorized hybrid + PPR + smooth `volatile` decay recall with Quiet Gate, Clean-Room pure-L1 default in `pointer` mode (`RECALL_L1_MIN_CAL_VEC=0.55`, `RECALL_WEAK_HINT_ENABLED=false`, `RECALL_CLAUSE_MAX_COUNT=0`, `RECALL_POINTER_INCLUDE_RAW=never`, all env-reversible), `exclude_session_id`, `exclude_slugs`, `exclude_raw_refs`, optional `pulse_since`, `recall_format` (`pointer` | `excerpt`), `freshness_factor`, and JIT `formatted_hint`.
- `POST /raw/search` — Explicit full-power L3 cold-tier raw transcript search (supports `date_from`, `date_to`, `workspace`, `tier`; never excludes current session by default).
- `POST /ingest` — Redacted, 30s-deduplicated enqueue into `inbox/pending/` (`202 Accepted`) + debounced L2.5 `SessionDigester` with 3 objective buoys (`outcome`, `has_spark`, `artifact_refs`).
- `GET /graph` — Full node/edge constellation graph snapshot including `trust`, `volatility`, `age_days`, `is_stale`, `freshness_factor`, and typed predicates.
- `GET /cards/{slug}` & `POST /cards` — Direct read or safe-YAML upsert of a wiki card (supports optional `l0_summary` triggering deterministic `compile_l0_index()`).
- `POST /cards/{slug}/verify` — Optional 1-click verify: refreshes `verified_at` to today, upgrades `trust: user_verified`, and clears any open stale flag.
- `POST /cards/{slug}/flag-stale` — Records explicit negative feedback flagging an outdated/superseded card for Deep Dream Surgeon audit.
- `GET /audit/stale` — Lists `volatile` cards exceeding `VOLATILE_STALE_DAYS` (default `60`) or `DECISION_VOLATILE_STALE_DAYS` (default `21` for `decisions`/toolchain cards).
- `GET /audit/sparks` — Read-only listing of recent `has_spark=true` and `outcome=corrected` sidecar buoys for Deep Dream REM fusion.
- `GET /audit/health` — Runs the zero-LLM quantile-adaptive full-brain X-Ray (`server/health_xray.py`): P98 unlinked cosine duplicates, linked recency skew (`<=7d` vs stale `>=14d`), `flagged_stale_cards`, IQR/P90 bloated L1 cards, orphan/cold cards, L0 drift/line budget, section audit bundles, and the **dual-channel** Deep Dream trigger gate (Semantic Metabolism + Structural Emergency).
- `GET /audit/telemetry?days=7` — Zero-privacy SQLite recall tier shares (L1/L2/L3), card CTR (`card_usage_stats`), autonomous `direct_read_share`, and P50/P95 recall latency (`recall_events`).
- `POST /audit/baseline` — Exports (and optionally saves) an immutable, zero-privacy `dreamwiki.brain_baseline.v1` snapshot for 7-day cycle comparisons.
- `POST /audit/surgeon-watermark` — Records the latest merged Deep Dream surgeon timestamp and base commit SHA used by the dual-channel trigger gate.
- `GET /quarantine`, `POST /quarantine/{id}/approve`, `POST /quarantine/{id}/reject` — Inspect, approve (writing to repo + incremental reindex + Git push), or discard staged external clips and high-impact diff proposals.
- `POST /connectors/clip` — SSRF-hardened (http/https only, DNS IP validation across every redirect hop, 2 MB body cap) Web/Text Quick-Clip routed directly into Quarantine.
- `POST /connectors/gitea/sync` — Incremental Gitea repository metadata sync into inbox.
- `POST /reindex?pull=true|false&full=true|false` — Optional `git pull --ff-only` + incremental (default) or forced full (`full=true`) index/embedding rebuild.
- `GET /dream/status`, `POST /dream/test-llm`, `POST /dream/trigger?dry_run=true|false`.

### Native Streamable HTTP MCP Endpoint (`POST /mcp`)
Implements MCP JSON-RPC 2.0 (`2025-03-26` Streamable HTTP transport) exposing **13 tools**:
1. `memory_index` — Read L0 `index.md`.
2. `memory_search` — Hybrid semantic + keyword + weighted directed `numpy` PPR search (`force=true`, bypasses Quiet Gate, includes JIT epistemic hints).
3. `memory_search_raw` — Explicit L3 cold-tier raw transcript search by query, date range, workspace, or tier (retains current session for post-compaction detail recovery).
4. `memory_read` — Read full card Markdown, `trust`/`volatility`/`freshness_factor` state, typed relations, and backlinks (accepts either `target` or `slug` alias).
5. `memory_graph` — Inspect a card's typed relations & 2-hop PPR neighborhood, or fetch full graph stats.
6. `memory_write` — Create/update a card (safe YAML, optional `relations` & epistemic metadata), append `log.md`, incrementally refresh embeddings, and commit/push to Git.
7. `memory_dream` — Check status, test LLM connectivity, run a `dry_run` preview, trigger consolidation, or run `gitea_sync`.
8. `memory_clip` — Clip an SSRF-guarded URL or raw note into Quarantine (never auto-merged into `wiki/`).
9. `memory_quarantine` — List, approve, or reject pending Quarantine items.
10. `memory_verify_card` — Refresh `verified_at` to today and upgrade `trust: user_verified` without altering card body or `relations:`.
11. `memory_audit_stale` — List aged `volatile` cards exceeding `VOLATILE_STALE_DAYS` with live `freshness_factor`.
12. `memory_audit_health` — Run the 0-LLM quantile-adaptive brain X-Ray (including linked recency skew & flagged stale cards) and inspect the dual-channel Deep Dream trigger gate.
13. `memory_flag_stale` — Record negative feedback flagging an outdated or superseded card directly into the X-Ray queue for Deep Dream Surgeon audit.

---

## 7. v4.2 Two-Layer Metabolism & Decoupled Clean-Room Deep Dream Surgeon

In `v4.2`, long-term knowledge hygiene is strictly split into **Eyes** (zero-LLM server diagnostics + telemetry) and **Hands** (an optional, decoupled Clean-Room Docker surgeon capability):

1. **Daily Metabolism Prevention (Server-Side, 0 Extra LLM)**:
   - Same-day Dream batches merge into a single `episodes/YYYY-MM-DD-daily.md` (`DREAM_DAILY_EPISODE_MERGE=true`) and automatically link touched L1 cards so no orphan episodes are created.
   - Stage 3 emits per-card `change_reason` / `supersedes_reason` written directly into the multi-line Git commit body and `log.md`.
   - Automatic `/recall` applies smooth recency decay (`L3_ARCHIVE_HALF_LIFE_DAYS=30`, floor `0.55`) strictly to historical `raw_archive` turns (leaving `raw_pending` and explicit `memory_search_raw` undecayed at `1.0x`), while `pointer` mode reserves at least one slot for qualifying L1 cards.
2. **0-LLM Quantile X-Ray & Triple-AND Gate (`server/health_xray.py`)**:
   - Uses existing card embeddings and SQLite `card_usage_stats` / `recall_events` telemetry with self-calibrating quantiles (P98 cosine tail, median + 2×IQR length fence) instead of hardcoded thresholds or custom-trained ML models.
   - Triggers Deep Dream ONLY when all three conditions hold: `cooldown >= 3d` AND `touched L1 cards >= 8` AND `actionable findings >= 1`.
3. **Decoupled Clean-Room Surgeon (`surgeon/`) & 3 Verification Gates**:
   - Runs an external strong agent (default `AgyClaudeDriver` targeting idle `Claude Opus 5.5` quota, pluggable to `pi` or `codex`) inside a hook-free container (`AGY_DISABLE_HOST_HOOKS=1`, `validate_clean_room_mounts`) equipped with read-only `dreamwiki-ro` and `surgeon/skills/deep-dream/SKILL.md`.
   - Commits ONLY to an isolated `deep-dream/YYYY-MM-DD` branch alongside `gc-manifest.json`, gated before human review by **Gate 1** (structure, `<=15%` blast cap, `wiki/profile/*` lock, hard-fact anchor conservation) and **Gate 2** (shadow dual-index A/B `/recall` regression diff on sanitized real 7-day queries), followed by **Gate 3** (`client/audit_brain_cycle.py`) after 7 days in production.

---

## 8. v4.3–v4.4 Clean-Room Recall, Raw-SSOT Buoys, Live L0 & REM Deep Dream

1. **Matrix Vectorized Recall & Clean-Room Mid-Turn Gate (v4.4)**:
   - `MemoryIndex` caches contiguous `float32` matrices for L3 (`raw_vecs`) and L2.5 (`l25_vecs`), replacing Python dot-product loops with one BLAS `Q @ R.T` call (`<25ms` on 4K+ vectors).
   - Default `pointer` recall narrows to high-confidence pure L1 (`RECALL_L1_MIN_CAL_VEC=0.55`, `RECALL_WEAK_HINT_ENABLED=false`, `RECALL_CLAUSE_MAX_COUNT=0`, `RECALL_POINTER_INCLUDE_RAW=never`, all env-reversible), preserving PPR 1-hop (`inspires`/`governs`) and full `memory_search_raw` forensic drill-down.
   - Client hooks (`mem_hook.py` & `pi/memory-hub.ts`) separate connect vs. read timeouts (zero replay on slow `POST /recall`), default cross-room `pulse_since` off, and support workspace opt-out (`disabled_workspaces`, `.dreamwiki-ignore`, `DREAMWIKI_HOOK_SILENT=1`).
2. **Sidecar 3 Objective Buoys (`server/session_digester.py`) & Dream Guardrails**:
   - Hardened `SessionDigester` (`DIGEST_MAX_TOKENS=512`, `DIGEST_MAX_CHARS=72`, structured stderr error logging) emits 3 objective post-hoc buoys (`outcome`, `has_spark`, `artifact_refs`) into SQLite `session_digests` while keeping raw transcripts as the sole SSOT.
   - Nightly `DreamWorker` consumes `outcome=routine` to prevent unverified `validated` promotion and feeds `outcome=corrected` `rejected_hint` into conflict candidate retrieval.
3. **Deterministic Live L0 Compiler & Workspace Soft-Focus**:
   - L1 cards support `l0_summary` frontmatter; `compile_l0_index()` deterministically refreshes `index.md` in-place, retires `superseded_by` cards, and updates the declared card count.
   - `GET /l0-index?workspace=<path>` marks matching cards with `[current]` while keeping 100% of cross-project cards visible.
4. **Dual-Channel X-Ray & Unlocked Opus REM Deep Dream (`server/health_xray.py`, `surgeon/`)**:
   - Rewrites trigger gating into **Semantic Metabolism** (`>=3d` & `>=8` touched L1 OR flagged/corrected feedback) + **Structural Emergency** (including `stale_volatile_cards` & `linked_recency_skew` pairs), shortens `decisions`/toolchain `volatile` expiry to 21 days, and adds `memory_flag_stale`.
   - `surgeon/` (`dreamwiki-ro sparks`, `SKILL.md`, `verify_gates.py`) supports Opus 5.5 High dual-mission cycles: anti-poisoning metabolism + controlled REM cross-domain sparks (`<=3` new `inspires` edges per cycle, enforced by Gate 1).
5. **Turnkey Packaging, Safe Bootstrap & Client Drift Guard (v4.3.1+)**:
   - Unified root-context `server/Dockerfile`, triple-guarded empty-repo `wiki-template/` bootstrap (`ensure_bootstrap_repo`), whitelisted `GET /client/*` distribution, zero-extra-RTT 24h client drift warning, and physically isolated Clean-Room E2E (`tests/e2e/`) — see [07 · Dual-Channel CI/CD & Clean-Room E2E](07-ci-and-cleanroom-e2e.md).
