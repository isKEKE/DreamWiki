# 02 · Technical Architecture & System Diagrams

## 1. End-to-End Topology

The architecture intentionally separates **stateless workstations** (Windows / macOS / Linux / WSL) from a **single always-on Memory Hub container** hosted on a lightweight home NAS or VPS.

- **Why keep the search engine & Dream Worker on a 24x7 NAS/VPS?**
  - Embedding models stay warm in RAM, avoiding multi-second cold starts on every hook invocation (~6–15 ms steady-state server latency).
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
        GW["HTTPS Reverse Proxy + Private DNS / Tailscale<br/>LAN + Tailnet ACL, No Extra Gateway Auth"]
    end

    subgraph HUB["Memory Hub Container (Single Python 3.12 Docker Service)"]
        direction TB
        HTTP["FastAPI Server (:8788)<br/>/ · /health · /l0-index · /recall · /ingest · /mcp"]
        RET["Hybrid Recall Engine<br/>Bilingual FTS5 + Section ONNX + 1-Hop Graph"]
        INBOX["Redacted Inbox Queue<br/>inbox/pending/*.json -> inbox/archive/"]
        DREAM["Dream Worker + Scheduler<br/>Daily 03:00 / Queue>=20 / Manual"]
        REPO["Local Git Clone<br/>index.md · wiki/ · episodes/ · raw/"]

        HTTP <--> RET
        HTTP --> INBOX
        HTTP <--> REPO
        INBOX --> DREAM
        DREAM <--> REPO
        DREAM --> RET
    end

    subgraph EXTERNAL["Backing Services"]
        GIT["Self-Hosted Git (Gitea / GitHub)<br/>Private Repo: personal-memory<br/>Scoped Writable Deploy Key"]
        LLM["OpenAI-Compatible Dream LLM<br/>(DeepSeek Flash / Cloud / Local GPU)"]
    end

    HOOK -- "HTTP JSON (<800ms timeout)" --> GW
    PI -- "HTTP JSON + MCP" --> GW
    AGY -. "Streamable HTTP MCP (/mcp)" .-> GW
    CDX -. "Streamable HTTP MCP (/mcp)" .-> GW
    GW --> HTTP
    REPO <-- "SSH Push/Pull" --> GIT
    DREAM -- "2-Stage JSON Consolidation" --> LLM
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
    participant S as Memory Hub (:8788)

    Note over H,S: Session Initialization
    H->>A: SessionStart / session_start
    A->>S: GET /l0-index (timeout 600ms)
    S-->>A: Compact index.md (~500-800 tokens)
    A-->>H: Inject L0 Worldview Index

    Note over U,S: Active Turn (Implicit Associative Recall)
    U->>H: "Explain always-on agents"
    H->>A: PreInvocation / UserPromptSubmit / before_agent_start
    A->>A: Deduplicate same-turn prompt hash (AGY multi-tool guard)
    A->>S: POST /recall {query, top_k=3, min_score=0.52}
    S->>S: Quiet Gate -> FTS5 + Section ONNX + 1-Hop Graph (~6-15ms)
    S-->>A: Top-K Soft Hints (formatted_hint)
    A-->>H: Inject hidden systemMessage / append systemPrompt

    opt Agent wants full card or explicit write (Pull Channel)
        H->>S: POST /mcp (memory_read / memory_search / memory_graph / memory_write)
        S-->>H: Full Markdown card + backlinks / Git commit confirmation
    end

    H-->>U: Personalized response anchored in user's own concepts

    Note over H,S: Turn Teardown (Zero-Friction Capture)
    H->>A: Stop / agent_settled
    A->>S: POST /ingest {harness, session_id, workspace, user_input, assistant_output}
    S->>S: Regex credential redaction + 30s dedup -> inbox/pending/*.json
    S-->>A: 202 Accepted
```

### Cross-Harness Event Mapping

All harnesses converge onto the same server contract through minimal formatting shims:

| Unified Action | Antigravity (AGY) | Pi Agents | Codex CLI |
| :--- | :--- | :--- | :--- |
| **Inject L0 Worldview** | `SessionStart` (`injectSteps[].systemMessage`) | `session_start` cache + `before_agent_start` (`systemPrompt`) | `SessionStart` (`hookSpecificOutput.additionalContext`) |
| **Pre-Prompt Soft Recall** | `PreInvocation` (`lastUserInput`, hashed per-turn dedup) | `before_agent_start` (`event.prompt`) | `UserPromptSubmit` (`prompt`) |
| **Async Capture to Inbox** | `Stop` (`transcriptPath` tail extraction) | `agent_end` + `agent_settled` | `Stop` (`transcript_path` / `last_assistant_message`) |
| **On-Demand Tools** | Streamable HTTP MCP (`~/.gemini/config/mcp_config.json`) | Streamable HTTP MCP (`~/.pi/agent/mcp.json`) | Streamable HTTP MCP (`~/.codex/config.toml`) |

---

## 3. Hybrid Recall Engine Internals (`server/indexer.py`)

Running on a modest 4-core CPU without a GPU requires careful algorithmic choices so that **bilingual (English + Chinese) cross-concept association** stays under ~15 ms while remaining accurate.

### Three-Signal Fusion Pipeline

1. **Quiet Gate (Pre-Filter)**
   - Immediately short-circuits (`skipped: true`, ~0.1 ms) when a prompt is:
     - Shorter than 4 characters;
     - An exact chitchat/acknowledgement phrase (`ok`, `thanks`, `continue`, or short CJK equivalents);
     - A single-line shell command (`git ...`, `docker ...`, `ssh ...`, etc.);
     - A multi-line error stack trace.
2. **Bilingual FTS5 Keyword Search**
   - SQLite FTS5's default `unicode61` tokenizer splits English words well but treats continuous CJK strings as single opaque tokens.
   - `tokenize_bilingual()` emits lowercase ASCII tokens (plus hyphen sub-tokens) **and** CJK 2-grams + 3-grams, weighted across `title` (4.0), `tags` (2.5), and `body` (1.0).
3. **Section-Chunked Multilingual ONNX Embeddings**
   - Model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-dim, ~220 MB, via `fastembed` / ONNX Runtime CPU).
   - **Why Section Chunking?** Early testing showed that collapsing a multi-section card (e.g., a preferences card covering both *AI agent philosophy* and *LAN authentication policy*) into one document vector diluted sub-topic similarity. Splitting each card at `## ` H2 headings (plus a title+tags+snippet lead chunk) and taking **max-pooling** across chunks preserves sharp recall for every sub-topic with negligible memory overhead.
   - Cosine similarity $v_{\text{raw}}$ is linearly calibrated from `[0.30, 0.75]` into `[0.0, 1.0]`.
4. **Score Fusion & 1-Hop Wikilink Diffusion**
   - Keyword score $f_s$ and semantic score $v_s$ combine as:
     - Both present: $\min(1.0,\ 0.62 v_s + 0.38 f_s + 0.08)$
     - Semantic only: $0.90 v_s$
     - Keyword only: $0.55 f_s$
   - For the top 2 seed cards scoring $\ge \max(\text{min\_score}, 0.55)$, inbound and outbound `[[wikilinks]]` neighbors receive a bounded 1-hop boost (`0.50 * seed_score` floor or `+0.06` synergy), surfacing linked concepts (e.g., `always-on-agents` -> `[[persona-agent]]`, `[[pipe-agents]]`).
   - Cards marked `status: abandoned` or with a non-null `superseded_by` are excluded by default unless `include_archived=true`.

---

## 4. Offline Path: 4-Stage "Dream Worker" Pipeline (`server/dream_worker.py`)

Inspired by Anthropic's Auto-Dream and Letta's Sleep-Time Compute, raw conversation logs never pollute online recall directly. Instead, an asynchronous worker compiles them into clean Wiki cards:

```mermaid
flowchart TD
    Q["inbox/pending/*.json<br/>(Batch up to 30 turns, grouped by session)"] --> S1["Stage 1 · Orientation<br/>Load SCHEMA.md, index.md, and existing card catalog"]
    S1 --> S2["Stage 2 · Triage (LLM Call #1)<br/>Filter noise vs. durable signal;<br/>select up to 8 existing card slugs to load"]
    S2 -- "worth_recording = false" --> ARCH_SKIP["Archive batch to raw/YYYY-MM/<br/>Append dream-skip to log.md -> Git Push"]
    S2 -- "worth_recording = true" --> S3["Stage 3 · Consolidate (LLM Call #2)<br/>Read full text of selected existing cards;<br/>merge new insights, resolve dates to YYYY-MM-DD,<br/>emit structured JSON upsert plan"]
    S3 --> S4["Stage 4 · Guarded Apply"]
    S4 --> G1["Guard 1: Category & slug whitelist (no deletions)"]
    G1 --> G2["Guard 2: Preserve existing valid_from + redact secrets"]
    G2 --> G3["Guard 3: index.md line & shrinkage guard (10-160 lines, >=40% size)"]
    G3 --> G4["Archive raw JSONL -> Update log.md -> Rebuild Index -> Git Commit & Push"]
```

### Trigger Conditions (Cost-Aware Off-Peak & Weekend Scheduler)
- **Weekdays (Mon–Fri, Off-Peak Only)**: Strictly blocks automated runs during configured peak windows (`DREAM_PEAK_WINDOWS`, default `09:00-12:00,14:00-18:00` local time) and runs a midnight consolidation sweep at `DREAM_WEEKDAY_HOURS` (default `00:00`), draining up to 3 batches of 30 turns.
- **Weekends (Sat–Sun, All-Day Off-Peak)**: Runs at higher frequency—automatically triggering whenever `pending >= 6` (after a `90`-minute cooldown) or periodically every `120` minutes while pending items exist, plus a midnight sweep.
- **Manual / On-Demand**: `POST /dream/trigger` (supports `?dry_run=true`) or via the MCP tool `memory_dream` (always runs immediately regardless of time window).

### Atomicity & Failure Safety
- If the LLM API errors, times out, or produces invalid JSON, **no files are modified and pending inbox items remain untouched** for the next retry.
- Every successful consolidation creates a clean Git commit on `main`, so you can inspect `git diff` or `git revert` any morning.

---

## 5. Canonical Wiki Data Model (`personal-memory` Repo)

```text
personal-memory/
├── SCHEMA.md                          # Editorial constitution for Dream Worker & agents
├── index.md                           # L0 Worldview Index (<= 150 lines, ~600 tokens)
├── log.md                             # Append-only audit log
├── wiki/                              # L1 Canonical Markdown Cards
│   ├── profile/                       # User preferences, principles, constraints
│   ├── ideas/                         # Incubating concepts & prototypes
│   ├── concepts/                      # Mental models & cross-domain frameworks
│   ├── projects/                      # Active/graduated projects & infra anchors
│   └── decisions/                     # Technical decisions & lessons learned
├── episodes/                          # L2 Date-stamped high-density session summaries
└── raw/                               # Immutable archived JSONL transcripts (YYYY-MM/)
```

Standard bi-temporal frontmatter on every `wiki/` card:

```yaml
---
title: Card Title
status: exploring          # idea | exploring | validated | spun-off | active | abandoned
scope: global              # global | incubator | project:<name>
updated: 2026-12-06
valid_from: 2026-06-01
superseded_by: null        # Slug of newer card if deprecated
tags: [concept, agent-architecture]
related: ["[[other-card]]"]
---
```

---

## 6. HTTP & MCP API Surface

### REST Endpoints
- `GET /` — Lightweight read-only HTML status dashboard (card count, embedder health, inbox counts, last dream run, table of all cards).
- `GET /health` — JSON health check (`repo_head`, `doc_count`, `embed_status`, `pending_inbox`, `dream` config).
- `GET /l0-index` — Cached `index.md` text (auto-reloads on file mtime change).
- `POST /recall` — Hybrid recall with Quiet Gate and formatted soft hints.
- `POST /ingest` — Redacted, 30s-deduplicated enqueue into `inbox/pending/` (`202 Accepted`).
- `POST /reindex?pull=true|false` — Optional `git pull --ff-only` + full index/embedding rebuild.
- `GET /cards/{slug}` & `POST /cards` — Direct read or upsert of a wiki card.
- `GET /dream/status`, `POST /dream/test-llm`, `POST /dream/trigger?dry_run=true|false`.

### Native Streamable HTTP MCP Endpoint (`POST /mcp`)
Implements MCP JSON-RPC 2.0 (`2025-03-26` Streamable HTTP transport) exposing 6 tools:
1. `memory_index` — Read L0 `index.md`.
2. `memory_search` — Hybrid semantic + keyword + 1-hop graph search (`force=true`, bypasses Quiet Gate).
3. `memory_read` — Read full card Markdown plus inbound/outbound wikilinks.
4. `memory_graph` — Inspect a card's neighborhood or list the entire link graph.
5. `memory_write` — Create/update a card, append `log.md`, rebuild index, and commit/push to Git.
6. `memory_dream` — Check status, test LLM connectivity, run a `dry_run` preview, or trigger consolidation.
