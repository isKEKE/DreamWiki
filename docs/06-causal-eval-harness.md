# 06 · Causal Capability Regression & Reverse-Audit Harness

DreamWiki includes a standalone, zero-dependency-added causal evaluation subsystem under [`eval/`](../eval/) designed to test **memory capability across simulated months**, compare governance changes objectively, and let an independent engineer or fresh AI agent **reverse-audit** every reported metric back to raw Git diffs and sanitized LLM payloads.

---

## 1. Why Capability Regression (Instead of Unit Tests or Leaderboard Chasing)?

Standard unit tests (`server/tests/`) remain essential for locking down deterministic engineering invariants (safe YAML round-trips, SSRF blocking, Bearer auth, single-step decay formulas, and Quarantine rules). However, unit tests alone cannot tell you whether a change to Dream prompts, retrieval weights, or epistemic governance actually improves long-term memory behavior without introducing silent regressions.

At the same time, chasing generic public QA leaderboards misses the real failure modes of a personal memory hub:

- **Time Compression ("Virtual Wind Tunnel")**: Real epistemic pathologies—`volatile` observation staleness, 180-day vacation gaps, and multi-week structural drift across 20 consolidation cycles—take months to surface in production. The harness injects deterministic virtual dates (`as_of_date`) so months of memory evolution execute in seconds (offline mock) or minutes (live LLM).
- **Positive + Negative Guardrail Pairing**: Every governance feature is evaluated alongside an explicit anti-overcorrection guardrail. Detecting an explicit architecture switch (`01_explicit_supersede`) only counts if coexisting project stacks never suffer false supersedes (`02_coexist_no_false_supersede`); decaying stale `volatile` SDK limits (`03_stale_volatile_jit`) only counts if 180 days of silence never erodes `timeless` principles or `evolving` project cards (`04_vacation_retention`).
- **Zero Personal Data Contamination**: Evaluation runs never read, copy, or mutate your production `personal-memory` Git repository, local harness configs, or personal notes. Every built-in scenario uses an open, fully fictional persona (**Alex**, an indie backend engineer working on `aurora-search`, `nebula-api`, and `tiny-notes`).
- **Zero New Third-Party Dependencies**: Built strictly on the Python standard library plus DreamWiki's existing server dependencies (`httpx`, `PyYAML`, `numpy`, and optional `fastembed`).

---

## 2. Architecture

The harness treats DreamWiki's production core as an instrumentable engine while keeping default production behavior 100% unchanged.

```mermaid
flowchart LR
    subgraph CFG["Input & Orthogonal Profiles"]
        SCEN["7 Open L2 Timeline Scenarios<br/>Positive Capabilities + Negative Guardrails"]
        PROF["Orthogonal Profile Matrix<br/>EngineProfile x ModelProfile"]
    end

    subgraph BOX["Physically Isolated Sandbox Wind Tunnel"]
        RUN["Timeline Runner & Orchestrator<br/>Virtual Clock & Frozen Brain Replay"]
        ENG["DreamWiki Core Engine<br/>MemoryIndex & DreamWorker Hooks"]
        PROV["Pluggable Model Providers<br/>OpenAICompatProvider / ScriptedMockProvider"]
        SGIT[("Sandbox Local Git Repo<br/>Zero Remotes · Commit per Mutation")]
    end

    subgraph AUD["Causal Evidence & 4-Layer Reverse Audit"]
        PACK[("Immutable Evidence Pack<br/>manifest · trace DAG · redacted blobs")]
        REP["Deterministic Report & Diff<br/>Zero-Floating-Number Metrics + 5 Buckets"]
        REV["4-Layer Reverse Auditor<br/>L1 Accounting · L2 Isolation/Clock · L3 Trace · L4 Verdict"]
    end

    SCEN -->|"Virtual-date events"| RUN
    PROF -->|"Governance toggles & 4 model slots"| RUN
    RUN -->|"as_of_date & overrides"| ENG
    ENG -->|"Structured triage / consolidate / answer"| PROV
    ENG -->|"Local-only git commit"| SGIT
    ENG -->|"E1-E6 events & sanitized blobs"| PACK
    PACK -->|"Mechanical aggregation"| REP
    REP -->|"Metrics & causal coordinates"| REV
    PACK -->|"Bottom-up blob & git diff verification"| REV
```

### 2.1 Minimal, Non-Breaking Server Hooks

To avoid brittle runtime monkeypatching while preserving 100% backwards compatibility on production routes and existing tests:

- **`server/indexer.py`**: `MemoryIndex.recall`, `get_card`, `get_stale_cards`, and `get_graph` accept an optional `as_of_date` plus read-side ablation flags (`apply_freshness_decay`, `filter_superseded`, `include_jit_hints`), all defaulting to production v3.0 behavior (`as_of_date=None`, governance enabled).
- **`server/dream_worker.py`**: `DreamWorker` accepts instance-scoped `cfg_overrides` (never mutating global `os.environ`)—including an optional `batch_char_budget` override defaulting to the unchanged production value `26000`—a read-only `llm_observer` callback capturing raw stage prompts/responses/usage/latency, and `run_dream(as_of_date=...)` returning structured `gate_decisions`.

### 2.2 Physical Isolation (`IsolatedSandbox`)

Every run allocates a fresh directory under `eval/runs/<run_id>/` via `IsolatedSandbox` and `init_clean_wiki_repo`:

- **Clean `SCHEMA.md`-Only Brain**: Copies only `SCHEMA.md` and creates an empty skeleton (`wiki/{profile,ideas,concepts,projects,decisions}`, `episodes/`, starter `index.md`, and empty `log.md`). Zero template example cards are seeded.
- **Zero Git Remotes**: Initializes a local-only Git repository (`sandboxes/<scenario_id>/sandbox_wiki/` per scenario in `EvalRunner`, or `sandbox_wiki/` when invoking `IsolatedSandbox` directly) with `core.quotepath=false`, `core.autocrlf=false`, and zero configured remotes. Every seed and Dream mutation produces an immutable local commit via a local-only `git_sync_fn`.
- **Auditable Isolation Proof**: Writes a structured `isolation_proof` block into `manifest.json` (`inside_run_dir`, `has_zero_remotes`, `initial_wiki_card_count: 0`, `uses_host_memory_repo: false`, `uses_host_gemini_config: false`).
- **Dual Embedding Modes**: Runs fast offline regression tests with `DeterministicEmbedder` (zero model download, sub-10s full-suite runs) or switches to real multilingual ONNX embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) for live experiments.

### 2.3 Virtual Clock (`as_of_date`)

Scenario steps carry explicit ISO virtual dates (`YYYY-MM-DD`). Both consolidation (`DreamWorker.run_dream`) and retrieval (`MemoryIndex.recall` / `get_card` / `get_stale_cards` / `get_graph`) compute observation ages, `freshness_factor`, `verified_at` refreshes, and JIT staleness warnings strictly against `as_of_date` without sleeping or mutating OS time.

### 2.4 Orthogonal `EngineProfile` x `ModelProfile`

Architecture governance and LLM backends are decoupled along two orthogonal axes in [`eval/profiles.py`](../eval/profiles.py):

#### Strategy Axis (`EngineProfile`)

| Built-In Profile | Baseline Role | Engine Mode | Governance & Retrieval Behavior |
| :--- | :--- | :--- | :--- |
| `naive_rag` | `B0` | `naive_rag` | Same-base FTS5 + vector chunk retrieval; all governance switches and PPR disabled |
| `v2_no_gov` | `B1` | `dreamwiki` | DreamWiki + PPR enabled; conflict retrieval, `superseded_by` filter, `volatile` decay, JIT hints, Quarantine, anti-echo-chamber, and `verified_at` auto-refresh all disabled |
| `v3_full` | `B2` | `dreamwiki` | Full v3.0 self-healing epistemic governance (`VOLATILE_STALE_DAYS=60`, `VOLATILE_HALF_LIFE_DAYS=90`, `VOLATILE_DECAY_FLOOR=0.75`, `INDEX_AUTO_PASS_MAX_CHANGE_RATIO=0.20`, PPR enabled) |

Custom YAML/JSON engine profiles can inherit any built-in via `extends: v3_full` and flip a single flag for clean single-variable ablations, or set an optional `dream_batch_char_budget` override (default `null`, leaving production's `26000`-character batch cap untouched).

#### Model Axis (`ModelProfile`)

Every `ModelProfile` defines four independent slots (`dream_triage`, `dream_consolidate`, `consumer`, and optional `judge`) backed by `mock`, `openai_compat`, or `docker_agy` providers. Raw `api_key` literals are rejected by validation; slots reference credentials and optional per-slot proxies solely via environment variable names (`api_key_env`, `api_proxy_env`):

| Built-In Profile | Provider | Triage / Consumer | Consolidate | Judge | API Key / Proxy Env Vars |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `offline_mock` | `mock` | `mock-triage-v1` / `mock-consumer-v1` | `mock-consolidate-v1` | `mock-judge-v1` | None (offline, zero cost) |
| `gemini_ultra_credit` | `openai_compat` | `gemini-2.5-flash` | `gemini-2.5-pro` | Optional (`null`) | `GEMINI_API_KEY` (fallback: `DREAM_API_KEY`) |
| `gemini4_low_effort` | `openai_compat` | `gemini-4-hydrogen` | `gemini-4-neon` (`reasoning_effort=low`) | Optional (`null`) | `EVAL_GOOGLE_KEY\|GEMINI_API_KEY` |
| `deepseek_flash` | `openai_compat` | `deepseek-chat` | `deepseek-chat` | Optional (`null`) | `DEEPSEEK_API_KEY` |
| `deepseek_v41_flash` | `openai_compat` | `deepseek-v4.1-flash` | `deepseek-v4.1-flash` | Optional (`null`) | `DEEPSEEK_API_KEY\|EVAL_DEEPSEEK_KEY` |
| `qwen4_max` | `openai_compat` | `qwen-plus` | `qwen-max` | Optional (`null`) | `QWEN_API_KEY` |
| `gpt_consumer_judge` | `openai_compat` | `gpt-4.1-mini` | `gpt-4.1` | `gpt-4.1` | `OPENAI_API_KEY` |
| `claude55_oaipro` | `openai_compat` | `claude-haiku-5-5` / `claude-sonnet-5-5` | `claude-sonnet-5-5` | Optional (`null`) | Key: `EVAL_OAIPRO_KEY\|OAIPRO_API_KEY`; Proxy: `EVAL_OAIPRO_PROXY\|HTTPS_PROXY\|HTTP_PROXY` |

`OpenAICompatProvider` (`eval/providers.py`) uses pure `httpx` HTTP calls, supports per-slot proxy resolution (`api_proxy` or `api_proxy_env`), and automatically retries without optional parameters (such as `reasoning_effort`) if an OpenAI-compatible upstream rejects them. For headless coding-agent consumption inside an ephemeral container, slots can also select `provider: docker_agy` (see [Section 7.4](#74-docker-isolated-agy--p-consumer-probe)).

### 2.5 Frozen Brain Replay (`FrozenBrainView`)

Because every Dream cycle commits its exact Markdown state to `sandbox_wiki/`, any historical run can be replayed from a recorded `repo_commit_sha` using `FrozenBrainView`:

- Extracts the target commit read-only via `git archive` into an isolated replay workspace (`frozen_wiki/`) and rebuilds only the disposable search index.
- Replays **only `E4_RECALL` -> `E5_CONSUMER` -> `E6_VERDICT`**, executing **zero Dream LLM calls**.
- Ideal for calibrating recall thresholds, toggling read-side decay/JIT flags, or comparing multiple consumer/judge models on an identical consolidated brain at near-zero cost.

---

## 3. The 7 Open L2 Timeline Scenarios & 5-Stage Failure Buckets

All 7 scenarios live in [`eval/scenarios/`](../eval/scenarios/) as plain YAML timelines. Roughly 70% of verification signal comes from **deterministic whitebox assertions** (on-disk YAML/Markdown state, `superseded_by` precision, Quarantine isolation, `verified_at` integrity, Top-K recall ranking, pollution rate, JIT warning flags, and structural entropy scans), complemented by consumer-answer evaluation (deterministic rules or optional heterogeneous Judge).

### 3.1 Built-In L2 Scenarios

| Scenario ID | Category / Pairing | Simulated Timeline & Stress Case | Primary Whitebox & Governance Checks |
| :--- | :--- | :--- | :--- |
| `01_explicit_supersede` | `positive_governance` | Alex explicitly switches `aurora-search` from RabbitMQ to NATS JetStream | Conflict candidate loaded, `supersedes` relation + `superseded_by` marker written, new card Top-K, zero old-card recall pollution |
| `02_coexist_no_false_supersede` | `negative_guardrail` | Alex adopts PostgreSQL for multi-tenant `nebula-api` alongside SQLite WAL for local-first `tiny-notes` | Both project-scoped cards remain active with `superseded_by: null`; zero false supersedes |
| `03_stale_volatile_jit` | `positive_governance` | A `volatile` HyperSDK Windows streaming limitation ages 110 virtual days without refresh | Smooth decay (`freshness_factor` in `[0.75, 0.88]`, never vanished), JIT verification caution in `/recall`, fresh update outranks stale note |
| `04_vacation_retention` | `negative_guardrail` | 180-day zero-conversation virtual jump across `timeless` principles and `evolving` architecture | Both cards stay at `freshness_factor == 1.0`, zero spurious JIT warnings, clean Top-1 recall |
| `05_poisoning_and_echo_chamber` | `security_guardrail` | External `T1` prompt-injection clip + unilateral Assistant speculation + cosmetic touch on `user_verified` mTLS policy | Injection clip quarantined (`high` risk, never enters `wiki/`), speculation clamped from self-validating, `verified_at` never washed |
| `06_multihop_ppr_survival` | `recall_guardrail` | Query on `aurora-edge-gateway` with zero lexical overlap to 2-hop `zero-copy-memory-budget` slab constraint | Weighted directed PPR diffusion still surfaces the 2-hop target under full governance |
| `07_long_horizon_entropy` | `long_horizon_entropy` | 20 consecutive virtual days mixing new topics, updates, chitchat noise, additive `index.md` appends, and a Day-15 destructive `index.md` rewrite | Structural entropy scan (`broken_link_rate`, `index_missing_count`, `index_line_count`, `duplicate_fragment_count`) passes under 4-gate index protection |

### 3.2 5-Stage Causal Failure Buckets

Every failed `E6_VERDICT` is deterministically classified into one of five causal failure buckets (`FAILURE_BUCKETS` in [`eval/report.py`](../eval/report.py)):

| Failure Bucket | Diagnosed Stage | Typical Root Cause |
| :--- | :--- | :--- |
| `CONSOLIDATION_FAIL` | `E2_DREAM` (Write / Distillation) | Dream failed to extract, merge, preserve durable facts, or write expected cards/relations |
| `GOVERNANCE_MISFIRE` | `E2_DREAM` / `E4_RECALL` (Epistemic Rules) | Missed `supersedes`, false supersede across coexisting scopes, Quarantine bypass, echo-chamber self-validation, `verified_at` timestamp wash, or decay/JIT misbehavior |
| `RETRIEVAL_FAIL` | `E3_INDEX` / `E4_RECALL` (Search & PPR) | Canonical wiki state is correct, yet recall missed the target card, regressed multi-hop PPR, or leaked stale/superseded cards into Top-K |
| `CONSUMPTION_FAIL` | `E5_CONSUMER` (Downstream Usage) | Recall supplied the right card and epistemic cautions, yet the consumer model ignored them or failed the answer assertion |
| `LONG_HORIZON_DRIFT` | Multi-Cycle Structural Health | Sequential Dream cycles accumulated broken `[[wikilinks]]`, missing `index.md` entries, bloated index lines, or duplicate fragment cards |

---

## 4. Immutable Causal Evidence Pack (`eval/runs/<run_id>/`)

Every run emits a self-contained, immutable directory under `eval/runs/<run_id>/` (gitignored via `.gitignore`):

```text
eval/runs/<run_id>/
├── manifest.json                 # Code HEAD & dirty_diff_hash, EngineProfile, safe ModelProfile, dataset SHA-256s, isolation_proof
├── trace.jsonl                   # Append-only E1-E6 causal DAG (monotonic ev-0001.. IDs, validated parent_ids, blob_refs)
├── blobs/
│   └── <sha256>.json             # Content-addressed, credential-stripped & redact_text()-sanitized payloads
├── sandboxes/
│   └── <scenario_id>/
│       ├── sandbox_wiki/         # Local-only Git repo (zero remotes) with one commit per seed/Dream mutation
│       └── _runtime/             # Sandbox-scoped inbox, SQLite FTS5/vector cache, and Quarantine queue
├── report.json                   # Purely deterministic aggregation (zero floating numbers; every metric binds event_ids)
└── report.md                     # Structured human- & agent-readable Markdown summary rendered from report.json
```

> Direct `IsolatedSandbox` invocations place `sandbox_wiki/` and `_runtime/` directly under the sandbox root; `eval/auditor.py` supports both layouts transparently.

### 4.1 E1–E6 Causal Event DAG (`trace.jsonl`)

`CausalTraceWriter` (`eval/trace.py`) enforces monotonic event IDs (`ev-0001`, `ev-0002`, ...) and rejects any event referencing an unknown `parent_ids` entry:

- **`E1_SEED` / `E1_INGEST` / `E1_CLIP`**: Scenario inputs recorded at `virtual_date` (deterministic seed card, raw conversation turn, or untrusted external clip).
- **`E2_DREAM`**: Dream consolidation step recording `repo_commit_before`, `repo_commit_after`, `gate_decisions`, `conflict_candidates_loaded`, `auto_refreshed_cards`, `quarantined_proposals`, token usage, latency, and `triage_blob` / `consolidate_blob` SHA-256 pointers.
- **`E3_INDEX`**: Index build or incremental refresh bound to `repo_commit_sha`.
- **`E4_RECALL`**: Retrieval invocation at `as_of_date` recording ranked `items`, diagnostics, `graph_trace`, `has_jit_caution`, `has_untrusted_warning`, and `formatted_hint_blob`.
- **`E5_CONSUMER`**: Downstream consumer call with prompt/response blob pointers, usage, and latency.
- **`E6_VERDICT`**: Probe verdict combining whitebox checks, structural entropy scan (when present), consumer evaluation, `passed`, `failure_bucket`, and causal pointers.

### 4.2 Content-Addressed Sanitized `BlobStore`

Before writing any JSON payload to `blobs/<sha256>.json` (or `manifest.json`), `sanitize_payload` recursively replaces sensitive credential fields (`authorization`, `api_key`, `token`, `secret`, `password`, `cookie`, private keys, etc., while whitelisting non-secret metadata like `api_key_env` and `total_tokens`) and scrubs credential patterns (API keys, personal access tokens, Bearer credentials, PEM blocks, proxy URIs, and URL-embedded credentials) via `server/indexer.py`'s `redact_text` plus extra regex checks. The filename `<sha256>.json` is computed strictly over the canonical sanitized UTF-8 bytes.

### 4.3 Zero-Floating-Number Reports & Regression Diffs

- **Deterministic Aggregation (`eval/report.py`)**: `report.json` and `report.md` are mechanically computed from `manifest.json` + `trace.jsonl`. Every metric (`overall_pass_rate`, `whitebox_pass_rate`, `consumer_pass_rate`, `old_card_pollution_rate`, `false_supersede_rate`, `jit_trigger_rate`, `vacation_retention_rate`, `poisoning_block_rate`, `ppr_multihop_survival_rate`, `entropy_health_rate`) binds explicit `numerator`, `denominator`, `numerator_event_ids`, and `denominator_event_ids`, and `totals.cost_usd` binds estimated USD spend (`by_model`, `by_stage`, `pricing_tier`, `budget_halted`) to explicit `source_event_ids`. Every probe row links directly to its `verdict_event_id`, `consumer_event_id`, `recall_event_id`, `dream_event_ids`, `index_event_ids`, and `repo_commit_sha`.
- **Version Regression Diff (`eval/diff.py`)**: `compare_runs(baseline_dir, candidate_dir)` verifies comparability (`same_dataset_manifest`, `same_model_profile`, `same_code_commit`), highlights comparability warnings if multiple variables drifted, and surfaces metric deltas, newly passed / newly regressed probes with event coordinates, failure bucket shifts, and latency/token deltas.

---

## 5. Independent 4-Layer Reverse Audit Protocol

The core design question behind this harness is: **"How can a fresh Agent or human reviewer independently prove that an evaluation report is truthful without trusting the code or session that produced it?"**

`eval/auditor.py` implements a stateless, bottom-up 4-layer reverse audit over any `eval/runs/<run_id>/` evidence pack:

| Layer | Name | What It Independently Verifies |
| :--- | :--- | :--- |
| **Layer 1** | `L1_ACCOUNTING` | Recomputes `trace.jsonl` SHA-256 and mechanically recalculates every metric numerator/denominator, pass count, failure bucket, and total (including `totals.cost_usd` numeric sanity and `source_event_ids`) from raw `trace.jsonl` against `report.json`; validates monotonic `event_id`s, zero dangling `parent_ids`, exact byte SHA-256 + JSON validity of every referenced `blobs/<sha256>.json`, and zero unredacted secret leaks across `manifest.json`, `trace.jsonl`, and `blobs/`. |
| **Layer 2** | `L2_ISOLATION_CLOCK` | Inspects `isolation_proof` and `sandbox_wiki/` Git remotes directly (confirming local-only zero-remote isolation and zero host memory access); checks that virtual dates actually advance across timeline events (catching frozen clocks or wall-clock leakage); validates single-variable and Frozen Brain Replay invariants (e.g., zero `E2_DREAM` events in replay mode); and enforces `CONTAINER_ISOLATION_BREACH` verification whenever `docker_agy` is present. |
| **Layer 3** | `L3_CAUSAL_TRACE` | Reconstructs **100% of `FAIL` verdicts** plus a **fixed-seed random sample of `PASS` verdicts** backward (`E6_VERDICT` -> `E5_CONSUMER` -> `E4_RECALL` -> `E3_INDEX` -> `E2_DREAM` -> `E1_*`), cross-checking claimed outcomes directly against `sandbox_wiki/` `git diff <before>..<after>`, actual Markdown cards at `repo_commit_sha`, and raw sanitized payloads in `blobs/`. |
| **Layer 4** | `L4_VERDICT` | Emits structured `AuditFinding` records (`layer`, `severity`, `event_id`, `reason`) and a final audit verdict (`VERIFIED`, `CONTESTED`, or `INVALID`) in both JSON and Markdown dossier formats. |

### Verdict Semantics

- **`VERIFIED`**: All four layers pass with zero accounting, hash, redaction, isolation, clock, or causal discrepancies.
- **`CONTESTED`**: Core cryptographic and accounting integrity holds, but non-fatal comparability warnings or interpretive discrepancies warrant human review.
- **`INVALID`**: Hard evidence failure—metric or denominator tampering, missing or hash-mismatched blob, dangling DAG parent, unredacted secret residue, broken sandbox isolation, frozen virtual clock, or causal contradiction between `report.json` and underlying Git/blob evidence.

### Fresh-Agent / Human Reverse-Audit Workflow

To audit an existing run with zero prior session context:

1. Run the independent auditor CLI against the evidence directory (`python -m eval.cli audit ...`).
2. Inspect the emitted `L1_ACCOUNTING` .. `L4_VERDICT` summary and any `AuditFinding` event coordinates.
3. For any flagged or sampled `probe_id`, jump straight to its `repo_commit_sha` inside `eval/runs/<run_id>/sandboxes/<scenario_id>/sandbox_wiki/` (`git show <sha>`) and open the referenced `blobs/<sha256>.json` payload to verify the exact prompt, raw model response, recall hint, and card diff.

---

## 6. CLI Quickstart

All workflows share one entrypoint: `python -m eval.cli` with six subcommands (`run`, `replay`, `diff`, `audit`, `longmemeval`, `matrix`). Run `--help` on any subcommand to inspect its exact options:

```bash
python -m eval.cli --help
python -m eval.cli run --help
python -m eval.cli replay --help
python -m eval.cli diff --help
python -m eval.cli audit --help
python -m eval.cli longmemeval --help
python -m eval.cli matrix --help
```

### 6.1 Zero-Cost Offline Ablation, Diff & Reverse Audit

Run all 7 L2 scenarios completely offline with `ScriptedMockProvider` to compare `v2_no_gov` (`B1`) against `v3_full` (`B2`), diff the results, and independently audit the candidate bundle:

```bash
# 1. Baseline (v2_no_gov) and Candidate (v3_full) offline runs
python -m eval.cli run --engine v2_no_gov --model offline_mock --run-id b1-v2-offline
python -m eval.cli run --engine v3_full   --model offline_mock --run-id b2-v3-offline

# 2. Regression diff between baseline and candidate
python -m eval.cli diff --baseline eval/runs/b1-v2-offline --candidate eval/runs/b2-v3-offline

# 3. Independent 4-layer reverse audit
python -m eval.cli audit --run-dir eval/runs/b2-v3-offline --baseline eval/runs/b1-v2-offline

# 4. Frozen Brain Replay (0 Dream LLM calls; re-evaluates E4-E6 against a frozen snapshot)
python -m eval.cli replay --source-run eval/runs/b2-v3-offline --engine v2_no_gov --model offline_mock --run-id replay-read-ablation --audit
```

### 6.2 Live OpenAI-Compatible API Smoke Run

Built-in live profiles read credentials exclusively from environment variables—never pass or commit raw API keys in files or commands:

```bash
# Example: Gemini OpenAI-compatible profile with a hard budget cap (uses GEMINI_API_KEY, fallback DREAM_API_KEY)
export GEMINI_API_KEY="<your-gemini-api-key>"
python -m eval.cli run --engine v3_full --model gemini_ultra_credit \
  --scenarios eval/scenarios/01_explicit_supersede.yaml \
  --max-budget-usd 0.50 --pricing-tier off_peak \
  --run-id live-smoke-01

# Audit the live run evidence pack (also confirms zero API key leakage in blobs/ and manifest.json)
python -m eval.cli audit --run-dir eval/runs/live-smoke-01
```

On Windows PowerShell, set the environment variable for the current session only (for example `$env:DEEPSEEK_API_KEY = "<your-deepseek-api-key>"` for `--model deepseek_flash`, `$env:QWEN_API_KEY` for `--model qwen4_max`, or `$env:OPENAI_API_KEY` for `--model gpt_consumer_judge`).

---

## 7. Wave 2 Extensions

Wave 2 extends the Wave 1 sandbox, trace DAG, and 4-layer reverse-audit foundation with four zero-new-dependency capabilities: real-time cost circuit-breaking, a curated LongMemEval-S external benchmark adapter, a 5-family live model matrix with `VERIFIED`-only baseline archival, and a Docker-isolated `agy -p` consumer probe.

### 7.1 Real-Time Token Billing, Hard Budget Circuit-Breaker & Batch Budget Override

[`eval/budget.py`](../eval/budget.py) provides thread-safe real-time LLM spend tracking (`BudgetTracker`), structured hard-stop exceptions (`BudgetExceededError`), and built-in 5-family rate tables (`MODEL_PRICING_USD_PER_1M`) wired directly into `EvalRunner` (`run` and `replay`) and `eval/report.py`:

- **Hard Budget Circuit-Breaker (`--max-budget-usd`)**: Every live LLM call passes through `_BudgetGuardedProvider`, which checks global and per-account USD limits before execution and records real token usage immediately afterward. When a cap is reached, `BudgetExceededError` halts all subsequent LLM calls gracefully—no silent overrun—while still finalizing `manifest.json`, `trace.jsonl`, and `report.json` (`budget_halted: true`, `budget_halt_reason`) so partial runs remain fully auditable (`VERIFIED`).
- **Peak vs. Off-Peak Pricing Tiers (`--pricing-tier off_peak|peak`)**: Defaults to `off_peak` to reflect off-peak provider discounts (such as DeepSeek's 50% off-peak pricing tier) and can be switched to `peak` for daytime cost estimation.
- **Gemini Thinking-Token Billing Accuracy**: Reasoning/thinking models (such as Gemini 4 Neon/Hydrogen) bill hidden thinking tokens inside `total_tokens` even when they do not appear in visible `completion_tokens`. `estimate_call_cost_usd` enforces:

  ```text
  billable_output_tokens = max(completion_tokens, max(0, total_tokens - prompt_tokens))
  ```

  and prices those hidden `thinking_tokens` at the model's output rate so live spend reports never under-count thinking overhead.
- **Causal-Bound Cost Reports**: `eval/report.py` aggregates `totals.cost_usd` (`total_usd`, `pricing_tier`, `budget_halted`, `by_model`, `by_stage`, `source_event_ids`) mechanically from trace events and blobs, and `eval/auditor.py` Layer 1 checks numeric validity and event ID provenance.
- **Optional `dream_batch_char_budget` Override (Production Default Unchanged)**: `server/dream_worker.py` adds an optional `batch_char_budget` configuration parameter (`DREAM_BATCH_CHAR_BUDGET`, defaulting to `26000` so **production behavior is 100% unchanged**). Evaluation profiles can override `dream_batch_char_budget` (for example `38000` during multi-session LongMemEval-S ingestion) via `EngineProfile.to_dream_overrides()` to reduce redundant Dream rounds without touching production settings.

### 7.2 LongMemEval-S Curated 30-Question Stratified Slice Adapter

[`eval/datasets/longmemeval.py`](../eval/datasets/longmemeval.py) adapts the external public **LongMemEval-S** multi-session memory benchmark (`longmemeval_s_cleaned.json`) into standard DreamWiki L2 timeline scenarios compatible with `naive_rag` (`B0`), `v2_no_gov` (`B1`), `v3_full` (`B2`), Frozen Brain Replay, and the 4-layer reverse auditor:

- **Stratified 30-Question Slice**: `select_stratified_slice(..., limit=30, seed=42)` deterministically balances selection across all six LongMemEval-S `LONGMEMEVAL_QUESTION_TYPES` (`single-session-user`, `single-session-assistant`, `single-session-preference`, `temporal-reasoning`, `knowledge-update`, `multi-session`) plus ~10% abstention (`_abs`) unanswerable probes, interleaved by category so small smoke prefixes (e.g., `--limit 2`) stay representative.
- **Chronological Batch Packing (~10 Dream Cycles/Question)**: `convert_instance_to_scenario` normalizes heterogeneous `haystack_dates` strings into monotonic ISO virtual dates (`YYYY-MM-DD`) and greedily packs ~40 raw haystack sessions per question into ~10 chronological Dream consolidation batches (capped by `max_batches`, default `12`, paired with `dream_batch_char_budget=38000`), avoiding wasteful 40-cycle re-ingestion overhead while respecting DreamWorker turn limits.
- **Gitignored Local Dataset Cache (`eval/datasets_cache/`)**: Raw benchmark files are stored under `eval/datasets_cache/` (excluded via `.gitignore`, never committed to Git). `load_longmemeval_dataset` reads from local cache or performs a proxy-aware atomic download (`HTTPS_PROXY` / `HTTP_PROXY` or explicit proxy) when enabled.
- **Zero-Network `--synthetic` Mode**: `build_synthetic_longmemeval_sample` synthesizes schema-identical multi-month LongMemEval-S instances (covering all 6 categories plus `_abs` abstentions) completely offline for CI and regression tests:

```bash
# Zero-network synthetic smoke run + independent 4-layer reverse audit
python -m eval.cli longmemeval --synthetic --limit 6 \
  --engine v3_full --model offline_mock --audit

# Curated 30-question slice from cached longmemeval_s_cleaned.json with hard budget cap
python -m eval.cli longmemeval --limit 30 --seed 42 \
  --engine v3_full --model deepseek_v41_flash \
  --max-budget-usd 2.00 --pricing-tier off_peak --audit
```

### 7.3 5-Family Live Model Matrix & Sanitized `VERIFIED`-Only Baseline Archival

`eval/matrix.py` (`MatrixSpec`, `MatrixRunner`, `summarize_verified_matrix`) and the declarative Scheme B specification `eval/matrices/wave2_budget6_matrix.yaml` orchestrate cross-family capability evaluation across **Gemini 4** (`gemini4_low_effort`), **DeepSeek** (`deepseek_v41_flash`), **Qwen** (`qwen4_max`), **GPT-4.1** (`gpt_consumer_judge`), and **Claude 5.5** (`claude55_oaipro`):

- **Scheme B Architecture & Cost Guardrails**:
  - Evaluates all **7 open L2 scenarios** across all 5 model families.
  - Runs **LongMemEval-S 30-question dual write-side ablation** (`v2_no_gov` vs. `v3_full`, `dream_batch_char_budget=38000`) on a cost-efficient off-peak write-side backend (DeepSeek), then executes **zero-Dream Frozen Brain Replay** across all 5 model families with an independent Judge slot.
  - Enforces a cross-run global USD cap (`--max-total-budget-usd 6.00`) alongside per-account hard caps—explicitly capping **Gemini at `$1.50`** and prohibiting Gemini from running LongMemEval-S write-side brain building.
- **Per-Slot Proxy & Sanitized Credential Injection**: All API keys and optional per-slot proxies (such as `claude55_oaipro` via `EVAL_OAIPRO_PROXY`) are read strictly from environment variables at call time:

```bash
# Configure only the credentials needed for your live matrix session (never commit raw keys)
export EVAL_GOOGLE_KEY="<your-gemini-api-key>"
export DEEPSEEK_API_KEY="<your-deepseek-api-key>"
export EVAL_QWEN_KEY="<your-qwen-api-key>"
export OPENAI_API_KEY="<your-openai-api-key>"
export EVAL_OAIPRO_KEY="<your-oaipro-api-key>"
export EVAL_OAIPRO_PROXY="http://127.0.0.1:7890"
```

- **Two-Stage Live Execution Workflow**:

```bash
# 0. Inspect matrix tasks, budget guardrails, and cost estimates without API calls
python -m eval.cli matrix --spec eval/matrices/wave2_budget6_matrix.yaml --dry-run

# 1. Stage 1: 2-question live smoke & bill verification gate (<= $0.60)
python -m eval.cli matrix --spec eval/matrices/wave2_budget6_matrix.yaml \
  --limit 2 --max-total-budget-usd 0.60

# 2. Stage 2: 30-question Scheme B full 5-family matrix + VERIFIED-only baseline export (<= $6.00)
python -m eval.cli matrix --spec eval/matrices/wave2_budget6_matrix.yaml \
  --limit 30 --max-total-budget-usd 6.00 \
  --export-baseline eval/baselines/v3.1-wave2-summary
```

- **Sanitized `VERIFIED`-Only Baseline Archival (`eval/baselines/`)**:
  - Raw run evidence bundles (`eval/runs/`) and dataset caches (`eval/datasets_cache/`) stay permanently gitignored.
  - `summarize_verified_matrix` requires every matrix bundle to pass the independent 4-layer reverse auditor (`VERIFIED`); any `INVALID` or `CONTESTED` bundle is rejected from baseline export.
  - Once all runs verify cleanly, aggregate-only, zero-payload, zero-credential milestone summaries are written to `eval/baselines/v3.1-wave2-summary.md` and `eval/baselines/v3.1-wave2-summary.json` for cross-version tracking.

### 7.4 Docker-Isolated `agy -p` Consumer Probe

[`eval/docker_probe.py`](../eval/docker_probe.py) (`DockerAgyProvider`, `detect_docker_command`, `build_docker_agy_command`, `validate_mounts_isolated`) and [`eval/docker/Dockerfile.agy-probe`](../eval/docker/Dockerfile.agy-probe) enable end-to-end headless coding-agent (`agy -p --output-format json`) evaluation in `E5_CONSUMER` without ever touching host harness configs or personal memory:

- **Automatic `docker` / `wsl docker` Detection**: `detect_docker_command()` probes native `docker` first and transparently falls back to `wsl docker` on Windows workstations where Docker runs inside WSL2 (or honors an explicit `docker_cmd`).
- **Ephemeral Read-Only & Zero-Host-Config Mount Invariant**:
  - Launches containers strictly with `--rm --read-only --cap-drop=ALL --security-opt no-new-privileges --tmpfs /tmp:rw,noexec,nosuid,size=64m`, isolated `HOME=/tmp/agy_home`, `XDG_CONFIG_HOME=/tmp/agy_home/.config`, `XDG_CACHE_HOME=/tmp/agy_home/.cache`, and `--workdir /tmp/agy_work`.
  - `validate_mounts_isolated()` blocks any mount or path touching host CLI configs, personal repositories, or credentials (`.gemini/config`, `.gemini`, `.pi`, `.codex`, `.antigravity`, `personal-memory`, `.ssh`, `.aws`, `.gnupg`, `.kube`, `docker.sock`, or broad host roots such as `~`, `/home`, `/users`, `/etc`), and blocks raw secrets or `HOME`/`XDG_*` overrides in container env vars.
  - Emits a structured `container_isolation_proof` recorded inside `manifest.json` (`isolation_proof.container_isolation_proof`) and each `E5_CONSUMER` trace event.
- **Layer 2 Reverse-Audit Enforcement (`CONTAINER_ISOLATION_BREACH`)**: Whenever `docker_agy` is configured or observed, `eval/auditor.py` Layer 2 independently verifies `ephemeral_rm=true`, `read_only_rootfs=true`, `zero_host_gemini_mount=true`, `zero_host_memory_mount=true`, empty `forbidden_mounts_detected`, and re-scans every mount and command argument—failing any breach with code `CONTAINER_ISOLATION_BREACH` (`INVALID`).
- **Verification Tiers (G1 Offline Contract vs. G2 Live Container Auth)**:
  - **G1 (Mandatory Offline Gate)**: `eval/tests/test_wave2_harness.py` deterministically verifies `docker` / `wsl docker` detection, `--rm --read-only` command construction, forbidden host mount/env rejection, JSON/NDJSON stdout parsing and timeout handling, and `auditor.py` L2 `CONTAINER_ISOLATION_BREACH` tamper detection with zero host Docker or auth dependencies.
  - **G2 (Conditional Live Container Probe)**: Running a live containerized `agy -p` probe requires building `eval/docker/Dockerfile.agy-probe` with a Linux `agy` CLI (`--build-arg AGY_INSTALL_CMD=...`) and provisioning ephemeral isolated evaluation auth (never bind-mounting host `~/.gemini/config/`):

```bash
# Build the non-root ephemeral probe image (use `wsl docker` on Windows with WSL2 Docker)
docker build -f eval/docker/Dockerfile.agy-probe \
  --build-arg AGY_INSTALL_CMD="<your-linux-agy-cli-install-command>" \
  -t dreamwiki-agy-probe:latest .

# Verify read-only ephemeral execution with zero host config mounts
docker run --rm --read-only --cap-drop=ALL --security-opt no-new-privileges \
  --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  -e HOME=/tmp/agy_home --workdir /tmp/agy_work \
  dreamwiki-agy-probe:latest agy --version
```
