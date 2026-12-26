# 05 · Operations, Tuning & Production Lessons

This document captures real engineering lessons learned while building, hardening, and running DreamWiki (Personal Memory Hub) through v4.4.0, plus day-to-day operational playbooks.

---

## 1. Real-World Lessons Learned (Why Specific Choices Exist)

### Lesson 1: Section-Chunked Embeddings Beat Whole-Document Vectors
- **Symptom**: A single `profile/preferences.md` card covered both *AI agent philosophy* and *LAN authentication preferences*. When querying about LAN passwords, whole-document embedding similarity dropped below threshold because the top half of the file diluted the bottom half.
- **Fix**: `indexer.py` splits every Markdown body on `## ` H2 headings (plus a title+tags+snippet lead chunk) and computes **max-pooling** across chunks per card. Sub-topic recall jumped dramatically while keeping query latency at **6–20 ms** on a 4-core CPU.

### Lesson 2: Calibration Threshold `0.42 -> 0.52` Matters for Comfort
- **Symptom**: At `min_score = 0.42`, short procedural prompts (e.g., *"Go ahead with both options and show me the config command"*) weakly matched general project cards (`score ~0.46`), injecting unnecessary context.
- **Fix**: Raising the default threshold to **`0.52`** cleanly silences procedural/workflow turns while preserving strong conceptual hits (`0.64–0.92`). Keep `min_score` configurable in `~/.memory-hub.json` so you can nudge it up or down (`0.50–0.58`) as your wiki grows.

### Lesson 3: Bypass OS HTTP Proxies on Local Hook Calls
- **Symptom**: On Windows machines running a local system proxy, Python's default `urllib.request.urlopen()` routes LAN/Tailscale IPs through the proxy, silently triggering 502 or timeouts.
- **Fix**: `mem_hook.py` uses `urllib.request.build_opener(urllib.request.ProxyHandler({}))` so LAN and Tailnet hub URLs always connect directly.

### Lesson 4: Multi-Tool Invocation Deduplication (AGY `PreInvocation`)
- **Symptom**: Antigravity fires `PreInvocation` before *every* model call within a single user turn—including each intermediate tool-call loop. Injecting recall steps repeatedly bloats trajectory history.
- **Fix**: `mem_hook.py` hashes `(harness, conversationId, lastUserInput)` in a bounded temp state file and emits `{}` on subsequent tool invocations within the same user turn.

### Lesson 5: Reasoning Models Need Generous `max_tokens` Budgets
- **Symptom**: Models that emit internal reasoning tokens (such as `deepseek-flash` with `reasoning_content`) exhausted a `1024`-token budget during Stage 2 Triage before emitting final JSON, returning `content=""` with `finish_reason="length"`.
- **Fix**: Stage 2 Triage uses `max_tokens=6144` and Stage 3 Consolidation uses `max_tokens=16384` (with `httpx` timeout `180s`), plus explicit prompt instructions keeping cards concise (<600 chars each, <=4 upserts per batch). Also ensure `DREAM_MODEL` / `DREAM_TRIAGE_MODEL` / `DREAM_CONSOLIDATE_MODEL` match the provider's exact API model IDs.

### Lesson 6: Keep Online Recall CPU-Fast; Defer Heavy Reasoning to Sleep Time
- Running heavy LLM query expansion or cross-encoder reranking synchronously on a CPU-only NAS adds 1.5–4 seconds to every user message, ruining interactive feel.
- By running only bilingual FTS5 + incremental `sha256`-cached 384-dim ONNX embeddings + 7-predicate weighted directed `numpy` PPR (~0.5 ms) + O(1) smooth `volatile` freshness decay on the hot path (**6–20 ms**) and putting all deep LLM synthesis into the asynchronous Dream Worker, online chat stays instantaneous while memory quality compounds overnight.

### Lesson 7: Safe YAML Serialization & Global Git Locking Prevent Silent Corruption
- **Symptom**: Hand-formatted YAML strings silently broke whenever a card title contained a colon or quotes (e.g., `Idea: voice agent`), causing `yaml.safe_load` to fail and drop `status` or `relations:`. Separately, concurrent `/cards` writes and Dream pushes raced on `.git/index.lock`.
- **Fix**: All frontmatter writes (`write_wiki_card`, `update_card_frontmatter`, and Dream consolidation) serialize exclusively via `yaml.safe_dump(..., allow_unicode=True, sort_keys=False)`, and all Git-mutating paths acquire a unified `threading.RLock`.

### Lesson 8: Incremental `sha256` Vector Caching Keeps Writes Instant
- **Symptom**: Rebuilding ONNX embeddings for the entire repository on every single-card write scaled linearly with corpus size and added multi-second latency to `POST /cards` and Quarantine approvals.
- **Fix**: `MemoryIndex` tracks a per-card `sha256` content fingerprint and recomputes ONNX vectors only for added or modified cards (>20x faster single-card writes). Full-corpus recomputation remains available on demand via `POST /reindex?full=true`.

### Lesson 9: Data-Plane Self-Healing Beats Periodic Human Review
- **Symptom**: Relying on humans to manually review dense `volatile` cards every 60 days—and to approve every routine `index.md` append in Quarantine—creates alert fatigue and eventually freezes L0 `index.md` whenever the user stops opening the web UI.
- **Fix (v3.0)**:
  - Apply smooth half-life decay strictly to `volatile` cards (`VOLATILE_HALF_LIFE_DAYS=90`, floored at `0.75x`), leaving `timeless` and `evolving` at `1.0x` permanently so vacations never cause amnesia.
  - Shift verification to **Just-In-Time (JIT)** hints at `/recall` so the active coding agent checks live docs or treats aged empirical notes as checklists only when they actually matter.
  - Let Dream retrieve high-similarity conflict candidates (`supersedes`) and automatically refresh `verified_at` on substantive first-party updates (never on cosmetic edits or external sources).
  - Route `index.md` through a **4-gate tiered evaluator** (`evaluate_index_change`) so purely additive, bounded (`<= 20%`), injection-free updates auto-pass while deletions, large rewrites, `wiki/profile/*`, and external `T1` clips stay quarantined.

### Lesson 10: Signed BM25 Normalization & Pre-Filter Scoping (Uncovered by Live Causal Eval)
- **Symptom**: Running multi-model live capability regressions under [`eval/`](../eval/) exposed two subtle SQLite FTS5 ranking bugs that standard unit tests missed:
  1. On small/dense corpora where a query term appears in more than half the documents (`df > N/2`), SQLite FTS5's IDF becomes negative and `bm25()` turns positive; taking `abs(bm25())` inverted the worst matches above exact hits.
  2. Normalizing raw BM25 scores *before* filtering out `superseded_by` cards and `scope: global` L2 `episodes/` let retired cards or daily logs steal `max_rel` and crush active L1 cards below `min_score` (and a global episode wikilinking a project card could still leak back via 1-hop PPR).
- **Fix (v3.1)**: `MemoryIndex.recall()` now computes `eligible_slugs` up front (excluding archived/superseded cards and requiring exact `scope` match for `category == "episodes"` under `scope_filter`), reuses `eligible_slugs` inside both `_fts_search_locked()` and the PPR expansion loop, and normalizes signed `-bm25()` relevance separately for L1 `wiki/` and L2 `episodes/`. Both invariants are locked by regression tests in `eval/tests/test_eval_harness.py` and verifiable via `python -m eval.cli`.

### Lesson 11: Dual-Tier Sovereign Memory, Persistent `float16` Vectors & Single-Space Failover (v4.0)
- **Symptom**: Wave 2 external benchmark diagnostics revealed three lower-layer bottlenecks: (1) `recall()` computed section-level similarity then discarded the winning section and returned only the top 340 chars of the card; (2) distilled cards intentionally dropped one-off details while `/ingest` turns remained unsearchable until nightly Dream; and (3) hardcoded MiniLM cosine scaling `(v - 0.30) / 0.45` breaks when upgrading to modern asymmetric embedding models (`Qwen3-Embedding`, `multilingual-e5`), while mixing vectors from two different models corrupts cosine space.
- **Fix (v4.0)**:
  - Persist all L1/L2/L3 vectors as L2-normalized `float16` BLOBs in SQLite `chunk_embeddings` keyed by `model_name` (zero recomputation on restart, auto-rebuild on model switch).
  - Return the highest-matching `## Section` excerpt (`matched_section`) directly in `/recall` and fuse FTS5 with model-profiled cosine calibration + RRF rank consensus.
  - Index `/ingest` turns immediately into L3 `raw_pending` (zero daytime amnesia) and deduplicate archived `raw/` + `inbox/archive/` via Turn-Pair contextual envelopes; enforce **L1 sovereignty** in default `include_raw="auto"` (suppressing historical `raw_archive` when an authoritative L1 card matches, tagging fallback items as unverified subordinate history) while exposing full filtered search via `POST /raw/search` and MCP `memory_search_raw`.
  - Support ordered multi-endpoint `EMBED_ENDPOINTS` failover (300ms connect fast-fail + 30s cooldown) so a Windows GPU workstation (`client/embed-win/install_win_embed.ps1`) and a 24/7 NAS CPU sibling container (`qwen3-embed-nas`) share one identical `Qwen3-Embedding-0.6B-Q8_0.gguf` vector space (verified by `client/embed-win/verify_embed_parity.py` with `cosine > 0.999`).
  - Prune phantom `[[wikilink]]` and `relations` targets deterministically in Dream Stage 4 (preserving code blocks/spans) and send `Authorization: Bearer` tokens from `client/pi/memory-hub.ts`.

### Lesson 12: Coordinate-First Sparse Pointers, Compaction-Epoch Recovery & Dream Backlog Self-Healing (v4.1)
- **Symptom**: A 4-day production telemetry audit (140 AGY sessions / 339 human turns) uncovered five real-world friction points:
  1. `PreInvocation` injected ~3 KB of excerpts on 90.6% of turns (with 44.5% of L3 hits echoing the *current* session), accelerating context compaction.
  2. AGY fires `SessionStart` for every subagent/Swarm worker: 100 subagents consumed 587 KB of unused L0 index.
  3. 8/8 real AGY `CHECKPOINT` compactions wiped L0 and prior recall hints, while session dedup would silently suppress wiped cards if not reset; additionally, `Stop` truncated transcripts to the last 60 lines, missing `USER_INPUT` on 91–254-step coding turns.
  4. Windows bare drive paths (`n:` / `C:\`) leaked into L3 workspace tags, and MCP `memory_read` failed whenever models passed `slug` instead of `target`.
  5. A single malformed Dream LLM JSON response aborted the midnight 3-round loop, allowing 161 pending items to pile up.
- **Fix (v4.1)**:
  - **Coordinate-First Default (`pointer` vs `excerpt`)**: Server `/recall` keeps `excerpt` as its backward-compatible default (`MEMORY_RECALL_FORMAT=excerpt`), while client hooks (`client/mem_hook.py`, `client/pi/memory-hub.ts`) default to `recall_format="pointer"` (`<= 2` lines / `<= 320` chars), `min_score=0.62`, `exclude_session_id`, and epoch-scoped coordinate dedup. For weaker models that rarely invoke MCP follow-up tools, switch back in `~/.memory-hub.json` (`"recall_format": "excerpt"`, `"min_score": 0.52`) or `MEMORY_HUB_RECALL_FORMAT=excerpt`.
  - **AGY Lazy L0 + 72h Pulse & Compaction-Epoch Recovery**: AGY `SessionStart` returns `{}` (zero subagent waste). `PreInvocation` lazily injects `L0 + 72h recent pulse` (`GET /l0-index?include_recent=true`) on the first human turn and atomically re-injects + resets `seen_coords` / turn `recall` buckets whenever a new `CHECKPOINT` appears (bounded tail scan). Explicit `memory_search_raw` remains session-unfiltered for post-compaction detail recovery.
  - **AGY Turn-Start Compaction 1-Step Boundary**: Because AGY does not expose a `PostCompact` hook, a `CHECKPOINT` occurring immediately after `PreInvocation(0)` restores on the next step `PreInvocation(1)`. For major phase transitions (e.g., after approving a long Plan), starting a fresh session remains the cleanest way to avoid compaction loss altogether.
  - **Unbounded `Stop` Tail Scan & Clean Metadata**: `mem_hook.py` reverse-scans beyond 60 lines (skipping `CHECKPOINT`/`SYSTEM_MESSAGE`), `indexer.py` normalizes bare Windows drive paths to `global`, and MCP `memory_read` accepts both `target` and `slug`.
  - **Dream JSON Repair/Retry, Poison Quarantine & Backlog Catch-Up**: `dream_worker.py` runs a lightweight JSON structural repairer + 1 corrective LLM retry on syntax errors, isolates persistently failing batches into `inbox/failed_batches/` after `DREAM_POISON_MAX_FAILURES` (default `2`) so one bad batch cannot deadlock the night queue, and expands nightly rounds from `DREAM_WEEKDAY_MAX_ROUNDS=3` to `DREAM_BACKLOG_MAX_ROUNDS=8` when `pending >= DREAM_BACKLOG_THRESHOLD` (default `40`).
  - **Before/After Telemetry Audit**: Run `python client/audit_session_recall.py --since 2026-12-12T22:00 --out-json baseline.json` to measure per-turn KB, L3 self-echo rate, subagent L0 waste, compaction recovery rate, and active MCP usage without exporting private prose.

### Lesson 13: Voice Dictation Clause-MaxSim & Debounced L2.5 Session Digests (v4.3)
- **Symptom**: Real voice-dictated prompts (60–180 chars with colloquial filler and a key constraint appended at the end) diluted single-vector similarity so tail topics fell below `min_score=0.62`. Meanwhile, concurrent multi-room sessions saw raw L3 pending snippets in the 72h pulse, and long sessions had no lightweight cross-room awareness without re-injecting L0 (which breaks prompt cache).
- **Fix (v4.3)**:
  - **Voice Clause-MaxSim**: Prompts `> 55` chars deterministically split into 2–4 clean clauses, strip colloquial filler on the query side, and run **one batched `embed_queries()` call** taking max cosine across clauses while adding tiered High (`[MemPtr]`) vs. Weak (`[MemPtr?]`) confidence pointers.
  - **Debounced L2.5 `SessionDigester`**: Writes an instant heuristic placeholder on `/ingest` (filtering subagent turns) and batches rapid turns over a 120s debounce window into one cheap `DREAM_TRIAGE_MODEL` call producing a `<= 45`-char rolling status digest. Long sessions piggyback a 1-line `[Pulse Delta]` on `/recall(pulse_since=...)` after a 15-minute cooldown while keeping the L0 prefix untouched.

### Lesson 14: Eliminating Multi-Machine Hook Drift & Unverified Packaging (v4.3.1)
- **Symptom**: Upgrading the server manually left a secondary workstation running an older `mem_hook.py` (missing `include_recent=true`), silently dropping the 72h pulse until traced manually. Meanwhile, self-hosted CI runners on Alpine (`musllinux`) lacked `onnxruntime` wheels, and NAS cold starts with ~3.9k L3 vectors took ~44s (tripping a 30s health probe).
- **Fix (v4.3.1)**:
  - **Zero-Extra-RTT Drift Guard + `/client/*`**: `/l0-index` returns `client_version`; `mem_hook.py` compares it against `CLIENT_VERSION` on first-turn L0 load (0 extra HTTP calls) and prints a 24h-throttled 1-line `curl .../client/mem_hook.py` upgrade hint.
  - **Clean-Room E2E & Atomic Rollback Tuning**: Verified onboarding end-to-end in an isolated two-container Docker sandbox (`tests/e2e/run_cleanroom_e2e.sh --mode l2a`), ran self-hosted pytest in a cached glibc `python:3.12-slim` container, and tuned `HEALTH_TIMEOUT` to `90s` with `--no-deps` + `:rollback` recovery (see [07 · CI/CD & Clean-Room E2E](07-ci-and-cleanroom-e2e.md)).

### Lesson 15: Clean-Room Mid-Turn Denoising, Matrix Recall & Dual-Channel REM Metabolism (v4.4.0)
- **Symptom**: Six-day production telemetry exposed three coupled bottlenecks: (1) pure-Python L3 dot-product loops under lock hit the 800ms Hook timeout and triggered 12.8% duplicate `POST /recall` replays to the backup URL; (2) weak `[MemPtr?]` hints, 4-clause fan-out, and automatic L3 fallback generated >95% mid-turn noise while `SessionDigester` suffered 36.5% empty outputs (`max_tokens=180` exhausted by thinking tokens) and 45-char truncation; (3) static `index.md` + structural-only X-Ray gating prevented the Opus Surgeon from retiring stale toolchain decisions.
- **Fix (v4.4.0)**:
  - **Matrix Recall + Timeout Separation**: Cached NumPy `Q @ R.T` GEMM drops 4K+ L3 scoring under 25ms; `mem_hook.py` and `pi/memory-hub.ts` separate connect vs. read timeouts (never replaying slow `POST /recall`) and support workspace opt-out (`disabled_workspaces`, `.dreamwiki-ignore`, `DREAMWIKI_HOOK_SILENT=1`).
  - **Clean-Room Defaults + Sidecar Buoys**: Mid-turn defaults narrow to high-confidence pure L1 (`RECALL_L1_MIN_CAL_VEC=0.55`, `RECALL_WEAK_HINT_ENABLED=false`, `RECALL_CLAUSE_MAX_COUNT=0`, `RECALL_POINTER_INCLUDE_RAW=never`); `SessionDigester` raises `DIGEST_MAX_TOKENS=512` & `DIGEST_MAX_CHARS=72`, logs errors cleanly, and attaches 3 objective buoys (`outcome`, `has_spark`, `artifact_refs`) while keeping raw transcripts as the sole SSOT.
  - **Live L0 + Unlocked Opus REM Deep Dream**: Deterministic `compile_l0_index()` updates `index.md` from L1 `l0_summary` and retires `superseded_by` cards; `/l0-index?workspace=...` adds `[current]` soft focus; dual-channel X-Ray (Semantic Metabolism + Structural Emergency + linked recency skew + `memory_flag_stale`) unlocks Opus 5.5 High Deep Dream for both anti-poisoning metabolism and controlled REM sparks (`<=3` `inspires` edges).

---

## 2. Day-to-Day Operations

### Inspecting What the Dream Worker Learned
Every dream cycle commits to your private `personal-memory` Git repo:
- Browse commit history in Gitea / GitHub to review `git diff`.
- If a card drifted or misunderstood a preference, edit the Markdown directly (in Gitea web UI or Obsidian), commit, and run:
  ```bash
  curl -X POST "https://memory.example.com/reindex?pull=true"
  ```
- If an entire dream commit went sideways, simply `git revert <sha>` and push, then trigger `/reindex?pull=true`.

### Checking Health, Stale Observations, Quarantine & Manual Dream

```bash
# If MEMORY_API_TOKEN is configured, append: -H "Authorization: Bearer <TOKEN>"

# Service health, version (4.4.0), client_version, bootstrapped flag, card count, L2.5 digests, L3 chunks, and active embedding endpoint
curl -s https://memory.example.com/health

# Fetch 1-line cross-room delta since a previous recent_pulse_cursor
curl -s "https://memory.example.com/pulse-delta?since=2026-12-22T10:00:00Z"

# Run 0-LLM quantile-adaptive full-brain X-Ray and inspect dual-channel Deep Dream trigger gate
curl -s https://memory.example.com/audit/health

# Inspect recent has_spark & corrected sidecar buoys (used by Surgeon REM fusion)
curl -s "https://memory.example.com/audit/sparks?days=14"

# Flag an outdated/superseded card for Deep Dream Surgeon audit
curl -s -X POST https://memory.example.com/cards/<slug>/flag-stale \
  -H "Content-Type: application/json" -d '{"reason":"Replaced by newer decision"}'

# Inspect 7-day zero-privacy recall shares (L1/L3), card CTR, and P50/P95 latency
curl -s "https://memory.example.com/audit/telemetry?days=7"

# Export and persist an immutable Day-0 baseline snapshot
curl -s -X POST https://memory.example.com/audit/baseline \
  -H "Content-Type: application/json" -d '{"days":7,"save":true,"label":"day0"}'

# Fetch L0 cognitive map together with deterministic zero-LLM 72h recent pulse
curl -s "https://memory.example.com/l0-index?include_recent=true"

# Explicitly search L3 raw cold-tier transcripts (supports date_from, date_to, workspace, tier)
curl -s -X POST https://memory.example.com/raw/search \
  -H "Content-Type: application/json" \
  -d '{"query":"EXACT_ERROR_CODE","top_k":5}'

# Inspect aged volatile cards (> VOLATILE_STALE_DAYS) with live freshness_factor
curl -s https://memory.example.com/audit/stale

# Optional 1-click re-verify on a specific card (body & relations preserved verbatim)
curl -s -X POST https://memory.example.com/cards/<slug>/verify

# Inspect pending Quarantine items (external T1 clips, wiki/profile/*, or abnormal index.md diffs)
curl -s https://memory.example.com/quarantine

# Approve or discard a Quarantine item (or use the Constellation UI top-bar pill)
curl -s -X POST https://memory.example.com/quarantine/<item_id>/approve
curl -s -X POST https://memory.example.com/quarantine/<item_id>/reject

# Detailed Dream Worker status and last run summary
curl -s https://memory.example.com/dream/status

# Preview what the next dream cycle would update (no writes, no git commit)
curl -s -X POST "https://memory.example.com/dream/trigger?dry_run=true"

# Run consolidation now
curl -s -X POST https://memory.example.com/dream/trigger
```

You can also ask any connected agent (AGY / Pi / Codex) directly—it will invoke the corresponding MCP tools (`memory_dream`, `memory_quarantine`, `memory_audit_stale`, `memory_verify_card`, `memory_clip`).

### Tuning v3.0 Self-Healing Parameters (`.env`, No Code Changes)
- **`VOLATILE_HALF_LIFE_DAYS`** (default `90`): Shorter (e.g., `60`) makes old external tool/model constraints yield faster; longer (e.g., `120`) softens decay.
- **`VOLATILE_DECAY_FLOOR`** (default `0.75`): Minimum freshness multiplier for very old `volatile` cards. Keep `>= 0.70` so relevant historical notes remain discoverable even after long breaks.
- **`VOLATILE_STALE_DAYS`** (default `60`): Age threshold at which `/recall` attaches JIT verification guidance and `/audit/stale` includes the card.
- **`INDEX_AUTO_PASS_MAX_CHANGE_RATIO`** (default `0.20`): Max fraction of changed lines allowed for `index.md` to auto-pass under `QUARANTINE_CORE_INDEX=true` (provided zero existing `[[slug]]` links are removed and injection risk is `none`). Set `0.0` if you want to revert to quarantining every `index.md` change.
- **`ARCHIVE_RAW_TO_GIT`** (default `true`): Set `false` to keep redacted raw conversation logs strictly inside local `/data/inbox/archive/` without committing them to `raw/` in Git.

### v4.2 Quantile Calibration & 3-Gate Anti-Corruption Verification Playbook

1. **Why Quantiles Instead of Hardcoded Thresholds or Self-Trained ML?**
   - On a 50–200 card personal brain, training a custom ML classifier overfits immediately, while fixed cosine/length cutoffs break whenever you change embedding models or writing styles.
   - `server/health_xray.py` computes corpus-relative **P98 pairwise cosine** (excluding already-linked neighbors) and **`max(P90, median + 2×IQR)` length fencing** directly over existing embeddings, falling back to safe small-N floors (`N < 6`) on new repositories.
2. **Pre-Merge Double Hard Gates (Gate 1 + Gate 2)**:
   - **Gate 1 (`run_structure_and_fact_gate`)** enforces 0 broken wikilinks, `index.md <= 135` lines, bidirectional `supersedes`, `wiki/profile/*` isolation, `<= 15%` L1 blast radius, and hard-fact anchor conservation (inline commands, paths, URLs/ports, version/metric constraints, and negative red-lines) unless explicitly justified in `gc-manifest.json -> dropped_facts`.
   - **Gate 2 (`run_shadow_recall_diff`)** instantiates shadow before/after `MemoryIndex` copies and runs real sanitized 7-day queries (`golden_queries.json`) to block any surgical edit that causes previously hitting cards to vanish or drop `> 0.12` in score.
3. **7-Day Production Cycle Audit (Gate 3)**:
   - Seven days after deploying `v4.2` or merging a Deep Dream branch, compare live server + client metrics against your frozen Day-0 snapshot:
     ```bash
     python client/audit_brain_cycle.py \
       --baseline day0_baseline.json \
       --hub-url http://<SERVER_IP>:8788 \
       --days 7 \
       --out-json cycle_day7_report.json
     ```
   - Verify L3 pointer share decreases, L1 card CTR rises or holds steady, P95 recall latency stays flat, and orphan ratios trend down before considering any Dream model downgrade.

---

## 3. Disaster Recovery & Index Rebuilding

Because the Markdown Git repo is the sole Source of Truth:

1. **Force Full Embedding Rebuild (no file deletion needed)**:
   ```bash
   curl -X POST "http://<SERVER_IP>:8788/reindex?full=true"
   ```
2. **Corrupted SQLite index or changed embedding model**:
   ```bash
   rm -f /srv/memory-hub/index/*.db /srv/memory-hub/index/*.npy /srv/memory-hub/index/*.json
   curl -X POST "http://<SERVER_IP>:8788/reindex?full=true"
   ```
   *(Preserve `/srv/memory-hub/index/quarantine/` if you have unreviewed Quarantine items you want to keep.)* Everything else rebuilds cleanly from `/data/repo` in seconds.
3. **Server Migration**:
   - Back up only two things: your private Git repo (`personal-memory`) and `/srv/memory-hub/.env` + `/srv/memory-hub/ssh/id_ed25519` (optional, since you can generate a new deploy key anytime).
   - Stand up the single Docker container on the new host, point clients' `~/.memory-hub.json` to the new URL, and you are 100% restored.

---

## 4. Migrating Legacy Cloud Chat Histories

To migrate months of past ChatGPT or Codex brainstorming into a fresh local wiki without overwhelming the Dream Worker in a single prompt:

1. Export your account archive (`conversations.json`) from your cloud provider.
2. Filter to high-value brainstorming/architecture threads (skip one-off translation or trivial Q&A threads).
3. Convert each selected thread into compact JSON files matching the `/ingest` schema (`harness: "legacy-import"`, `session_id`, `user_input`, `assistant_output`) and enqueue them in batches of 15–25 turns via `POST /ingest`.
4. Trigger `POST /dream/trigger` per batch and review the resulting Git commits in `personal-memory`.
5. Within 10–15 minutes, months of locked-in cloud context become permanent, Git-versioned local Markdown cards available to every harness you use.
