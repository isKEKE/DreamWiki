# 05 · Operations, Tuning & Production Lessons

This document captures real engineering lessons learned while building and validating Personal Memory Hub, plus day-to-day operational playbooks.

---

## 1. Real-World Lessons Learned (Why Specific Choices Exist)

### Lesson 1: Section-Chunked Embeddings Beat Whole-Document Vectors
- **Symptom**: A single `profile/preferences.md` card covered both *AI agent philosophy* and *LAN authentication preferences*. When querying about LAN passwords, whole-document embedding similarity dropped below threshold because the top half of the file diluted the bottom half.
- **Fix**: `indexer.py` splits every Markdown body on `## ` H2 headings (plus a title+tags+snippet lead chunk) and computes **max-pooling** across chunks per card. Sub-topic recall jumped dramatically while keeping query latency at **6–11 ms** on a 4-core CPU.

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
- **Fix**: Stage 2 Triage uses `max_tokens=6144` and Stage 3 Consolidation uses `max_tokens=16384` (with `httpx` timeout `180s`), plus explicit prompt instructions keeping cards concise (<600 chars each, <=4 upserts per batch). Also ensure `DREAM_MODEL` matches the provider's exact API model ID (e.g., `deepseek-flash`).

### Lesson 6: Keep Online Recall CPU-Fast; Defer Heavy Reasoning to Sleep Time
- Running heavy LLM query expansion or cross-encoder reranking synchronously on a CPU-only NAS adds 1.5–4 seconds to every user message, which ruins interactive feel.
- By running only bilingual FTS5 + lightweight 384-dim ONNX embeddings + 1-hop wikilink expansion on the hot path (**6–15 ms**) and putting all deep LLM synthesis into the asynchronous Dream Worker, online chat stays instantaneous while memory quality still compounds overnight.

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

### Checking Health & Manually Triggering Consolidation

```bash
# Service health, card count, pending queue, and embedder status
curl -s https://memory.example.com/health

# Detailed Dream Worker status and last run summary
curl -s https://memory.example.com/dream/status

# Preview what the next dream cycle would update (no writes, no git commit)
curl -s -X POST "https://memory.example.com/dream/trigger?dry_run=true"

# Run consolidation now
curl -s -X POST "https://memory.example.com/dream/trigger"
```

You can also ask any connected agent (AGY / Pi / Codex) directly: *"Check my memory dream status"* or *"Run a memory dream consolidation now"* — it will invoke the `memory_dream` MCP tool.

---

## 3. Disaster Recovery & Index Rebuilding

Because the Markdown Git repo is the sole Source of Truth:

1. **Corrupted SQLite index or changed embedding model**:
   ```bash
   rm -rf /srv/memory-hub/index/*
   curl -X POST http://<SERVER_IP>:8788/reindex
   ```
   Everything rebuilds cleanly from `/data/repo` in seconds.
2. **Server Migration**:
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
