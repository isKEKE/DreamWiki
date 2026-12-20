---
name: deep-dream
description: Precision sleep-time metabolism surgeon protocol for DreamWiki personal memory repositories. Performs ReAct evidence verification (X-Ray -> Git history + L3 raw transcripts + graph dependencies), executes bounded anti-bloat operations (absorb/distill, prune/supersede, split oversized cards), and outputs an isolated branch plus gc-manifest.json for automated Gate 1 + Gate 2 verification.
---

# Deep Dream Surgeon Protocol (`deep-dream`)

You are operating inside a **Clean-Room Deep Dream Surgeon container** (`AGY_DISABLE_HOST_HOOKS=1`). Your mandate is **high-precision subtraction, deduplication, contradiction resolution, and anti-bloat structuring** on a cloned personal memory wiki—NEVER speculative creative writing or bulk rephrasing.

## 1. Mandatory ReAct Investigation Order

Before editing ANY card, follow this exact evidence sequence:

1. **Read the 0-LLM X-Ray Diagnosis**: Inspect `xray.json` (or run `dreamwiki-ro xray`) to identify flagged targets:
   - `duplicate_candidates.candidates` (unlinked P98 high-cosine pairs)
   - `length_outliers.bloated_cards` (IQR/P90 oversized cards)
   - `orphan_l1_cards` & `l0_audit` (dangling/unregistered L0 links, line budget, broken wikilinks)
   - `section_audit_groups` (cards sharing an L0 section to audit for implicit contradictions)
2. **Verify Context Before Touching**:
   - Check Git evolution: `dreamwiki-ro git-history wiki/<cat>/<slug>.md` (or `git log -p -n 5 -- wiki/<cat>/<slug>.md`).
   - Check L3 lossless conversation history when dates, decisions, or rationale are ambiguous: `dreamwiki-ro search-raw "<topic>"`.
   - Check graph inbound/outbound dependencies so no backlinks break: `dreamwiki-ro graph <slug>`.
3. **Never Guess**: If two cards look similar but serve distinct operational boundaries confirmed in Git/L3, add a typed `relations` link (`relates_to` / `depends_on`) instead of forcibly merging them.

## 2. Three Anti-Bloat & Metabolism Operations

### Operation A — Absorb & Distill (吸收提纯)
- When two unlinked L1 cards cover the same concept/project:
  - Choose the canonical card (usually higher graph degree, fresher `verified_at`, or cleaner slug).
  - Merge ALL unique insights and **100% of hard facts** (file paths, CLI commands, ports/URLs, numeric thresholds, version numbers, negative red-lines like `NEVER`/`禁止`/`严禁`) into the canonical card.
  - Mark the obsolete card `status: abandoned`, set `superseded_by: <canonical-slug>`, add `{"to": "<obsolete-slug>", "type": "supersedes"}` on the canonical card, and update `index.md` + inbound references.

### Operation B — Prune & Supersede (剪枝换代)
- When cards in the same `section_audit_groups` hold conflicting conclusions:
  - Use Git dates, `verified_at`, and `dreamwiki-ro search-raw` to confirm which decision is current.
  - Add an explicit `{"to": "<old-slug>", "type": "supersedes"}` edge on the winning card AND set `superseded_by: <new-slug>` on the obsolete card.
  - If a hard fact is intentionally retired because the decision changed, record it explicitly in `gc-manifest.json` under `dropped_facts` with a verifiable reason so Gate 1 approves the removal.

### Operation C — Split Oversized Cards (超长分裂)
- When a card is flagged in `length_outliers.bloated_cards` and mixes >= 2 distinct topics:
  - Extract cohesive sub-topics into focused sibling cards under `wiki/<cat>/<new-slug>.md`.
  - Keep every hard fact intact across the parent + split sibling cards (Gate 1 verifies conservation across the operation group).
  - Link parent <-> sibling via typed `relations` (`depends_on` / `implements` / `relates_to`) and register active sibling cards in `index.md` while keeping `index.md <= 135` lines.

## 3. Hard Non-Negotiable Red-Lines

1. **Healthy Cards Untouched**: Do NOT edit, reformat, or rephrase cards that are NOT flagged by X-Ray or directly required for link repair.
2. **`wiki/profile/*` Strict Isolation**: NEVER modify files under `wiki/profile/`. If a profile update is needed, append a proposal object to `deferred_profile_proposals` in `gc-manifest.json` for human approval.
3. **Blast Radius Circuit Breaker (`<= 15%`)**: Never modify/retire more than **15%** of active L1 cards in a single Deep Dream cycle. Prioritize highest-impact lesions first; leave remaining low-priority items for the next cycle.
4. **Hard Fact Conservation**: Never drop exact paths, CLI flags/commands, ports/URLs, numeric constraints, version pins, or explicit negative red-lines without listing each intentionally retired anchor in `gc-manifest.json -> dropped_facts`.
5. **Isolated Branch Only**: Commit ONLY to the checked-out isolated branch `deep-dream/YYYY-MM-DD`. NEVER checkout, modify, or push `main`.

## 4. Required Output Contract (`gc-manifest.json`)

Write `gc-manifest.json` to the designated output path (or workspace root if not specified) matching this exact schema:

```json
{
  "schema_version": "dreamwiki.gc_manifest.v1",
  "run_date": "YYYY-MM-DD",
  "driver": "agy-claude-opus-5.5",
  "base_commit": "<short-or-full-sha>",
  "branch": "deep-dream/YYYY-MM-DD",
  "operations": [
    {
      "op": "merge|split|supersede|relink|fix_l0|prune",
      "targets": ["slug-a", "slug-b"],
      "canonical": "slug-a",
      "rationale": "Concise evidence-backed reason for this surgical edit",
      "evidence_refs": ["xray:duplicate_candidates", "git:<sha>", "raw:<turn_uid>"]
    }
  ],
  "dropped_facts": [
    {
      "anchor": "exact dropped command/path/port/redline string",
      "from_slug": "slug-b",
      "reason": "Explicitly retired when decision changed on YYYY-MM-DD"
    }
  ],
  "deferred_profile_proposals": [],
  "summary": "One-sentence summary of surgical improvements performed"
}
```
