# DreamWiki · Personal Memory Wiki Schema

This repository is the canonical, local-first personal knowledge store for DreamWiki (Personal Memory Hub).
It follows a Local-First LLM Wiki + L0/L1/L2 progressive disclosure + bi-temporal frontmatter + **zero-burden self-healing Trust × Volatility governance** specification (v3.0).

## 1. Directory Layout
- `index.md` (**L0 Worldview Index**): Strictly capped under **150 lines (~800 tokens)**. Injected at session startup across harnesses; holds core preferences and one-line coordinates of active ideas, concepts, and projects. Under `QUARANTINE_CORE_INDEX=true`, purely additive safe updates (no removed `[[slug]]`, changed lines ≤ `INDEX_AUTO_PASS_MAX_CHANGE_RATIO`, zero injection signals) auto-pass while abnormal/destructive diffs stage into Quarantine.
- `wiki/` (**L1 Topical & Concept Cards**):
  - `wiki/profile/` — Long-term preferences, communication taste, and engineering guardrails (staged to Quarantine on Dream updates).
  - `wiki/ideas/` — Incubating concepts, experiments, and half-formed product visions.
  - `wiki/concepts/` — Reusable mental models, frameworks, and architectural abstractions.
  - `wiki/projects/` — Graduated projects and infrastructure topology anchors.
  - `wiki/decisions/` — Key technical choices, trade-offs, and invalidated approaches.
- `episodes/` (**L2 Session Summaries**): Date-stamped (`YYYY-MM-DD-<slug>.md`) distilled summaries of high-signal discussions.
- `raw/` (**Immutable Raw Archive**): Redacted raw conversation batches archived under `YYYY-MM/YYYY-MM-DD.jsonl` (controlled by `ARCHIVE_RAW_TO_GIT=true|false`). Read-only for consolidators.
- `log.md`: Append-only chronological audit trail (`## [YYYY-MM-DD] <dream|write|verify|quarantine-approve|lint|bootstrap> | <summary>`).

## 2. Card Frontmatter Specification
```yaml
---
title: Card Title
status: exploring           # idea | exploring | validated | spun-off | active | abandoned
scope: global               # global | incubator | project:<name>
trust: self_conversation    # user_verified (T3) | self_conversation (T2) | external_untrusted (T1)
volatility: evolving        # timeless (V0) | evolving (V1) | volatile (V2)
verified_at: 2026-01-01     # Last human verification or valid observation date (YYYY-MM-DD)
updated: 2026-01-01
valid_from: 2026-01-01
superseded_by: null         # Target card slug if deprecated
tags: [tag1, tag2]
related: ["[[other-card]]"]
relations:
  - { to: other-card, type: implements }  # depends_on | implements | governs | evolves_from | supersedes | inspires | relates_to
---
```

### 2.1 Micro-Ontology: 7 Action-Oriented Directed Predicates
- `depends_on` — Infrastructure, tool, or foundational prerequisite.
- `implements` — Concrete project or discipline realizing an abstract concept/idea.
- `governs` — Principle, preference, or constraint shaping a downstream workflow.
- `evolves_from` — Chronological lineage or conceptual predecessor.
- `supersedes` — Explicitly replaces or invalidates an earlier decision/approach.
- `inspires` — Cross-domain analogy or creative transfer.
- `relates_to` — Default fallback for untyped `[[wikilink]]` references.

### 2.2 Epistemic Governance (Trust × Volatility & Anti-Poisoning)
- **Trust Tiers (`trust`)**:
  - `user_verified` (**T3**): Explicitly confirmed or empirically verified by the user (legacy default for `profile` & `decisions`; promoted via `POST /cards/{slug}/verify`).
  - `self_conversation` (**T2**): Distilled automatically from first-party coding/thinking sessions (legacy default for other categories).
  - `external_untrusted` (**T1**): Clipped from external web pages/notes; staged into Quarantine with heuristic prompt-injection checks and never auto-merged into `wiki/`. Recall emits an untrusted-source warning.
- **Volatility Tiers (`volatility`)**:
  - `timeless` (**V0**): Enduring personal taste, values, and first-principles mental models (legacy default for `profile`).
  - `evolving` (**V1**): Active projects, incubating ideas, and evolving workflows (legacy default for general cards).
  - `volatile` (**V2**): Fast-changing external model limits, pricing, API quirks, and tool benchmarks (legacy default for `decisions`). Instead of nagging humans for periodic manual review, `volatile` cards apply smooth exponential time-decay (`VOLATILE_HALF_LIFE_DAYS=90`, floored at `VOLATILE_DECAY_FLOOR=0.75` so dormant cards never vanish), surface JIT verification hints in `/recall` once older than `VOLATILE_STALE_DAYS` (`60`), and automatically refresh `verified_at` when Dream consolidates substantive user empirical updates.

## 3. Consolidation Rules (Dream Worker)
1. **Absolute Dates**: Convert relative dates ("today", "yesterday", "last week") to `YYYY-MM-DD`.
2. **Merge & Conflict Resolution**: Always load related/conflicting existing cards before merging rather than spawning numbered clones. When a new decision replaces an earlier approach, record `supersedes` relations or evolution notes automatically.
3. **Anti-Echo-Chamber, Substantive Auto-Refresh & Tiered Quarantine**: Never promote unilateral Assistant guesses to `trust: user_verified` or `status: validated`. Substantive updates from first-party user conversations auto-refresh `verified_at` (cosmetic tweaks and external sources never wash timestamps). External `T1` clips, `wiki/profile/*`, and non-additive/risky `index.md` edits stage into Quarantine, while purely additive safe `index.md` appends and routine `T2` cards flow automatically.
4. **Safe YAML & Strict Redaction**: Always serialize frontmatter via `yaml.safe_dump(..., allow_unicode=True, sort_keys=False)` and strip API keys, tokens, passwords, cookies, or private keys before writing to disk.
5. **High Signal Density**: Keep cards concise (core thesis, current state, links, open questions); never dump raw logs into `wiki/`.
