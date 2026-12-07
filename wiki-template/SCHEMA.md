# Personal Memory Wiki Schema

This repository is the canonical, local-first personal knowledge store for Personal Memory Hub.
It follows a Local-First LLM Wiki + L0/L1/L2 progressive disclosure + bi-temporal frontmatter specification.

## 1. Directory Layout
- `index.md` (**L0 Worldview Index**): Strictly capped under **150 lines (~800 tokens)**. Injected at session startup across harnesses; holds core preferences and one-line coordinates of active ideas, concepts, and projects.
- `wiki/` (**L1 Topical & Concept Cards**):
  - `wiki/profile/` — Long-term preferences, communication taste, and engineering guardrails.
  - `wiki/ideas/` — Incubating concepts, experiments, and half-formed product visions.
  - `wiki/concepts/` — Reusable mental models, frameworks, and architectural abstractions.
  - `wiki/projects/` — Graduated projects and infrastructure topology anchors.
  - `wiki/decisions/` — Key technical choices, trade-offs, and invalidated approaches.
- `episodes/` (**L2 Session Summaries**): Date-stamped (`YYYY-MM-DD-<slug>.md`) distilled summaries of high-signal discussions.
- `raw/` (**Immutable Raw Archive**): Redacted raw conversation batches archived under `YYYY-MM/YYYY-MM-DD.jsonl`. Read-only for consolidators.
- `log.md`: Append-only chronological audit trail (`## [YYYY-MM-DD] <dream|write|lint|bootstrap> | <summary>`).

## 2. Card Frontmatter Specification
```yaml
---
title: Card Title
status: exploring      # idea | exploring | validated | spun-off | active | abandoned
scope: global          # global | incubator | project:<name>
updated: 2026-01-01
valid_from: 2026-01-01
superseded_by: null    # Target card slug if deprecated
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

## 3. Consolidation Rules (Dream Worker)
1. **Absolute Dates**: Convert relative dates ("today", "yesterday", "last week") to `YYYY-MM-DD`.
2. **Merge, Do Not Duplicate**: Always load and merge into existing cards rather than spawning numbered clones. Mark abandoned or replaced concepts via `status: abandoned` or `superseded_by`.
3. **Bi-Directional Links**: Connect related ideas with Obsidian-style `[[slug]]` links to power 1-hop graph recall.
4. **Strict Redaction**: Never write API keys, tokens, passwords, cookies, or private keys into any file.
5. **High Signal Density**: Keep cards concise (core thesis, current state, links, open questions); never dump raw logs into `wiki/`.
