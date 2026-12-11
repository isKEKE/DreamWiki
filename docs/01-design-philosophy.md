# 01 · Design Philosophy & First Principles

## 1. The Core Observation: "Raising an Agent"

When base LLMs converge in raw coding and reasoning capability, **context density about the user** becomes the decisive differentiator.

Two real-world observations motivated this project:

1. **The Implicit Association Moment**: In consumer chat products with global memory, you can start a fresh session and ask a terse conceptual question such as *"Explain always-on agents."* Instead of returning a generic textbook definition, the assistant spontaneously maps the concept onto your own past brainstorms—e.g., connecting *Always-on Runtime* to your persona-agent concept on one branch and your multi-agent pipeline idea on the other. Understanding happens instantly through **Analogical Mapping**: anchoring a new abstract idea onto coordinates that already exist in your personal mental model.
2. **The Private Context Gravity Well**: Even mediocre enterprise assistants become disproportionately useful when wired into an organization's private knowledge graph (emails, docs, architecture history, team decisions). Conversely, a frontier coding agent that wakes up with amnesia every session has to re-learn who you are, how you think, and what you are incubating.

From this follows a practical conclusion: **an AI agent can be "raised" over time**. It becomes dramatically smarter not because its model weights change, but because its representation of *your* ideas, taste, terminology, rejected paths, and active projects compounds every week.

---

## 2. Why Existing Coding-Agent Memory Mechanisms Fall Short

Most coding harnesses already provide project instructions (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`), repo maps (`.memory/`), and self-improvement logs (`.learnings/`, `/learn`). Why do they still fail to produce the "it truly knows me" experience?

Because memory splits into **four distinct categories**, and coding harnesses only cover the first two:

| Memory Category | What It Holds | Typical Coding-Harness Tool | Status Before This Hub |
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

To escape vendor lock-in while reproducing—and improving upon—implicit global memory, Personal Memory Hub synthesizes ideas from five leading 2025–2026 agent memory paradigms:

| Paradigm / Project | Idea Adopted | Trade-Offs Avoided |
| :--- | :--- | :--- |
| **Karpathy LLM Wiki** | Immutable `raw/` archive + LLM-compiled `wiki/` + `index.md` + `log.md` + `SCHEMA.md` in plain Markdown | Pure grep-only search (weak on cross-lingual semantic analogy) |
| **OpenViking (L0/L1/L2)** | Progressive disclosure: compact L0 worldview index -> L1 topical cards -> L2 full episodes/raw logs | Heavy dedicated virtual-FS server stack for a single-user setup |
| **Graphiti (Zep)** | Bi-temporal metadata (`valid_from`, `updated`, `superseded_by`) so evolving opinions do not silently corrupt history | Running a heavy external graph database (Neo4j/FalkorDB) for a personal brain |
| **Anthropic Auto-Dream & Letta Sleep-Time Compute** | Asynchronous 4-stage offline consolidation (Orientation -> Gather -> Consolidate -> Prune & Reindex) during idle hours | Doing heavy LLM synthesis synchronously on the hot interaction path |
| **Local Hybrid Search (QMD / SQLite FTS5 + ONNX)** | Local-first, zero-cloud hybrid keyword + semantic retrieval over Markdown files | Running slow CPU cross-encoder rerankers or LLM query expansion inside latency-sensitive pre-prompt hooks |

### Collapsing Complexity into 4 Concrete Components

In day-to-day operation, the entire design reduces to **four simple, orthogonal parts**:

1. **The Notebook (Canonical Source of Truth)**: A private Git repository of plain Markdown files (`personal-memory`). Human-readable, editable in Obsidian or any editor, auditable via `git diff`, and completely independent of any AI vendor or database.
2. **The Search Engine (Disposable Derived Cache)**: A fast local hybrid index (bilingual SQLite FTS5 + section-chunked multilingual ONNX embeddings + 1-hop `[[wikilink]]` graph diffusion) running in memory on a lightweight 24x7 home server/VPS. If deleted, it rebuilds from the Markdown repo in ~1–2 seconds.
3. **The Night-Shift Archivist (Dream Worker)**: A scheduled background worker that reads raw captured conversation turns from an inbox queue, filters noise, merges durable insights into existing cards or creates new ones, updates `index.md`, commits and pushes to Git, and refreshes the index.
4. **The Adapters (Dual-Channel Push + Pull)**: Ultra-thin harness hooks/extensions (Push: L0 on start, top-K soft hints before prompts, async capture on stop) paired with a standard Streamable HTTP MCP endpoint (Pull: deep reads, explicit graph traversal, immediate writes, manual dream trigger).

---

## 4. Non-Negotiable Design Rules

1. **Git Markdown is the Sole Source of Truth**: Databases, embeddings, and queues are ephemeral; your Markdown repository is forever.
2. **Zero Blocking on the Hot Path**: Client hooks enforce strict short timeouts (500–800 ms) and degrade silently to `{}` if the server is unreachable. Your coding flow must never stall because of memory infrastructure.
3. **Soft Hints, Never Bossy Orders**: Implicitly recalled snippets are framed as optional context hints—models are instructed to weave them in naturally only when helpful, and ignore them during routine debugging.
4. **Two-Way Hygiene (Quiet Gate + Redaction)**: Low-signal inputs (greetings, shell commands, stack traces) skip recall; outbound captures and Dream writes pass through credential redaction before touching disk or Git.
5. **Global Brain, Scoped Knowledge**: Adapters install globally on every workstation rather than tying to a single workspace. Cards carry a `scope` (`global`, `incubator`, or `project:<name>`) so your sandbox brainstorming and isolated production repos coexist cleanly without polluting each other.
