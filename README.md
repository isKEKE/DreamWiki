# Personal Memory Hub

**Local-First, Cross-Harness Personal Brain for AI Coding Agents**  
**本地主权、跨 Harness 共享的 AI Agent 个人记忆中枢**

[English](#english) | [中文说明](#中文说明)

---

<a id="english"></a>
## English

### Why This Project Exists

Modern AI coding agents (Antigravity / AGY, Pi Agents, Codex CLI, Claude Code, etc.) are extraordinarily capable at reasoning and executing tools, yet they still suffer from two structural limitations:

1. **Session Amnesia vs. "Raising an Agent"**: Static `AGENTS.md` / `CLAUDE.md` files and error logs only teach an agent *how not to break a repo*. They do not capture *who you are*, *your evolving ideas*, *your mental models*, or *cross-project metaphors*. True personalization happens when you ask a brief, abstract question (e.g., *"Explain always-on agents"*) and the agent spontaneously maps it onto your own ongoing concepts and projects—just like ChatGPT's implicit global memory, without you having to prompt it to search.
2. **Vendor Lock-In of Cloud Memory**: If six months of brainstorming and personal intuition live inside a proprietary cloud chat history, switching models or harnesses resets your relationship to zero.

**Personal Memory Hub** decouples your long-term memory from every vendor harness. It turns your knowledge into a **local, Git-versioned, human-readable Markdown Wiki** hosted on your own lightweight NAS/VPS, paired with a **millisecond hybrid recall engine**, an **offline sleep-time consolidator ("Dream Worker")**, and **ultra-thin client adapters** that plug into any harness.

> **Core Principle**: Plain-text Markdown in Git is the sole Source of Truth. Search indexes are disposable caches. Agent harnesses are interchangeable execution shells.

### Architecture at a Glance

```mermaid
flowchart LR
    subgraph CLIENT["Any Workstation / New PC (Zero Heavy Deps)"]
        H["Harnesses<br/>AGY / Pi / Codex / Claude"]
        HOOK["Thin Hook + Extension<br/>mem_hook.py / memory-hub.ts"]
        H <--> HOOK
    end

    subgraph SERVER["Self-Hosted Memory Hub (Single Lightweight Docker Container)"]
        API["FastAPI + Native MCP (/mcp)<br/>HTTP Recall & Ingest + Dashboard"]
        IDX["Derived Hybrid Index (~6-15ms)<br/>Bilingual FTS5 + Section ONNX + 1-Hop Graph"]
        WIKI["Canonical Markdown Wiki (Git)<br/>L0 index.md · L1 wiki/ · L2 episodes/ · raw/"]
        DREAM["Dream Worker (Sleep-Time Engine)<br/>4-Stage Auto-Consolidation + Scheduler"]
        GIT["Private Git Server (Gitea / GitHub)"]

        API <--> IDX
        API <--> WIKI
        DREAM --> WIKI
        DREAM --> IDX
        WIKI <--> GIT
    end

    HOOK -- "1. SessionStart: GET /l0-index<br/>2. Before Prompt: POST /recall<br/>3. Turn End: async POST /ingest" --> API
    H <-- "On-Demand Deep Read / Write (MCP)" --> API
```

### The 4 Building Blocks

| Component | Role | Implementation |
| :--- | :--- | :--- |
| **1. The Notebook** | Canonical, human-readable, Git-audited memory store | Plain Markdown LLM Wiki (`index.md`, `wiki/`, `episodes/`, `raw/`, `SCHEMA.md`) with bi-temporal YAML frontmatter and `[[wikilinks]]` |
| **2. The Search Engine** | Sub-20ms cross-lingual associative recall (CPU-only) | SQLite FTS5 (ASCII + CJK n-grams) + section-chunked multilingual ONNX embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) + 1-hop wikilink graph diffusion + Quiet Gate |
| **3. The Night-Shift Archivist** | Zero-friction capture & anti-rot consolidation | 4-stage **Dream Worker** (Orientation → Triage → Merge with Existing Cards → Guarded Apply + Git Push + Reindex) triggered daily, by queue threshold, or on demand |
| **4. The Adapters** | Cross-harness Push (implicit) + Pull (explicit) | One unified Python hook (`mem_hook.py`) for AGY & Codex + one TypeScript extension (`memory-hub.ts`) for Pi Agents + Streamable HTTP MCP (`/mcp`) |

### Got a New Computer? Attach Your Brain in 3 Minutes

Assuming your Memory Hub server is already running on your NAS/VPS:

**Windows (PowerShell):**
```powershell
git clone <YOUR_GIT_REPO_URL>/personal-memory-hub.git
cd personal-memory-hub
.\client\install.ps1 -HubUrl "https://memory.example.com" -FallbackUrl "http://192.168.1.100:8788"
```

**Linux / macOS / WSL:**
```bash
git clone <YOUR_GIT_REPO_URL>/personal-memory-hub.git
cd personal-memory-hub
bash ./client/install.sh --hub-url "https://memory.example.com" --fallback-url "http://192.168.1.100:8788"
```

See [docs/04-new-machine-quickstart.md](docs/04-new-machine-quickstart.md) for manual steps and verification.

### Documentation Index (English)

- [01 · Design Philosophy & First Principles](docs/01-design-philosophy.md) — Why static rules & vanilla RAG fail, the 4 memory types, analogical mapping, and how 5 conceptual layers collapse into 4 practical components.
- [02 · Technical Architecture & Diagrams](docs/02-architecture.md) — Complete system diagrams, online recall pipeline, bilingual FTS5 + section-chunked vector math, Quiet Gate, and the 4-stage Dream consolidation pipeline.
- [03 · Server Deployment Guide (NAS / VPS)](docs/03-server-deployment.md) — Setting up the private data repo, least-privilege SSH Deploy Key, Docker Compose, reverse proxy / Tailscale access, and Dream LLM credentials.
- [04 · New Computer Quickstart](docs/04-new-machine-quickstart.md) — Fast onboarding for a fresh Windows/Linux/macOS/WSL machine across AGY, Pi Agents, and Codex CLI.
- [05 · Operations, Tuning & Evolution](docs/05-operations-and-tuning.md) — Threshold calibration, lessons learned from real production runs, Git auditing, backup/rebuild, and importing legacy chat histories.

---

<a id="中文说明"></a>
## 中文说明

### 为什么做这个项目？

现在的 AI Coding Agents（Antigravity / AGY、Pi Agents、Codex CLI、Claude Code 等）推理和工具能力已经极强，但依然存在两个根本痛点：

1. **会话失忆 vs “越养越聪明”**：项目里的 `AGENTS.md`、`.memory/` 和 `.learnings/` 只解决“怎么不把代码改坏”，却不记录**你是谁、你半年来孵化了哪些想法、你的心智模型与术语隐喻**。真正让人惊艳的体验是随口问一句抽象概念（例如“Always-on agents 解释下”），Agent 不需要你提醒，就能自动联系到你过往探讨过的项目与构想来做类比解释。
2. **云端黑盒记忆的厂商锁定**：把半年“养成”的默契锁在某一家云端聊天模式里，换一个工具或模型就瞬间失忆归零。

**Personal Memory Hub** 把个人长期记忆从所有 Harness 中彻底解耦出来：以 **自托管 Git + 纯文本 Markdown Wiki** 作为唯一真相源，配合 **轻量 NAS/VPS 上的毫秒级混合检索引擎**、**离线“梦游”自动整理器（Dream Worker）**，以及 **极薄的跨工具适配器**，实现 **“一处养成，处处懂你，主权 100% 归自己”**。

> **核心铁律**：Git 里的纯文本 Markdown 是唯一真相源；向量与全文索引只是随时可重建的衍生缓存；所有 Agent Harness 只是可随时替换的执行外壳。

### 四大核心零件

1. **笔记本（Markdown Wiki + Git）**：人类可读、Obsidian 可直接逛、Git 可审计回滚。分为 L0 认知底图（`index.md`）、L1 主题与想法卡片（`wiki/`，带双时序 Frontmatter 与 `[[wikilinks]]`）、L2 情景纪要（`episodes/`）和不可变原始归档（`raw/`）。
2. **搜索引擎（纯 CPU 毫秒级三路混合召回）**：SQLite FTS5 中英双模分词 + 段落级多语言本地 ONNX 向量（`paraphrase-multilingual-MiniLM-L12-v2`）+ `[[wikilinks]]` 1-hop 图谱扩散 + 静音门控（过滤“好的”、纯命令与报错堆栈）。在轻量无 GPU 服务器上实测稳态查询仅 **6–15 ms**。
3. **夜班整理员（Dream Worker / 睡眠整理引擎）**：借鉴 Anthropic Auto-Dream 与 Letta Sleep-Time Compute，采用 4 阶段流水线（盘点 → 降噪分诊 → 读取旧卡全文增量合并 → 路径/脱敏/行数硬校验 + 自动 `git commit & push` + 刷新索引）。支持每日定时、队列阈值自动触发以及手动/MCP 触发。
4. **传话筒（跨 Harness 双通道适配器）**：
   - **Push 隐式通道（Hooks / Extension）**：开场递 L0 底图、提问前静默注入高相关 L1 软线索、回合结束异步脱敏采集入队；
   - **Pull 主动通道（Streamable HTTP MCP `/mcp`）**：暴露 `memory_index`、`memory_search`、`memory_read`、`memory_graph`、`memory_write`、`memory_dream` 6 个工具。

### 换了新电脑？3 分钟接回大脑

服务端已经在你的 NAS / VPS 上运行着，新电脑只需拉下本仓库跑一条安装脚本，即可无损合并 AGY、Pi Agents 和 Codex CLI 的全局配置并自动完成连通性验证：

```powershell
# Windows (PowerShell)
git clone <你的仓库地址>/personal-memory-hub.git
cd personal-memory-hub
.\client\install.ps1 -HubUrl "https://memory.example.com" -FallbackUrl "http://192.168.1.100:8788"
```

```bash
# Linux / macOS / WSL
git clone <你的仓库地址>/personal-memory-hub.git
cd personal-memory-hub
bash ./client/install.sh --hub-url "https://memory.example.com" --fallback-url "http://192.168.1.100:8788"
```

### 仓库结构与英文深度文档

- `docs/01-design-philosophy.md` — 设计动机、四类记忆模型、类比锚定与去锁定哲学
- `docs/02-architecture.md` — 完整架构与时序 Mermaid 图、混合检索算法、静音门控与 4 阶段梦游流水线
- `docs/03-server-deployment.md` — NAS/VPS 单容器部署、最小权限 Deploy Key、反向代理与 Dream 模型配置
- `docs/04-new-machine-quickstart.md` — 新电脑 3 分钟快速接入 AGY / Pi / Codex 及排障指南
- `docs/05-operations-and-tuning.md` — 阈值调优、生产踩坑复盘（代理、中文分词、思考链 token 预算）、备份重建与历史聊天导入
- `server/` — 参数化、已脱敏的服务端完整源码、Dockerfile、`docker-compose.example.yaml` 与 `.env.example`
- `wiki-template/` — 空白个人记忆仓初始化模板
- `client/` — 跨工具薄 Hook、Pi 扩展、示例配置与 Windows/Linux 一键安装脚本
