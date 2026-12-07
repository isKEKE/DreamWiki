<div align="center">

# Personal Memory Hub

**本地优先、跨 Harness 共享的个人记忆中枢，让每一个 AI Coding Agent 都拥有持续演进的私人大脑。**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](server/Dockerfile)
[![MCP: Streamable HTTP](https://img.shields.io/badge/MCP-Streamable%20HTTP-059669.svg)](#mcp-工具列表)
[![Recall: ~10ms CPU](https://img.shields.io/badge/Recall-~10ms%20纯CPU-6366F1.svg)](#系统架构)
[![Storage: Git + Markdown](https://img.shields.io/badge/Source%20of%20Truth-Git%20%2B%20Markdown-111827.svg)](#系统架构)

[English](README.md) · **简体中文**

[项目背景](#为什么需要-personal-memory-hub) · [系统架构](#系统架构) · [快速开始](#快速开始) · [支持的工具](#支持的-harness) · [MCP 工具](#mcp-工具列表) · [深度文档](#完整文档)

</div>

---

## 为什么需要 Personal Memory Hub？

当下的 AI Coding Agent 在代码推理与工具执行上已经非常强大，但在长期个人协作中依然存在两个核心断层：

1. **项目规范文档 ≠ 个人全局记忆**。`AGENTS.md`、`CLAUDE.md` 和 `.learnings/` 记录的是工程规范和避坑约束，而不是你的思维习惯、孵化中的点子、跨项目心智模型与长期偏好。缺乏隐式联想时，你在新会话里随口问一句 *“解释下 Always-on agents”*，得到的往往是千篇一律的教科书定义，而不是把它自动映射到你正在构思的个人项目上来解释。
2. **云端全局记忆带来深度厂商锁定**。把几个月积累的灵感与默契锁在单一厂商的云端黑盒记忆里，一旦切换工具或模型，长期“养成”的默契就会瞬间归零。

**Personal Memory Hub** 将个人长期记忆从所有 Agent Harness 中彻底剥离出来：你的知识以**纯文本 Markdown Wiki 存于私有 Git 仓库**，由一个**轻量自托管单容器服务**提供毫秒级混合召回，由**离线“梦游”整理器（Dream Worker）**自动消化沉淀日常对话，并通过**极薄适配器**统一接入 **Antigravity (AGY)、Pi Agents 与 Codex CLI**。

| 能力对比 | 静态项目文档（`AGENTS.md`） | 厂商云端记忆 | **Personal Memory Hub** |
| :--- | :---: | :---: | :---: |
| 人类可读与 Git 版本审计 | 是 | 否（黑盒） | **是（纯文本 Markdown Wiki）** |
| 提问前隐式跨概念联想 | 否 | 是 | **是（纯 CPU 约 6–15 ms）** |
| 跨多套 Harness 与多模型共享 | 部分 | 否（厂商锁定） | **是（AGY / Pi / Codex / MCP）** |
| 离线睡眠自动整理与去重 | 否 | 不可审计 | **是（每次变更可见 `git diff`）** |
| 新设备零重依赖快速接入 | 不适用 | 需账号登录 | **是（单条命令完成接入）** |

> **核心设计原则**：Git 里的纯文本 Markdown 是唯一的真相源（Source of Truth）；向量与全文索引只是随时可重建的衍生缓存；所有 Agent Harness 都是可随时替换的执行外壳。

---

## 核心特性

- **本地主权与轻量微本体**：所有记忆卡片均为兼容 Obsidian 的标准 Markdown，携带双时序 YAML Frontmatter（`valid_from`、`updated`、`superseded_by`）、`[[wikilinks]]` 以及 **7 种动作语义有向谓词边**（`depends_on`、`implements`、`governs`、`evolves_from`、`supersedes`、`inspires`、`relates_to`）。
- **纯 CPU ~10–20 ms 双语混合 + `numpy` PPR 多跳联想**：融合中英双模 SQLite FTS5、段落级多语言 ONNX 向量（`paraphrase-multilingual-MiniLM-L12-v2`）与加权有向 **Personalized PageRank（PPR）** 多跳扩散（纯 `numpy` 仅 ~0.5 ms），输出可解释跨卡片路径，无需图数据库或 GPU。
- **暗色光学玻璃交互式知识星图 UI**：内置零外部 CDN 的 60fps Canvas 知识星图（`/`），支持实时输入查询触发 PPR 多跳光点粒子脉冲、按分类与谓词边一键过滤、右侧滑出 Markdown 与 2-Hop 关系检查器、Quick-Clip 速记与 Dream 控制台。
- **内置轻量连接器**：同容器内置 Gitea 仓库增量同步（`/connectors/gitea/sync`）与网页/灵感 Quick-Clip（`/connectors/clip` + `memory_clip` MCP 工具）。
- **Push + Pull 双通道接入**：
  - **Push 隐式通道（Hooks / Extension）**：会话启动注入精炼的 L0 认知底图；提问前经静音门控与分数阈值过滤后静默注入高相关软线索；回合结束异步脱敏采集入队。
  - **Pull 主动通道（Streamable HTTP MCP）**：原生 `/mcp` 端点支持按需深读全文、图谱遍历、即时写入与手动触发整理。
- **四阶段离线“梦游”整理（Dream Worker）**：支持每日定时、队列累积阈值及手动触发，兼容任意 OpenAI-Compatible 模型接口（如 DeepSeek、OpenAI、Gemini 或本地 Ollama/llama.cpp）。自动过滤噪音、先读取旧卡片全文再做增量合并、通过路径/行数/脱敏硬校验后自动 `git commit & push` 并刷新索引。
- **多端即插即用**：服务端只需部署一个轻量 Docker 容器（NAS / 家庭服务器 / VPS 均可）；任意 Windows、macOS、Linux 或 WSL 终端运行一条安装脚本即可接入同一颗大脑，客户端零模型下载、零重型依赖。

---

## 系统架构

```mermaid
flowchart LR
    subgraph CLIENT["任意工作终端（Windows / macOS / Linux / WSL）"]
        H["Agent Harnesses<br/>Antigravity · Pi Agents · Codex CLI"]
        A["极薄客户端适配器（零重依赖）<br/>mem_hook.py · memory-hub.ts"]
        H <--> A
    end

    subgraph HUB["自托管 Memory Hub（单 Docker 容器 · :8788）"]
        API["FastAPI 服务 + 原生 MCP (/mcp)<br/>REST 召回/采集 + 交互星图 UI + 连接器"]
        IDX["可重建混合索引（~10-20ms）<br/>双语 FTS5 · 段落 ONNX · 有向 numpy PPR"]
        WIKI["规范 Markdown Wiki（Git 真相源）<br/>L0 index.md · L1 wiki/ · L2 episodes/ · raw/"]
        DREAM["Dream Worker（四阶段睡眠整理）<br/>分诊 · 增量合并 · 安全护栏 · Git Push"]
        GIT["私有 Git 服务<br/>(Gitea / GitHub / GitLab)"]

        API <--> IDX
        API <--> WIKI
        DREAM --> WIKI
        DREAM --> IDX
        WIKI <--> GIT
    end

    A -- "SessionStart: GET /l0-index<br/>提问前: POST /recall<br/>回合结束: 异步 POST /ingest" --> API
    H <-- "按需主动工具调用（Streamable HTTP MCP）" --> API
```

### 四大核心组件

| 组件 | 职责 | 技术实现 |
| :--- | :--- | :--- |
| **1. 规范 Wiki 仓库** | 永久持久化、人类可读可编辑的真相源 | 私有 Git 仓库（`index.md`、`wiki/`、`episodes/`、`raw/`、`SCHEMA.md`） |
| **2. 混合 + PPR 索引** | 随时可删可重建的毫秒级多跳引擎 | SQLite FTS5 + `fastembed` ONNX（`multilingual-MiniLM-L12-v2`）+ 7 谓词 `numpy` PPR 图谱 |
| **3. Dream Worker** | 零摩擦异步蒸馏、合并与防腐烂引擎 | 4 阶段睡眠整理流水线 + 硬校验护栏 + 自动 Git 提交推送 |
| **4. 跨端薄适配器** | 跨 Harness 的隐式推送与主动深挖桥梁 | 仅依赖标准库的 Python Hook（`mem_hook.py`）+ Pi TypeScript 扩展 + `/mcp` |

---

## 快速开始

整套部署只需两步：**部署一次服务端**，随后可在**任意数量的电脑或 WSL 终端上快速接入**。

### 第一步：部署服务端（家庭服务器 / NAS / VPS）

1. 在你的私有 Git 平台（Gitea / GitHub / GitLab）创建一个**私有仓库**（例如 `personal-memory`），使用 [`wiki-template/`](wiki-template/) 初始化目录结构。
2. 为该私有仓库生成一把**仅限单仓可写**的 SSH Deploy Key（最小权限原则）。
3. 将 [`server/`](server/) 部署到目标主机，基于 [`server/.env.example`](server/.env.example) 创建 `.env` 并启动容器：

```bash
cp server/.env.example .env
chmod 600 .env
# 编辑 .env：配置 GIT_REMOTE_URL、DREAM_API_BASE、DREAM_MODEL 与 DREAM_API_KEY
docker compose -f server/docker-compose.example.yaml up -d --build
```

验证服务与本地 Embedding 模型加载就绪（`embed_status: "ready"`）：

```bash
curl -s http://<SERVER_IP>:8788/health
```

> 完整的服务端搭建、SSH Deploy Key 绑定、反向代理与 Tailscale 内网访问说明，请参考 [docs/03-server-deployment.md](docs/03-server-deployment.md)。

### 第二步：在任意电脑上接入客户端

在任意 Windows、macOS、Linux 或 WSL 终端克隆本仓库并执行安装脚本。脚本会自动**无损合并**全局配置（不会覆盖你已有的其他 MCP 服务或 Hooks），并在结束时自动测试与服务端的连通性。

**Windows（PowerShell）：**
```powershell
git clone https://github.com/<your-org>/personal-memory-hub.git
cd personal-memory-hub
.\client\install.ps1 -HubUrl "https://memory.example.com" -FallbackUrl "http://192.168.1.100:8788"
```

**Linux / macOS / WSL：**
```bash
git clone https://github.com/<your-org>/personal-memory-hub.git
cd personal-memory-hub
bash ./client/install.sh --hub-url "https://memory.example.com" --fallback-url "http://192.168.1.100:8788"
```

> 客户端从 `~/.memory-hub.json` 读取服务地址与召回阈值，并强制执行短超时（500–800 ms）与静默降级——即使网络断开或服务端重启，也绝不会阻塞日常开发。详见 [docs/04-new-machine-quickstart.md](docs/04-new-machine-quickstart.md)。

---

## 支持的 Harness

| Harness | 开场注入 L0 底图 | 提问前隐式召回 | 回合结束异步采集 | 主动 MCP 工具 |
| :--- | :--- | :--- | :--- | :--- |
| **Antigravity (AGY)** | `SessionStart`（`hooks.json`） | `PreInvocation`（单轮去重） | `Stop`（`hooks.json`） | `mcp_config.json`（`/mcp`） |
| **Pi Agents** | `session_start` + `before_agent_start` | `before_agent_start`（`systemPrompt`） | `agent_end` + `agent_settled` | `mcp.json`（`/mcp`） |
| **Codex CLI** | `SessionStart`（`hooks.json`） | `UserPromptSubmit`（`hooks.json`） | `Stop`（`hooks.json`） | `config.toml`（`/mcp`） |
| **其他 MCP 客户端** | 调用 `memory_index` | 调用 `memory_search` | 调用 `memory_write` | Streamable HTTP `/mcp` |

---

## MCP 工具列表

服务端在 `POST /mcp` 原生实现了 MCP Streamable HTTP（`2025-03-26`）协议，提供 7 个核心工具：

| 工具名 | 功能说明 |
| :--- | :--- |
| `memory_index` | 读取精炼的 L0 全局认知底图（`index.md`）。 |
| `memory_search` | 执行混合语义 + 关键词 + 加权有向 `numpy` PPR 多跳检索。 |
| `memory_read` | 按 `slug` 或路径读取完整 Markdown 卡片正文及有向出边/入边。 |
| `memory_graph` | 查看单张卡片的有向谓词关系与 2-Hop PPR 邻域，或获取全图统计。 |
| `memory_write` | 新建或更新一张 Wiki 卡片（支持有向 `relations`），自动写 `log.md`、刷索引并推送 Git。 |
| `memory_dream` | 查看 Dream Worker 状态、测试 LLM 连通性、预览（`dry_run`）、触发整理或同步 Gitea（`gitea_sync`）。 |
| `memory_clip` | 快速剪藏网页 URL（自动抓取可读正文）、摘录或灵感批注写入 Inbox。 |

---

## 仓库目录结构

```text
personal-memory-hub/
├── README.md                           # 英文主 README
├── README.zh-CN.md                     # 简体中文 README（本文档）
├── LICENSE                             # MIT 开源协议
├── docs/
│   ├── 01-design-philosophy.md         # 设计哲学、四类记忆模型与架构取舍（EN）
│   ├── 02-architecture.md              # 全景 Mermaid 图、混合检索公式与四阶段梦游流程（EN）
│   ├── 03-server-deployment.md         # Docker 部署、Deploy Key 与内网反代指南（EN）
│   ├── 04-new-machine-quickstart.md    # 多终端与新机器快速接入及排障（EN）
│   └── 05-operations-and-tuning.md     # 阈值校准、生产踩坑复盘、灾难重建与历史导入（EN）
├── server/
│   ├── Dockerfile                      # 单容器 Python 3.12 镜像定义
│   ├── requirements.txt
│   ├── indexer.py                      # 双语 FTS5 + 段落 ONNX + 7 谓词 numpy PPR + 静音门控
│   ├── connectors.py                   # 轻量 Gitea 增量同步与网页/灵感 Quick-Clip 连接器
│   ├── dream_worker.py                 # 四阶段离线睡眠整理器 + 有向谓词输出 + 峰谷半价调度
│   ├── server.py                       # FastAPI REST 接口 + Streamable HTTP MCP + 连接器 + 星图入口
│   ├── static/index.html               # 零 CDN 60fps 暗色光学玻璃交互式知识星图前端
│   ├── docker-compose.example.yaml     # 参数化 Compose 模板
│   └── .env.example                    # 参数化环境变量模板
├── wiki-template/                      # 私有个人记忆仓初始化模板
└── client/
    ├── mem_hook.py                     # 零依赖统一 Hook 适配器（AGY & Codex）
    ├── pi/memory-hub.ts                # Pi Agents 全局扩展
    ├── configs/                        # 各 Harness 参考配置示例
    ├── install.ps1                     # Windows 新机一键安装脚本
    └── install.sh                      # Linux / macOS / WSL 新机一键安装脚本
```

---

## 完整文档

详细架构设计、算法细节与运维手册均以英文编写，位于 [`docs/`](docs/)：

1. **[01 · Design Philosophy & First Principles](docs/01-design-philosophy.md)** — 剖析传统项目规则与普通 RAG 的结构性盲区，以及如何把五大记忆范式收敛成四个极简零件。
2. **[02 · Technical Architecture & Diagrams](docs/02-architecture.md)** — 完整系统拓扑图、在线召回时序图、双语分词与段落级向量打分、静音门控及四阶段梦游流水线。
3. **[03 · Server Deployment Guide](docs/03-server-deployment.md)** — 在 NAS / VPS 上从零部署单容器服务、最小权限 Deploy Key、模型接入与私网边界配置。
4. **[04 · Workstation Onboarding](docs/04-new-machine-quickstart.md)** — 新电脑与多终端快速接入清单，含桌面代理拦截与 TLS 排障建议。
5. **[05 · Operations, Tuning & Lessons Learned](docs/05-operations-and-tuning.md)** — 实测调优复盘（段落切片、`0.52` 阈值、思考模型 `max_tokens` 预算）、Git 审计回滚、索引重建及旧云端聊天历史迁移方案。

---

## 安全与隐私边界

- **仅限私网边界**：服务端应仅绑定至局域网 / Tailscale / WireGuard 网卡，或置于限定私网白名单的反向代理之后；切勿在无强认证情况下将 `8788` 端口直接暴露到公网。
- **最小权限 Git 凭据**：始终为私有 `personal-memory` 仓库生成专属 SSH Deploy Key，避免在容器内使用全局账号 Token。
- **全链路自动脱敏**：`/ingest` 采集接口与 Dream Worker 写入前均会自动抹除常见 API Key、Bearer Token、密码与私钥片段，防止凭据误入 Git。
- **AI 写入硬护栏**：Dream Worker 禁止删除已有卡片、禁止越界写目录，并自动拦截异常截断或超行的 `index.md` 覆盖。

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
