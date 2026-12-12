<div align="center">

# DreamWiki

**本地优先、跨 Harness 共享的个人记忆中枢（Personal Memory Hub），让每一个 AI Coding Agent 都拥有持续演进的私人大脑。**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](server/Dockerfile)
[![MCP: Streamable HTTP](https://img.shields.io/badge/MCP-Streamable%20HTTP-059669.svg)](#mcp-工具列表)
[![Recall: ~10ms CPU](https://img.shields.io/badge/Recall-~10ms%20纯CPU-6366F1.svg)](#系统架构)
[![Storage: Git + Markdown](https://img.shields.io/badge/Source%20of%20Truth-Git%20%2B%20Markdown-111827.svg)](#系统架构)
[![Ko-fi: 投喂评测风洞](https://img.shields.io/badge/Ko--fi-%E6%8A%95%E5%96%82%E8%AF%84%E6%B5%8B%E9%A3%8E%E6%B4%9E-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/keke9527)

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

- **本地主权与轻量微本体**：所有记忆卡片均为兼容 Obsidian 的标准 Markdown，统一采用 `yaml.safe_dump` 安全序列化 Frontmatter，携带双时序字段（`valid_from`、`updated`、`superseded_by`）、**Trust × Volatility 认知治理字段**（`trust`、`volatility`、`verified_at`）、`[[wikilinks]]` 以及 **7 种动作语义有向谓词边**（`depends_on`、`implements`、`governs`、`evolves_from`、`supersedes`、`inspires`、`relates_to`）。
- **双层无损主权记忆与分布式单空间向量引擎（v4.0）**：
  - **卡片命中段落直出（Section-Level Recall）**：保留每张卡片所有 `## Section` 原文，`/recall` 直接返回最命中的具体段落正文（`matched_section`），彻底告别只截卡片头 340 字的读端盲区。
  - **L3 冷层零失忆检索与 L1 主权隔离**：`/ingest` 实时将当天未 Dream 对话写入 `raw_pending` 索引（消灭 ~18 小时白天失忆窗），并对 `raw/YYYY-MM/*.jsonl` 与 `inbox/archive/` 按带 `[日期 | harness | workspace]` 上下文信封的 Turn-Pair 滑窗切片（绝不截断长回复）。默认隐式召回（`include_raw="auto"`）严格遵循 L1 卡片最高主权：强 L1 命中时压制历史冷层避免旧决策反噬；仅在 L1 命中不足时补 1–2 条带“未经核验、冲突服从上层卡片”降权标签的 L3 原文，并提供 `POST /raw/search` 与第 11 个 MCP 工具 `memory_search_raw` 显式深挖。
  - **同模型单空间双算力故障转移与向量持久化**：新增 `server/embeddings.py`，支持有序 `EMBED_ENDPOINTS`（例如本机 Windows RTX 4060Ti 300ms 熔断 / 30s 冷却恢复 → NAS 24/7 CPU 同模型 `qwen3-embed-nas` 兜底，统一 `Qwen3-Embedding-0.6B-Q8_0.gguf` + `--pooling last`）、SQLite `float16` 向量持久化增量表（容器重启零重算）、非对称 `Instruct/Query` 前缀、模型画像余弦校准 + RRF 抗漂移融合，以及 `fastembed` 开源单容器零配置默认回退；随仓提供 `client/embed-win/` Windows 无感自启、显存让渡切换与跨端余弦一致性校验脚本（`cosine > 0.999`）。
- **零负担自愈认知治理引擎（v3.0 → v4.0）**：
  - **平滑时间衰减 + 按需 JIT 核验（消灭定期人工巡检）**：按 `Trust × Volatility` 区分卡片信任度（`T3`/`T2`/`T1`）与易变性（`V0`/`V1`/`V2`）。`timeless`/`evolving` 永久保持 `1.0x`（休假不失忆）；仅对 `volatile` 外部结论应用平滑指数衰减（半衰期 `VOLATILE_HALF_LIFE_DAYS=90`、温和下限 `VOLATILE_DECAY_FLOOR=0.75` 永不归零），超期卡在 `/recall` 输出 **按需 JIT 核验指引**，由当下主 Agent 按需查证文档或将其降级为待验证先验，无需人工定期巡检。
  - **Dream 夜间自动新陈代谢与写时断链校验**：合并阶段自动检索高相似冲突旧卡生成 `supersedes` / 演进记录；本人实质更新自动刷新 `verified_at`；Stage 4 写卡前确定性校验并剪枝悬空 `[[wikilink]]` 与 `relations` 目标（保留代码块示例），消除长周期熵增断链。
  - **分级 Quarantine 隔离护栏**：外部剪藏（`T1`）与 `wiki/profile/*` 始终进入 `/data/index/quarantine/` 并附启发式注入风险标记；`index.md` 采用四重门禁分级放行——纯增量追加且无删卡行、改动占比 ≤ `INDEX_AUTO_PASS_MAX_CHANGE_RATIO`（默认 `0.20`）且零注入风险时自动落盘（长期不开星图 L0 底图也不会冻结），删卡/大改/高风险仍强制拦截进隔离审阅。
  - **可选快捷复核与时龄审计**：保留 `POST /cards/{slug}/verify` 作为低干扰可选捷径；`GET /audit/stale` 列出带实时 `freshness_factor` 的陈旧易变卡。
- **纯 CPU ~10–20 ms 双语混合 + 增量向量 + `numpy` PPR 多跳联想**：融合中英双模 SQLite FTS5（含小语料负 IDF 防反转的有符号 BM25 归一化、`eligible_slugs` 预过滤与跨 FTS5/PPR 的项目级 `episodes/` 作用域隔离）、按卡片 `sha256` 指纹增量缓存的段落级 ONNX 向量（单卡写入仅重算变更卡片，较全量重建提速 >20x；`POST /reindex?full=true` 支持强制全量重建）、平滑时效加权与加权有向 **Personalized PageRank（PPR）** 多跳扩散（纯 `numpy` 仅 ~0.5 ms），无需图数据库或 GPU。
- **因果能力回归验证台与独立四层反向审计（v3.1+）**：在 [`eval/`](eval/) 提供零新增第三方依赖的独立验证风洞（`python -m eval.cli run | replay | diff | audit | longmemeval | matrix`），支持物理隔离空脑沙盒（零 Git 远端、绝不碰个人记忆仓与宿主机配置）、虚拟时钟（`as_of_date`）跨月时间压缩、7 套全公开虚构角色 L2 正/负向剧本、LongMemEval-S 精选 30 题分层切片适配器、实时美元硬预算熔断（`--max-budget-usd`，含 thinking token 计费）、五大家族实弹矩阵编排与零 Dream `Frozen Brain Replay`、一次性只读 Docker `agy -p` 消费探针、内容寻址脱敏因果证据包（`E1`–`E6`）、无状态四层反向审计器（`VERIFIED` / `CONTESTED` / `INVALID`）以及 `eval/baselines/` 仅收录 `VERIFIED` 运行的脱敏聚合基线。
- **暗色光学玻璃交互式知识星图 UI（v4.0）**：内置零外部 CDN 的 60fps Canvas 知识星图（`/`，支持 `UI_LOCALE=en|zh-CN` 自动双语），支持实时 PPR 光点粒子脉冲、活跃 Embedding 端点与 L3 冷层计数状态栏、客观的陈旧 `V2` 观测时龄环与衰减标尺（`freshness_factor`）、`T1` 外部空心微光环、顶栏按需出现的 `⚠ 待审 N` 胶囊与光学玻璃审阅弹窗（为 0 时自动隐藏）以及左下角 `◷ 外部时龄观测` 快捷过滤。
- **工程与安全加固**：统一 Git `RLock` 互斥锁消除 `.git/index.lock` 并发冲突；可选 `MEMORY_API_TOKEN` Bearer 鉴权中间件（留空保持私网免鉴权直连，非空时保护写接口、`/dream/*`、`/connectors/*`、`/quarantine/*`、`/reindex` 与 `/mcp`，`GET /health` 保持可探活）；`/connectors/clip` SSRF 防护（仅允许 `http/https`、含重定向复检拦截内网/回环/链路本地/CGNAT IP、响应体硬上限 2MB）；跨目录同名 slug 冲突保护（409）；`ARCHIVE_RAW_TO_GIT` 原始对话入库开关。
- **Push + Pull 双通道接入**：
  - **Push 隐式通道（Hooks / Extension）**：会话启动注入精炼的 L0 认知底图；提问前经静音门控与分数阈值过滤后静默注入带认知降级提示的软线索；回合结束异步脱敏采集入队。
  - **Pull 主动通道（Streamable HTTP MCP）**：原生 `/mcp` 端点提供 11 个工具（新增 `memory_search_raw` 支持 L3 冷层原文按日期/项目精准溯源），覆盖深读全文、原文深挖、图谱遍历、即时写入、隔离审阅、老化审计、卡片复核与按需整理；Pi 扩展同步支持 `Bearer Token` 鉴权透传。
- **四阶段离线“梦游”整理（Dream Worker）**：支持峰谷半价/周末高频定时及手动触发，兼容任意 OpenAI-Compatible 模型接口（支持 `DREAM_TRIAGE_MODEL` / `DREAM_CONSOLIDATE_MODEL` 分层路由、`DREAM_REASONING_EFFORT` 与 `DREAM_API_PROXY`）。内置防回音室与防注入护栏，禁止将 Assistant 未经用户核实的推测自动标为 `user_verified`/`validated`。
- **多端即插即用**：服务端只需部署一个轻量 Docker 容器（NAS / 家庭服务器 / VPS 均可）；任意 Windows、macOS、Linux 或 WSL 终端运行一条安装脚本即可接入同一颗大脑。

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
git clone https://github.com/isKEKE/DreamWiki.git
cd DreamWiki
.\client\install.ps1 -HubUrl "https://memory.example.com" -FallbackUrl "http://192.168.1.100:8788"
```

**Linux / macOS / WSL：**
```bash
git clone https://github.com/isKEKE/DreamWiki.git
cd DreamWiki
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

服务端在 `POST /mcp` 原生实现了 MCP Streamable HTTP（`2025-03-26`）协议，提供 10 个核心工具：

| 工具名 | 功能说明 |
| :--- | :--- |
| `memory_index` | 读取精炼的 L0 全局认知底图（`index.md`）。 |
| `memory_search` | 执行混合语义 + 关键词 + 加权有向 `numpy` PPR 多跳检索（含认识论降级提示）。 |
| `memory_read` | 按 `slug` 或路径读取完整 Markdown 卡片正文、`trust/volatility` 状态及有向出边/入边。 |
| `memory_graph` | 查看单张卡片的有向谓词关系与 2-Hop PPR 邻域，或获取全图统计。 |
| `memory_write` | 新建或更新一张 Wiki 卡片（安全 YAML、有向 `relations` 与 `trust`/`volatility`），增量刷索引并推送 Git。 |
| `memory_dream` | 查看 Dream Worker 状态、测试 LLM 连通性、预览（`dry_run`）、触发整理或同步 Gitea（`gitea_sync`）。 |
| `memory_clip` | 快速剪藏经 SSRF 防护的网页 URL、摘录或灵感批注并送入 Quarantine 待审队列（不直接污染 `wiki/`）。 |
| `memory_quarantine` | 列出、批准或丢弃待审 Quarantine 条目（外部剪藏与高影响面 `index.md` / `wiki/profile/*` Diff 提案）。 |
| `memory_verify_card` | 一键复核卡片：刷新 `verified_at` 为今日并提升 `trust: user_verified`（正文与 `relations:` 原样保留）。 |
| `memory_audit_stale` | 列出超过 `VOLATILE_STALE_DAYS`（默认 60 天）的易变老化卡片。 |

---

## 仓库目录结构

```text
DreamWiki/
├── README.md                           # 英文主 README
├── README.zh-CN.md                     # 简体中文 README（本文档）
├── LICENSE                             # MIT 开源协议
├── docs/
│   ├── 01-design-philosophy.md         # 设计哲学、四类记忆模型与架构取舍（EN）
│   ├── 02-architecture.md              # 全景 Mermaid 图、混合检索公式与四阶段梦游流程（EN）
│   ├── 03-server-deployment.md         # Docker 部署、Deploy Key 与内网反代指南（EN）
│   ├── 04-new-machine-quickstart.md    # 多终端与新机器快速接入及排障（EN）
│   ├── 05-operations-and-tuning.md     # 阈值校准、生产踩坑复盘、灾难重建与历史导入（EN）
│   └── 06-causal-eval-harness.md       # 因果能力回归验证台与四层反向审计协议（EN）
├── eval/
│   ├── scenarios/                      # 7 套全公开零隐私 L2 时间轴剧本（正向能力 × 负向护栏）
│   ├── datasets/ & matrices/           # LongMemEval-S 30 题分层切片适配器与五大家族预算封顶矩阵配置
│   ├── baselines/                      # 仅采纳 VERIFIED 证据包自动导出的脱敏聚合里程碑基线（v3.1-wave2-summary.*）
│   ├── docker/ & docker_probe.py       # 一次性只读 Docker `agy -p` 隔离消费探针（零宿主机配置挂载）
│   ├── budget.py / matrix.py / ...     # 实时硬预算熔断、空脑沙盒、虚拟时钟、冻结重放与统一 CLI
│   ├── auditor.py                      # 独立四层反向审计器（L1–L4 -> VERIFIED / CONTESTED / INVALID）
│   └── tests/                          # 全离线回归、熔断止损、容器隔离与防篡改抓包测试套件
├── server/
│   ├── Dockerfile                      # 单容器 Python 3.12 镜像定义
│   ├── requirements.txt
│   ├── indexer.py                      # 安全 YAML、双语 FTS5、增量 sha256 ONNX、7 谓词 PPR、认识论降级召回
│   ├── quarantine.py                   # 隔离待审队列、启发式提示词注入风险检测与 Diff 生成器
│   ├── connectors.py                   # Gitea 增量同步与 SSRF 防护 Quick-Clip（2MB 上限 -> Quarantine）
│   ├── dream_worker.py                 # 四阶段整理器、分层模型路由、防回音室与核心文件隔离护栏
│   ├── server.py                       # FastAPI REST、可选 Bearer 鉴权、Git 互斥锁、10 个 MCP 工具与星图入口
│   ├── static/index.html               # 零 CDN 60fps 暗色光学玻璃星图前端（双语、老化环与审阅弹窗）
│   ├── tests/test_dreamwiki_v25.py     # v2.5 工程加固、SSRF、鉴权、隔离队列与 MCP 回归测试集
│   ├── tests/test_dreamwiki_v30.py     # v3.0 平滑衰减、JIT 召回、Dream 自动新陈代谢与 index 分级放行回归测试集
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

> **测试与因果能力回归验证**：除服务端单测（`server/tests/`）外，[`eval/`](eval/) 提供物理隔离、支持虚拟时钟压缩的因果能力回归验证台（`python -m eval.cli run | replay | diff | audit | longmemeval | matrix`），内置 7 套公开 L2 剧本、LongMemEval-S 30 题分层切片、`--max-budget-usd` 实时计费硬熔断、五大家族矩阵与 Docker `agy -p` 隔离探针、Frozen Brain Replay、独立四层反向审计器，以及仅收录 `VERIFIED` 结果的脱敏基线输出（`eval/baselines/v3.1-wave2-summary.md`）。详见 [06 · Causal Capability Regression & Reverse-Audit Harness](docs/06-causal-eval-harness.md)。

---

## 完整文档

详细架构设计、算法细节与运维手册均以英文编写，位于 [`docs/`](docs/)：

1. **[01 · Design Philosophy & First Principles](docs/01-design-philosophy.md)** — 剖析传统项目规则与普通 RAG 的结构性盲区，以及如何把五大记忆范式收敛成四个极简零件。
2. **[02 · Technical Architecture & Diagrams](docs/02-architecture.md)** — 完整系统拓扑图、在线召回时序图、双语分词与段落级向量打分、静音门控及四阶段梦游流水线。
3. **[03 · Server Deployment Guide](docs/03-server-deployment.md)** — 在 NAS / VPS 上从零部署单容器服务、最小权限 Deploy Key、模型接入与私网边界配置。
4. **[04 · Workstation Onboarding](docs/04-new-machine-quickstart.md)** — 新电脑与多终端快速接入清单，含桌面代理拦截与 TLS 排障建议。
5. **[05 · Operations, Tuning & Lessons Learned](docs/05-operations-and-tuning.md)** — 实测调优复盘（段落切片、`0.52` 阈值、思考模型 `max_tokens` 预算）、Git 审计回滚、索引重建及旧云端聊天历史迁移方案。
6. **[06 · Causal Capability Regression & Reverse-Audit Harness](docs/06-causal-eval-harness.md)** — 物理隔离空脑风洞、虚拟时钟（`as_of_date`）、7 套公开 L2 剧本、实时硬预算熔断、LongMemEval-S 30 题切片、五大家族矩阵与 Docker `agy -p` 隔离探针、Frozen Brain Replay、四层反向审计及 `eval/baselines/` 脱敏基线。

---

## 安全与隐私边界

- **私网免摩擦 + 可选公网 Bearer 鉴权**：私网 / Tailscale / WireGuard 环境下保持 `MEMORY_API_TOKEN=` 留空即可零摩擦直连；若需在共享或公网反代后暴露，设置 `MEMORY_API_TOKEN` 后所有写接口及 `/dream/*`、`/connectors/*`、`/quarantine/*`、`/reindex`、`/mcp` 将强制校验 `Authorization: Bearer <token>`（`GET /health` 保持开放供探活）。
- **SSRF 与响应体硬限防护**：`/connectors/clip` 仅允许 `http/https`，逐跳重定向复检 DNS 解析结果，拦截回环、内网、链路本地（`169.254.0.0/16`）、CGNAT（`100.64.0.0/10`）、组播与保留 IP，响应体硬上限 2 MB。
- **分级隔离审阅与防注入护栏**：外部剪藏（`T1`）、`wiki/profile/*` 修改以及删卡/大改/含风险特征的 `index.md` 变更先入 Quarantine 并执行启发式提示词注入风险标注，人工批准后才落盘；纯增量安全的 `index.md` 追加通过四重门禁后自动放行，避免 L0 底图冻结。
- **原始对话入库隐私取舍（`ARCHIVE_RAW_TO_GIT`）**：默认 `true`，会将脱敏后的原始对话切片归档至 Git 仓 `raw/YYYY-MM/` 便于溯源；若希望 Git 仓库仅保留精炼后的 Wiki 卡片，可设为 `false`（原始切片仍仅存于容器本地 `/data/inbox/archive/`）。
- **最小权限 Git 凭据与全链路脱敏**：始终使用单仓 SSH Deploy Key；`/ingest`、`/cards`、`/connectors/clip` 与 Dream Worker 写入前均自动抹除常见 API Key、Bearer Token、密码与私钥片段。

---

## ☕ 投喂评测风洞（赞助支持）

DreamWiki 本地自托管 **$0/月** —— 没有云端厂商锁定，没有 SaaS 订阅税，也没有付费墙。

**唯一的痛点：** 几十万 token 的干净闲聊评测集太客气了。真实的 Coding Agent 跑一个功能动辄烧掉**几百万到上千万 token**（满屏的报错栈、diff、死胡同与中途推翻的架构决策）——把记忆引擎放进这种量级、跨多家旗舰模型反复烤机，API 账单烧得非常真实（上一轮精简版 30 题五家族审计矩阵就花了 `$6.0042`，钱包隐隐作痛）。

如果 DreamWiki 帮你省了时间、给了你一点架构灵感，或者你单纯想围观各大旗舰模型在更狠的高噪长上下文里“出洋相”，欢迎往风洞里扔几个 API Token：

- **当前社区目标（$50）：** 解锁下一轮公开压测 —— **千万级 Token 高噪 Coding-Agent 压测语料 + LongMemEval-M（~1.5M tok/题）**，把真实长周期整理漂移与检索边界 bug 逼出来，所有经四层反向审计验证的基线报告都会公开落在 [`eval/baselines/`](eval/baselines/)。

👉 **[前往 Ko-fi 投喂 API 额度](https://ko-fi.com/keke9527)** *（100% 用于 API 评测额度与续命咖啡，零中间商差价。）*

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
