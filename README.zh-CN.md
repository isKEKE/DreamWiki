<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-light.svg" />
  <img alt="DreamWiki — 本地优先、跨 Harness 共享的个人记忆中枢" src="docs/assets/hero-dark.svg" width="100%" />
</picture>

<br />

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-dc2626?style=flat-square&labelColor=0f172a)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-38bdf8?style=flat-square&labelColor=0f172a)](server/Dockerfile)
[![MCP: 11 Tools](https://img.shields.io/badge/MCP-Streamable%20HTTP%20(11%20%E5%B7%A5%E5%85%B7)-10b981?style=flat-square&labelColor=0f172a)](#支持的-harness-与-mcp)
[![Recall: ~10ms CPU](https://img.shields.io/badge/Recall-~10ms%20%E7%BA%AFCPU-818cf8?style=flat-square&labelColor=0f172a)](#系统架构)
[![Ko-fi: 投喂评测风洞](https://img.shields.io/badge/Ko--fi-%E6%8A%95%E5%96%82%E8%AF%84%E6%B5%8B%E9%A3%8E%E6%B4%9E-f43f5e?style=flat-square&labelColor=0f172a&logo=ko-fi&logoColor=white)](https://ko-fi.com/keke9527)

<br />

[English](README.md) · **简体中文**

[为什么选择](#为什么选择-dreamwiki) · [核心能力](#核心能力) · [系统架构](#系统架构) · [实测基线](#实测与因果评测) · [快速开始](#快速开始) · [工具与 MCP](#支持的-harness-与-mcp) · [深度文档](#完整文档)

<br />

<img src="docs/assets/constellation-demo.gif" alt="DreamWiki v4.0 暗色光学玻璃知识星图 UI（虚构示例数据）" width="100%" />

<sub><em>内置零 CDN 的 60fps 暗色光学玻璃知识星图 UI（基于全虚构示例数据渲染）：实时 2 跳 PPR 光子脉冲、L3 冷层计数与 V2 时龄观测环。</em></sub>

</div>

---

## 为什么选择 DreamWiki？

当下的 AI Coding Agent 在单次会话里的推理与执行已非常强悍，但长期个人协作仍存在两道断层：

- **项目规范文档 ≠ 个人全局记忆。** `AGENTS.md` 与 `CLAUDE.md` 记录的是代码仓规则，而不是你持续演进的心智模型、孵化中的跨项目构想与长期审美偏好。
- **厂商云端记忆带来深度锁定。** 几个月沉淀的默契锁在单一厂商的黑盒里，一旦切换工具或模型就会瞬间归零。

<table>
<tr>
<th width="50%">没有 DreamWiki · 新会话</th>
<th width="50%">接入 DreamWiki · 提问前 ~10ms 隐式联想</th>
</tr>
<tr>
<td>
<sub>你随口问：<code>“解释下 Always-on agents”</code></sub><br /><br />
Agent 给你背一段千篇一律的教科书定义，对你的正在推进的原型项目、架构约束和昨天刚聊过的方案一无所知。
</td>
<td>
<sub>你随口问：<code>“解释下 Always-on agents”</code></sub><br /><br />
会话前缀自带精炼 L0 认知底图 + 72h 近期热脉，提问前仅在真撞高置信记忆时弹出 1–2 行极稀疏坐标指针（零同会话自回声），由强模型按需通过 MCP 深读 L1 卡片或 L3 原文。
</td>
</tr>
</table>

| 能力对比 | 静态项目文档（`AGENTS.md`） | 厂商云端记忆 | **DreamWiki** |
| :--- | :---: | :---: | :---: |
| 人类可读与 Git 版本审计 | 是 | 否（黑盒） | **是（纯文本 Markdown Wiki）** |
| 提问前隐式多跳联想 | 否 | 是 | **是（纯 CPU 约 6–20 ms）** |
| 跨多套 Harness 与模型共享 | 部分 | 否（厂商锁定） | **是（AGY / Pi / Codex / MCP）** |
| 离线睡眠自动整理与审计 | 否 | 否 | **是（每次变更可见 `git diff`）** |
| 新设备零重依赖接入 | 不适用 | 需账号登录 | **是（单条脚本一键接入）** |

> [!IMPORTANT]
> **核心设计原则：** 私有 Git 仓库里的纯文本 Markdown 是唯一的真相源（Source of Truth）；检索索引只是随时可重建的衍生缓存；所有 Agent Harness 都是可随时替换的执行外壳。

---

## 核心能力

<table>
<tr>
<td width="50%" valign="top">

**Git + Markdown 本地主权微本体**  
所有卡片均为兼容 Obsidian 的标准 Markdown，带安全 YAML Frontmatter、双时序字段、`[[wikilinks]]` 与 7 种动作语义有向谓词边。  
→ [设计哲学](docs/01-design-philosophy.md)

</td>
<td width="50%" valign="top">

**双层无损主权记忆（L1 + L3）**  
L1 卡片直接命中并返回最相关的 `## Section` 原文段落，同时实时索引 L3 原始对话消灭白天失忆窗；L1 卡片始终保有最高主权，L3 仅在兜底时带降权声明出现。  
→ [架构解析](docs/02-architecture.md)

</td>
</tr>
<tr>
<td width="50%" valign="top">

**纯 CPU ~10–20 ms 混合 + `numpy` PPR**  
融合中英双语 SQLite FTS5、持久化 `float16` 段落向量与 7 谓词有向 Personalized PageRank（~0.5ms），无需图数据库即可完成 2 跳跨界联想。  
→ [架构与检索算法](docs/02-architecture.md)

</td>
<td width="50%" valign="top">

**零负担自愈认知治理**  
长期稳定与演进中卡片永久不衰减；仅易变外部观测平滑衰减并在召回时触发按需 JIT 核验。Dream 夜间自动标注冲突替代表达、剪枝断链，并隔离审阅外部剪藏。  
→ [运维与调优](docs/05-operations-and-tuning.md)

</td>
</tr>
<tr>
<td width="50%" valign="top">

**可插拔单空间多算力 Embedding**  
默认单容器开箱即用（内置 CPU `fastembed`），也支持有序多端点故障转移（如桌面 GPU 主算力 → 家庭服务器 24/7 CPU 同模型兜底，跨端余弦一致度 `> 0.999`）。  
→ [服务端部署](docs/03-server-deployment.md)

</td>
<td width="50%" valign="top">

**坐标优先薄壳 Hook + 11 个原生 MCP 工具（v4.1）**  
客户端默认 `pointer` 稀疏指针模式（`<= 2` 行、`min_score=0.62`、零同会话 L3 自回声、AGY 惰性 L0 阻断子代理浪费与 `CHECKPOINT` 压缩纪元自动复活），并保留一键切回 `excerpt` 兼容弱模型；`/mcp` 支持卡片深读（`target`/`slug`）、L3 原文溯源与星图遍历。  
→ [新机接入指南](docs/04-new-machine-quickstart.md) · [实测调优与审计](docs/05-operations-and-tuning.md)

</td>
</tr>
</table>

---

## 系统架构

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/arch-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/arch-light.svg" />
  <img alt="DreamWiki v4.0 系统架构图" src="docs/assets/arch-dark.svg" width="100%" />
</picture>
</div>

| 核心组件 | 职责 | 技术实现 |
| :--- | :--- | :--- |
| **1. 规范 Wiki 仓库** | 永久持久化、人类可读可审的真相源 | 私有 Git 仓库（`index.md`、`wiki/`、`episodes/`、`raw/`、`SCHEMA.md`） |
| **2. 双层混合索引** | 随时可删可重建的毫秒级多跳引擎 | SQLite FTS5 + 持久化 `float16` 向量 + 7 谓词 `numpy` PPR + L3 原始冷层 |
| **3. Dream Worker** | 零摩擦异步蒸馏、冲突合并与防腐烂 | 4 阶段整理流水线 + 断链剪枝 + 分级隔离护栏 + 自动 Git 提交推送 |
| **4. 跨端薄适配器** | 跨 Harness 的隐式推送与主动深挖桥梁 | 纯标准库 Python Hook（`mem_hook.py`）+ Pi TypeScript 扩展 + `/mcp` |

---

## 实测与因果评测

仓库内置物理隔离、支持虚拟时钟时间压缩的 **因果能力回归风洞**（[`eval/`](eval/)），配备无状态 **四层反向审计器**（`VERIFIED` / `CONTESTED` / `INVALID`）与实时美元硬预算熔断。

| 评测维度 / 指标 | 实测结果 | 说明 |
| :--- | :--- | :--- |
| **提问前混合 + PPR 召回延迟** | **`~6–20 ms`** | 纯 CPU 双语 FTS5 + 段落向量 + `numpy` PPR（`~0.5 ms`） |
| **L2 7 套认知治理剧本** | **`90.0%` 通过**（白盒 `100%`） | 跨 Gemini / Qwen / GPT-4.1 / Claude 四大家族（关闭治理时仅 `50.0%`） |
| **LongMemEval-S 30 题原文召回跃升** | **`Recall@1: 48.1% → 66.7%`** | **`Recall@5: 96.3%`**，双层 L1+L3 架构 + 本地统一向量空间（`$0` 云端成本） |
| **审计可信度** | **`13/13 VERIFIED`** | 仅采纳通过四层反向审计的脱敏聚合基线，公开存放在 [`eval/baselines/`](eval/baselines/) |

> 完整评测协议、复现命令（`python -m eval.cli`）与已审计基线报告见 [06 · Causal Eval Harness](docs/06-causal-eval-harness.md) 与 [`eval/baselines/v3.1-wave2-summary.md`](eval/baselines/v3.1-wave2-summary.md)。

---

## 快速开始

整套部署只需两步：**部署一次服务端**，随后在**任意数量的电脑或 WSL 终端**两分钟内无感接入。

### 1. 部署服务端（家庭服务器 / NAS / VPS）

使用 [`wiki-template/`](wiki-template/) 初始化你的**私有** Git 仓库，配置一把单仓可写的 SSH Deploy Key，然后启动容器：

```bash
cp server/.env.example .env
chmod 600 .env
# 编辑 .env：配置 GIT_REMOTE_URL、DREAM_API_BASE、DREAM_MODEL 与 DREAM_API_KEY
docker compose -f server/docker-compose.example.yaml up -d --build
curl -s http://<SERVER_IP>:8788/health
```

### 2. 在任意终端接入客户端

安装脚本会自动**无损合并**全局配置（绝不覆盖你已有的其他 MCP 服务或 Hooks），并在结束时实测连通性：

```powershell
# Windows（PowerShell）
git clone https://github.com/isKEKE/DreamWiki.git
cd DreamWiki
.\client\install.ps1 -HubUrl "https://memory.example.com" -FallbackUrl "http://192.168.1.100:8788"
```

```bash
# Linux / macOS / WSL
git clone https://github.com/isKEKE/DreamWiki.git
cd DreamWiki
bash ./client/install.sh --hub-url "https://memory.example.com" --fallback-url "http://192.168.1.100:8788"
```

> 完整的 Deploy Key 绑定、反向代理、Tailscale 组网与可选多端 Embedding 故障转移配置，请参考 [03 · 服务端部署](docs/03-server-deployment.md) 与 [04 · 新机快速接入](docs/04-new-machine-quickstart.md)。

---

## 支持的 Harness 与 MCP

| Harness | 开场注入 L0 底图 | 提问前隐式召回 | 回合结束异步采集 | 主动 MCP 工具 |
| :--- | :--- | :--- | :--- | :--- |
| **Antigravity (AGY)** | `PreInvocation` 惰性首轮（`L0 + 72h 热脉`，子代理零注入，`CHECKPOINT` 纪元自动复活） | `PreInvocation`（`pointer` 指针，纪元去重，零自回声） | `Stop`（解除 60 行截断尾扫） | `mcp_config.json`（`/mcp`） |
| **Pi Agents** | `session_start`（`L0 + 72h 热脉`） | `before_agent_start`（`pointer` 指针，会话去重） | `agent_end` / `agent_settled` | `mcp.json`（`/mcp`） |
| **Codex CLI** | `SessionStart`（`L0 + 72h 热脉`） | `UserPromptSubmit`（`pointer` 指针，会话去重） | `Stop` | `config.toml`（`/mcp`） |
| **其他 MCP 客户端** | `memory_index` | `memory_search` | `memory_write` | Streamable HTTP `/mcp` |

<details>
<summary><strong>展开查看全部 11 个原生 Streamable HTTP MCP 工具（<code>POST /mcp</code>）</strong></summary>

<br />

| 工具名 | 功能说明 |
| :--- | :--- |
| `memory_index` | 读取精炼的 L0 全局认知底图（`index.md`）。 |
| `memory_search` | 执行混合语义 + FTS5 + 7 谓词 `numpy` PPR 多跳联想检索。 |
| `memory_search_raw` | 按关键词、日期或工作区显式深挖 L3 冷层原始对话记录。 |
| `memory_read` | 按 `target` 或 `slug` 读取完整 Markdown 卡片正文、认识论状态及有向出/入边。 |
| `memory_graph` | 查看单张卡片的有向关系与 2-Hop PPR 邻域，或获取全图统计。 |
| `memory_write` | 新建/更新卡片（安全 YAML 与有向关系），增量刷新向量并推送 Git。 |
| `memory_dream` | 查看 Dream 状态、测试 LLM 连通性、预览（`dry_run`）、触发整理或同步代码仓。 |
| `memory_clip` | 剪藏经 SSRF 防护的网页 URL 或灵感批注送入隔离队列（不直接污染 `wiki/`）。 |
| `memory_quarantine` | 列出、批准或丢弃待审外部剪藏与高影响面核心文件 Diff 提案。 |
| `memory_verify_card` | 一键复核卡片（刷新 `verified_at` 为今日并标记 `user_verified`，保留正文与关系）。 |
| `memory_audit_stale` | 列出带实时 `freshness_factor` 的陈旧易变卡片清单。 |

</details>

<details>
<summary><strong>安全与隐私边界</strong></summary>

<br />

- **私网免摩擦 + 可选公网 Bearer 鉴权**：私网 / Tailscale / WireGuard 下留空 `MEMORY_API_TOKEN` 即可直连；对外暴露时设置 Token 后，所有写接口、管理路由与 `/mcp` 均强制常时比对 Bearer 鉴权（`GET /health` 保持开放探活）。
- **SSRF 与防注入隔离**：`/connectors/clip` 仅允许 `http/https`，逐跳重定向复检解析 IP（拦截内网/回环/链路本地/CGNAT），响应硬上限 2 MB，外部内容与高风险变更先入 Quarantine 并做启发式注入检测。
- **原始对话入库可控**：设 `ARCHIVE_RAW_TO_GIT=false` 可让 Git 仓库仅保存精炼后的 Wiki 卡片，原始对话归档仅留在容器本地。
- **最小权限 Git 与全链路脱敏**：采用单仓 SSH Deploy Key，写入磁盘前自动抹除常见 API Key、Bearer Token、密码与私钥片段。

</details>

---

## 完整文档

详细架构设计、算法参数与运维手册均位于 [`docs/`](docs/)（英文编写）：

| 文档 | 内容导览 |
| :--- | :--- |
| **[01 · Design Philosophy](docs/01-design-philosophy.md)** | 剖析项目规则与普通 RAG 的盲区，以及如何把多范式收敛为四个极简零件 |
| **[02 · Technical Architecture](docs/02-architecture.md)** | 系统时序图、双层 L1/L3 混合检索公式、静音门控与四阶段梦游流水线 |
| **[03 · Server Deployment](docs/03-server-deployment.md)** | 单容器部署、Deploy Key、反向代理及可选多端点 Embedding 故障转移配置 |
| **[04 · Workstation Onboarding](docs/04-new-machine-quickstart.md)** | Windows / macOS / Linux / WSL 多终端接入与桌面代理/TLS 排障 |
| **[05 · Operations & Tuning](docs/05-operations-and-tuning.md)** | 阈值校准、认知治理调优、Git 审计回滚、索引重建与旧聊天历史迁移 |
| **[06 · Causal Eval Harness](docs/06-causal-eval-harness.md)** | 物理隔离空脑风洞、虚拟时钟、LongMemEval-S 适配器与独立四层反向审计 |

> **仓库模块速览：** [`server/`](server/)（FastAPI 服务、双层混合+PPR 索引、Embedding 引擎、Dream Worker 与星图 UI）· [`client/`](client/)（跨端 Hook、Pi 扩展与安装脚本）· [`wiki-template/`](wiki-template/)（私有记忆仓初始化模板）· [`eval/`](eval/)（因果评测与反向审计台）· [`docs/`](docs/)（深度文档与视觉资产）。

---

## ☕ 投喂评测风洞（赞助支持）

DreamWiki 本地自托管 **$0/月** —— 没有云端厂商锁定，没有 SaaS 订阅税，也没有付费墙。

**唯一的痛点：** 几十万 token 的干净闲聊评测集太客气了。真实的 Coding Agent 跑一个功能动辄烧掉**几百万到上千万 token**（满屏的报错栈、diff、死胡同与中途推翻的架构决策）——把记忆引擎放进这种量级、跨多家旗舰模型反复烤机，API 账单烧得非常真实（上一轮精简版 30 题五家族审计矩阵就花了 `$6.0042`，钱包隐隐作痛）。

如果 DreamWiki 帮你省了时间、给了你一点架构灵感，或者你单纯想围观各大旗舰模型在更狠的高噪长上下文里“出洋相”，欢迎往风洞里扔几个 API Token：

- **当前社区目标（$50）：** 解锁下一轮公开压测 —— **千万级 Token 高噪 Coding-Agent 压测语料 + LongMemEval-M（~1.5M tok/题）**，把真实长周期整理漂移与检索边界 bug 逼出来，所有经四层反向审计验证的基线报告都会公开落在 [`eval/baselines/`](eval/baselines/)。

👉 **[前往 Ko-fi 投喂 API 额度](https://ko-fi.com/keke9527)** *（100% 用于 API 评测额度与续命咖啡，零中间商差价。）*

---

## 开源协议

本项目采用 [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) 协议（源码可用：对除 Anthropic, PBC 及其关联方、爬虫与训练管线外的所有人提供 MIT 风格许可）。

---

## Star History

<a href="https://www.star-history.com/#isKEKE/DreamWiki&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=isKEKE/DreamWiki&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=isKEKE/DreamWiki&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=isKEKE/DreamWiki&type=Date" />
 </picture>
</a>

---

<details>
<summary><sub>关于撤除原社区推广链接的说明</sub></summary>

<br />

此前为遵循社区开源推广要求，本仓库曾临时挂出对应社区链接；因原开源分享帖被以「AIGC未截图」为由举报移除，现已同步撤除相关徽章与链接，特此留档说明。

![删帖通知截图](docs/assets/linuxdo-removal-notice.png)

</details>
