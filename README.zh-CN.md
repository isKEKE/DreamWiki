<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-light.svg" />
  <img alt="DreamWiki — 本地优先、跨 Harness 共享的个人记忆中枢" src="docs/assets/hero-dark.svg" width="100%" />
</picture>

<br />

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-0ea5e9?style=flat-square&labelColor=0f172a)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-38bdf8?style=flat-square&labelColor=0f172a)](server/Dockerfile)
[![GHCR: amd64 / arm64](https://img.shields.io/badge/GHCR-amd64%20%7C%20arm64-06b6d4?style=flat-square&labelColor=0f172a)](docker-compose.yml)
[![MCP: 12 Tools](https://img.shields.io/badge/MCP-Streamable%20HTTP%20(12%20%E5%B7%A5%E5%85%B7)-10b981?style=flat-square&labelColor=0f172a)](#支持的-harness-与-mcp)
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
| 跨多套 Harness 与模型共享 | 部分 | 否（厂商锁定） | **是（Claude Code / Codex / Pi / AGY / MCP）** |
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

**三层主权记忆（L1 + L2.5 + L3）**  
L1 卡片精确命中 `## Section` 原文段落，L2.5 防抖摘要实时压缩各房间状态（升级 72h 热脉并支持长会话单行 `[Pulse Delta]`），L3 实时索引原始对话消灭白天失忆窗，同时始终保持 L1 最高主权。  
→ [架构解析](docs/02-architecture.md)

</td>
</tr>
<tr>
<td width="50%" valign="top">

**洁净室 <25ms 矩阵召回 + `numpy` PPR（v4.4）**  
L3/L2.5 向量升级为缓存 NumPy `Q @ R.T` 矩阵检索；盘中 `PreInvocation` 默认收口为极窄高置信纯 L1（`cal_vec >= 0.55` + PPR 1-hop `inspires`/`governs`），显式 `memory_search_raw` 法医深挖完整保留。  
→ [架构与检索算法](docs/02-architecture.md)

</td>
<td width="50%" valign="top">

**唯一正源旁路浮标、鲜活 L0 与 REM 深梦外科**  
120s 防抖旁路在不复制外部正文前提下挂接 3 类客观浮标（`outcome`/`has_spark`/`artifact_refs`）；L1 `l0_summary` 确定性重编 `index.md` 并支持工作区软标记引导；双通道 X 光解锁 Opus 5.5 High 同步完成反投毒代谢与受控 REM 跨界火花融合（`<=3` 条 `inspires` 边）。  
→ [运维与调优](docs/05-operations-and-tuning.md)

</td>
</tr>
<tr>
<td width="50%" valign="top">

**30 秒 GHCR 成品镜像 & 可插拔单空间算力**  
官方 `amd64`/`arm64` 预构建镜像开箱即用，空目录安全自动初始化 `wiki-template/`；也可无缝通过 `--profile qwen3-cpu` 或跨机 RTX GPU → NAS CPU 故障转移升级（跨端余弦 `> 0.999`）。  
→ [服务端部署](docs/03-server-deployment.md) · [CI/CD 与洁净室验收](docs/07-ci-and-cleanroom-e2e.md)

</td>
<td width="50%" valign="top">

**洁净室薄壳 Hook + 13 个 MCP 工具 + 漂移守卫（v4.4）**  
Hook 拆分连接/读超时消除慢查询双发，支持工作区静音（`disabled_workspaces`/`.dreamwiki-ignore`/`DREAMWIKI_HOOK_SILENT=1`）与 L0 `workspace` 软引导；服务端 `/client/*` 托管脚本，`/mcp` 原生暴露 13 个工具（新增 `memory_flag_stale`）。  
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

### 1. 30 秒一键启动服务端（GHCR 预构建成品镜像）

直接拉取多架构 `ghcr.io/iskeke/dreamwiki:latest` —— 无需克隆源码、无需手工建目录或先配 `.env`。空卷首启会自动从内置 `wiki-template/` 安全初始化本地记忆仓（已有记忆仓严格跳过绝不覆盖）：

```bash
curl -fsSLO https://raw.githubusercontent.com/isKEKE/DreamWiki/main/docker-compose.yml
docker compose up -d
curl -fsS http://127.0.0.1:8788/health
```

### 2. 在任意终端接入客户端（macOS / Windows / Linux 三端零克隆交互式 TUI）

服务端内置 `/client/*` 托管纯标准库交互式 TUI 向导（`client/setup.py`），也可直接在浏览器打开星图 UI（`http://127.0.0.1:8788`）点击顶栏 **⌘ 接入客户端** 一键复制当前地址命令。向导会自动探测本机已装 Harness、仅配置选中项（零目录污染）、无损合并配置并实测连通性：

```bash
# macOS / Linux / WSL —— 零克隆直接唤起交互式 TUI 选装/升级
curl -fsSL http://127.0.0.1:8788/client/install.sh | bash -s -- --hub-url http://127.0.0.1:8788
```

```powershell
# Windows（PowerShell 5.1 / 7）—— 零克隆直接唤起交互式 TUI 选装/升级
$env:DREAMWIKI_HUB_URL="http://127.0.0.1:8788"; irm "$env:DREAMWIKI_HUB_URL/client/install.ps1" | iex
```

可选启用服务端自动滚动更新（严格标签隔离，仅更新带 DreamWiki 标签的容器，绝不误碰宿主机其他服务）：

```bash
docker compose --profile auto-update up -d
```

> 若需挂载私有 `personal-memory` Git 仓库、配置 SSH Deploy Key、反向代理 / Tailscale、可选 `--profile qwen3-cpu` 与跨机 GPU 故障转移，或了解洁净室 E2E 与 CI/CD，请参考 [03 · 服务端部署](docs/03-server-deployment.md)、[04 · 新机快速接入](docs/04-new-machine-quickstart.md) 与 [07 · CI/CD 与洁净室 E2E](docs/07-ci-and-cleanroom-e2e.md)。

---

## 支持的 Harness 与 MCP

| Harness | 开场注入 L0 底图 | 提问前隐式召回 | 回合结束异步采集 | 主动 MCP 工具 |
| :--- | :--- | :--- | :--- | :--- |
| **Claude Code** | `SessionStart`（`L0 + 72h 热脉`，0-RTT 漂移守卫） | `UserPromptSubmit`（`pointer` 指针，会话去重） | `Stop`（嵌套 JSONL 尾扫） | `~/.claude.json`（`/mcp`） |
| **Codex CLI** | `SessionStart`（`L0 + 72h 热脉`，0-RTT 漂移守卫） | `UserPromptSubmit`（`pointer` 指针，会话去重） | `Stop` | `config.toml`（`/mcp`） |
| **Pi Agents** | `session_start`（`L0 + 72h 热脉`，0-RTT 漂移守卫） | `before_agent_start`（`pointer` 指针，会话去重） | `agent_end` / `agent_settled` | `mcp.json`（`/mcp`） |
| **Antigravity (AGY)** | `PreInvocation` 惰性首轮（`L0 + 72h 热脉`，子代理零注入，`CHECKPOINT` 纪元自动复活） | `PreInvocation`（`pointer` 指针，纪元去重，零自回声） | `Stop`（解除 60 行截断尾扫） | `mcp_config.json`（`/mcp`） |
| **其他 MCP 客户端** | `memory_index` | `memory_search` | `memory_write` | Streamable HTTP `/mcp`（TUI 内置通用片段） |

<details>
<summary><strong>展开查看全部 13 个原生 Streamable HTTP MCP 工具（<code>POST /mcp</code>）</strong></summary>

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
| `memory_audit_health` | 运行零 LLM 分位数全脑体检（X-Ray，含已连边温差与标脏队列）并检查双通道 Deep Dream 触发状态。 |
| `memory_flag_stale` | 主动将过时或已被替代的卡片标脏入队，驱动 Deep Dream 外科优先代谢清理。 |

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
| **[07 · CI/CD & Clean-Room E2E](docs/07-ci-and-cleanroom-e2e.md)** | GHCR 多架构成品发版、安全空脑自举、客户端漂移守卫、NAS 原子回滚与双容器隔离洁净室 E2E |

> **仓库模块速览：** [`server/`](server/)（FastAPI 服务、双层+L2.5 索引、零 LLM X-Ray、Dream Worker 与星图 UI）· [`client/`](client/)（跨端 Hook、Pi 扩展与安装脚本）· [`surgeon/`](surgeon/)（解耦洁净室 Deep Dream 外科容器与 Gate 1–3）· [`tests/e2e/`](tests/e2e/)（双容器隔离洁净室 L2a/L2b 套件）· [`wiki-template/`](wiki-template/)（私有记忆仓初始化模板）· [`eval/`](eval/)（因果评测与反向审计台）· [`docs/`](docs/)（深度文档与视觉资产）。

---

## ☕ 投喂评测风洞（赞助支持）

DreamWiki 本地自托管 **$0/月** —— 没有云端厂商锁定，没有 SaaS 订阅税，也没有付费墙。

**唯一的痛点：** 几十万 token 的干净闲聊评测集太客气了。真实的 Coding Agent 跑一个功能动辄烧掉**几百万到上千万 token**（满屏的报错栈、diff、死胡同与中途推翻的架构决策）——把记忆引擎放进这种量级、跨多家旗舰模型反复烤机，API 账单烧得非常真实（上一轮精简版 30 题五家族审计矩阵就花了 `$6.0042`，钱包隐隐作痛）。

如果 DreamWiki 帮你省了时间、给了你一点架构灵感，或者你单纯想围观各大旗舰模型在更狠的高噪长上下文里“出洋相”，欢迎往风洞里扔几个 API Token：

- **当前社区目标（$50）：** 解锁下一轮公开压测 —— **千万级 Token 高噪 Coding-Agent 压测语料 + LongMemEval-M（~1.5M tok/题）**，把真实长周期整理漂移与检索边界 bug 逼出来，所有经四层反向审计验证的基线报告都会公开落在 [`eval/baselines/`](eval/baselines/)。

👉 **[前往 Ko-fi 投喂 API 额度](https://ko-fi.com/keke9527)** *（100% 用于 API 评测额度与续命咖啡，零中间商差价。）*

---

## 开源协议

本项目基于 [MITNC-1.0 License](LICENSE) 开源。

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
