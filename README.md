<div align="center">

# STS2-RL · Strictly-NoSL Policy, Value & Multi-Step PIMC-PUCT for *Slay the Spire 2*

**面向《杀戮尖塔 2》的严格 NoSL 实体注意力策略、零特权公开价值网络与多步树搜索研究**

[![Game Version](https://img.shields.io/badge/STS2-v0.115.0-blue.svg)](#)
[![Information Boundary](https://img.shields.io/badge/Setting-Strict%20NoSL%20(Format--28)-brightgreen.svg)](docs/research-outline.md)
[![Policy Params](https://img.shields.io/badge/EntityStudent-1.53M%20Params-orange.svg)](sts2_rl/entity_student.py)
[![Value Net](https://img.shields.io/badge/PublicValue-1.48M%20Teacher--Free-purple.svg)](sts2_rl/value_net.py)
[![Unit Tests](https://img.shields.io/badge/Tests-310%20Passing-success.svg)](tests/)
[![Steam Mod](https://img.shields.io/badge/Steam%20Live%20Mod-Sts2RlBridge-blueviolet.svg)](docs/live-mod.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[核心结果](#-核心实验结果) · [系统架构](#-系统设计与自举路线) · [预训练权重](#-预训练权重与使用指南releases) · [快速上手](#-快速上手) · [Steam 实机 Mod](#-steam-实机连接-mod) · [项目结构](#-仓库结构) · [研究报告索引](#-研究文档与实验报告)

</div>

---

## 🎯 项目简介

**STS2-RL** 是一个以**控制工程与可复现归因**为核心原则的《杀戮尖塔 2》（*Slay the Spire 2*, `v0.115.0`）整局强化学习与规划研究项目。我们的目标是构建一条**完全独立处理整局战斗与局外决策**的轻量策略与搜索体系，并严格遵守三条红线：

1. **Strict NoSL（严格部分可观测信息边界）**：策略、价值网络与在线搜索**全程仅读取 Format-28 公开观测**，绝不使用真实随机种子、隐藏抽牌顺序、未来遭遇、商店预知或任何特权特征（`privileged=False`、`oracle=False`、`future_content=False`）。
2. **策略与搜索严格解耦（RQ1 vs RQ2）**：纯前向策略（`1×` 延迟，单次前向推理）与「同权重 + 有限预算在线搜索」分开记账；所有增益须在**严格互斥未见种子**上以**同开局配对 McNemar 检验**与**正反序逐字节复现审计**确认。
3. **100% 透明记账**：游戏异常、卡死、超时与步数截断绝不混同为正常死亡；所有核心实验均记录完整 SHA-256 清单、排除局明细与敏感性边界。

### 核心亮点

- **1.53M 轻量统一单模型（无场景路由）**：单份等参实体注意力网络 [`EntityStudent`](sts2_rl/entity_student.py)（`d=128, L=4`，仅公开教师参数量的 **1/13**）独立完成整局全部战斗与局外决策，铁甲战士纯前向达 **A0 `95.83%`** / **A10 `56.22%`**。
- **100% 无教师、零特权公开价值网络**：[`PublicValue-128x4`](sts2_rl/value_net.py)（1.48M）仅凭 11,520 局纯公开自博弈胜负与两阶段防过拟合微调训练，第三幕双 Boss 预测校准达 **`AUROC = 0.9012, ECE = 1.27%`**，本战胜负 **`AUROC = 0.91–0.94`**。
- **自研回合边界结算多步 PIMC-PUCT 树搜索**：[`sts2_rl/puct_search.py`](sts2_rl/puct_search.py) 在独立 `reseed(keep_top=True, rewards=True)` 世界内基于多槽位内存快照展开多步 PUCT 树，新叶节点经**敌方回合意图精确结算**与**无断崖连续叶值公式** `p_run · ((1-b) + b·p_cmb)` 估值，并经跨世界 CRN 保守统计门控改判——在冻结 `R2 (1.53M)` 同权重下将 512 种子 A10 盲测由 **`57.23%` 显著推升至 `62.50%`（`+5.27 pp, p = 0.0132, 64/64` 反序一致）**。
- **跨角色 100% 无教师多模式 PPO**：[`sts2_rl/char_rl.py`](sts2_rl/char_rl.py) 不改一行网络结构、零外部教师启动，结合「战斗课程 + 公开塑形 + 真实牌组 Boss 快照池 + Shared Actor-Critic」，在 512 独立盲测种子上将 **故障机器人（`10.4% → 30.1%`）**、**储君（`3.7% → 15.6%`）** 与 **静默猎手（`0.2% → 4.7%`）** 全部实现高度显著冷启动突破。
- **Steam 正式版实机桥接 Mod**：[`Sts2RlBridge`](mod/Sts2RlBridge/ModEntry.cs) 直接接入 Steam `v0.115.0` 客户端，提供右上角中文 Top-3 实时胜率建议与快捷键单步/自动代打（单步推理 ~5–15 ms）。

---

## 📊 核心实验结果

> 所有正式结果均在 **STS2 `v0.115.0`、Format-28 严格 NoSL、未见过的独立互斥种子** 上测得，默认关闭整局防循环护栏。纯策略（RQ1）与叠加搜索（RQ2）严格分表汇报。

### 1. RQ1 · 铁甲战士纯前向策略演进（`1×` 延迟，无搜索）

| 阶段 / 模型 | 参数量 | 评测队列（有效对） | A0 纯前向通关率 | A10 纯前向通关率 | 关键结论 |
|---|---:|---:|---:|---:|---|
| 四权重三幕 Boss 组合（前序基线） | 1.55M | 4,096 | `65.01%` | `4.88%` *(512 探针)* | [三幕复验](docs/local-act1-boss-confirm.md) |
| **`Unified-128x4`（冻结 A0 基线）** | **1.53M** | **4,095** | **`89.55%`** (`+25.32 pp`) | `21.68%` *(零样本)* | 零场景路由单模型，`p = 1.31e-178` · [报告](docs/local-unified-128x4.md) |
| 同语料 `64×2` 容量消融 | 0.39M | 1,024 | `81.54%` | `12.50%` | 拆分语料贡献 `+18.2 pp` / 容量 `+7.5 pp` · [报告](docs/local-ablation-and-a10-probe.md) |
| `Unified-A0A10-128x4`（跨进阶 R1） | 1.53M | 1,023 | `93.84%` (`+3.62 pp`) | `50.93%` (`+26.69 pp`) | A10/A0 双向正迁移，`p = 2.61e-44` · [报告](docs/local-a10-unified.md) |
| **`Unified-A0A10-R2-128x4`（最新强候选）** | **1.53M** | **3,072 累计** | **`95.83%`** *(2,942/3,070)* | **`56.22%`** *(1,727/3,072)* | 0 截断、128/128 反序一致，`LZNC` 普通战 0 死 · [报告](docs/local-a10-unified.md) |
| `Unified-A0A10-256x6`（同语料扩容对照） | 6.58M | 1,023 (`LZXE`) | `95.21%` *(vs 95.80%)* | `54.45%` *(vs 53.67%)* | 同语料 `4.3×` 扩容统计打平（`p = 0.701`）；`LZYE` 1,024 为 `55.76%` |

### 2. RQ2 · 固定同权重 + 严格 NoSL 在线搜索（零教师、零特权）

| 搜索方法 | 冻结策略底座 | 评测集（有效对） | 纯策略 → 加搜索 | 配对净增（`+/-`） | 精确 `p` | 墙钟倍率 | 反序复验 |
|---|---|---:|---:|---:|---:|---:|---:|
| **多步回合结算 PIMC-PUCT (`all_eb_turn`)** | **`R2 (1.53M)`** | **A10 `LPPE` (512)** | **`57.23% → 62.50%`** *(Boss3 `67.98% → 72.73%`)* | **`+27` (`+69/-42`, `+5.27 pp`)** | **`0.0132`** | `75.6×` | **`64/64`** |
| **多步回合结算 PIMC-PUCT (`all_eb_turn`)** | **`R2 (1.53M)`** | **A0 `LPPC` (511)** | `95.50% → 96.09%` *(Boss3 `98.79% → 99.19%`)* | `+3` (`+13/-10`, `+0.59 pp`) | `0.678` | `118.8×` | **`64/64`** |
| 1-ply 风险门控推演 (`scout_fast`) | `R2 (1.53M)` | A0 `LZS0` (510) | `95.10% → 97.06%` | **`+10` (`+15/-5`, `+1.96 pp`)** | **`0.0414`** | `25.8×` | `64/64` |
| 1-ply 风险门控推演 (`scout_fast`) | `R2 (1.53M)` | A10 `LZS1` (510) | `57.45% → 58.24%` | `+4` (`+28/-24`, `+0.78 pp`) | `0.678` | `18.6×` | `64/64` |
| 1-ply 局外价值前瞻 (`ooc_noshop`) | `R2 (1.53M)` | A0 `VMPC` (512) | `95.70% → 96.48%` | **`+4` (`+4/-0`, `+0.78 pp`)** | `0.125` | **`1.5×`** | `6/6` 审计 |
| 1-ply 风险门控推演 (`scout_fast`) | `Unified-128x4` | A10 `LZR1` (511) | `27.40% → 34.64%` | **`+37` (`+67/-30`, `+7.24 pp`)** | **`2.19e-4`** | `29.5×` | `6/6` 审计 |

> **关键机制消融（`LPPK` 64 种子校准，基线 `R2 = 59.38%`）**：回合中途纯叶估值 `all_eb_pure` 为 **`+0.00 pp`**（`38/64`）；改为新叶节点先结算敌方回合意图再估值后，`all_eb_turn` 跃升至 **`67.19%`（`+7.81 pp`）**，`boss3_deep` 达 `64.06%`（`+3/-0` 零回退）。在 512 种子 A10 盲测中，全部 `+27` 净胜精准来自三幕 Boss 死亡骤降（一幕 Boss `23→18`、二幕 Boss `20→14`、三幕双 Boss `138→120`）。

### 3. 全角色 100% 无教师多模式 PPO（A0，512 独立盲测种子，零外部教师）

| 角色 | 零样本起点 (`R2`) | 纯无教师训练后 | 净增（`+/-`） | 精确 `p` | 进二幕 / 进三幕 / 均层 | 反序复验 |
|---|---:|---:|---:|---:|---|---:|
| **`DEFECT`（故障机器人）** | `10.35%` *(53/512)* | **`30.08%`** *(154/512, S2v2)* | **`+101` (`+19.73 pp`)** | **`1.22e-15`** | `97.3%` / `78.1%` / `43.6` | `64/64` |
| **`REGENT`（储君）** | `3.71%` *(19/512)* | **`15.62%`** *(80/512, S1)* | **`+61` (`+11.91 pp`)** | **`1.64e-10`** | `93.4%` / `60.5%` / `40.3` | `64/64` |
| **`SILENT`（静默猎手，0% 冷启动）** | `0.20%` *(1/512)* | **`4.69%`** *(24/512, S1)* | **`+23` (`24×`)** | **`1.55e-6`** | `92.8%` / `46.1%` / `37.2` | `64/64` |

详见 [全角色纯无教师 RL 报告](docs/local-multichar-teacher-free.md)。

---

## 🧠 系统设计与自举路线

```mermaid
flowchart LR
    OBS["Format-28 Public Obs<br/>(Strict NoSL, Zero Privileged)"] --> POL["EntityStudent 1.53M<br/>Policy Prior P(a|o)"]
    OBS --> VAL["PublicValue-128x4 1.48M<br/>Teacher-Free V(o) = (p_run, p_cmb)"]

    subgraph STAGEA ["Stage A · Cold Start (0% -> 30%)"]
        PPO["Teacher-Free Multi-Mode PPO<br/>(Combat Curriculum + Real Boss Pool)"]
    end

    subgraph STAGEB ["Stage B · Combat AlphaZero Flywheel (30% -> 70%+)"]
        PUCT["Multi-Step Turn-Resolution<br/>PIMC-PUCT (W reseeded worlds)"]
        DISTILL["Counterfactual Reverse<br/>Self-Distillation + KL Anchor"]
        REVAL["Refit PublicValue<br/>on New Self-Play"]
        POL --> PUCT
        VAL --> PUCT
        PUCT -->|"62.5% Search Policy"| DISTILL
        DISTILL -->|"Upgrade 1x Policy"| POL
        PUCT --> REVAL
        REVAL -->|"Sharper V(o)"| VAL
    end

    subgraph STAGEC ["Stage C · Macro Build + Scale (70% -> 85%+)"]
        MACRO["Out-of-Combat Branch<br/>Counterfactual Build Eval<br/>(Cards / Shop / Rest / Map)"]
        SCALE["100k-Run Corpus + Larger Nets<br/>+ Format-29 / Memory"]
        MACRO --> SCALE
    end

    PPO --> POL
    STAGEB --> STAGEC
```

详细的分阶目标、验收口径与风险拆解见 [阶段总结与实验路线](docs/experiment-roadmap.md)。

---

## 📦 预训练权重与使用指南（Releases）

最新冻结权重与公开价值网络均发布在项目的 [**GitHub Releases**](https://github.com/IpinZhu/sts2-rl/releases)（单个文件仅 ~6 MB，附 `SHA256SUMS.txt` 校验清单）：

| Release 文件名 | 角色 / 类型 | 参数量 | 独立盲测成绩（v0.115.0, Strict NoSL） | SHA-256（前 12 位） |
|---|---|---:|---|---|
| `Unified-A0A10-R2-128x4.pt` | 铁甲战士策略（A0/A10 推荐） | 1.53M | 纯前向 **A0 `95.83%`** / **A10 `56.22%`**；叠加 PIMC-PUCT **A10 `62.50%`** | `f171c944c842` |
| `PublicValue-128x4.pt` | 铁甲战士公开价值网络（100% 无教师） | 1.48M | 三幕双 Boss **`AUROC=0.9012, ECE=1.27%`**（供 PIMC-PUCT / Value MPC 使用） | `bf36b1954c88` |
| `Unified-128x4.pt` | 铁甲战士 A0 冻结基线 | 1.53M | 4,095 对复验 **A0 `89.55%`** | `8237a1649dbc` |
| `Defect-A0-TF-PPO-S2v2.pt` | 故障机器人（100% 无教师） | 1.53M | 512 盲测 **A0 `30.08%`**（进三幕 `78.1%`） | `7c0bacf2c364` |
| `Regent-A0-TF-PPO-S1.pt` | 储君（100% 无教师） | 1.53M | 512 盲测 **A0 `15.62%`**（进三幕 `60.5%`） | `747d087afbb5` |
| `Silent-A0-TF-PPO-S1.pt` | 静默猎手（100% 无教师冷启动） | 1.53M | 512 盲测 **A0 `4.69%`**（进二幕 `92.8%`） | `b8c22b42d572` |

### 下载与用法

1. **下载权重并校验**（建议统一放入仓库内已被忽略的 `data/models/releases/` 目录）：

```bash
mkdir -p data/models/releases
# 从 GitHub Releases 下载所需 .pt 文件及 SHA256SUMS.txt 放入 data/models/releases/
cd data/models/releases && sha256sum -c SHA256SUMS.txt
```

2. **用法 A：接入 Steam 实机 Mod 实时建议 / 代打**（支持切换任意角色权重）：

```powershell
# 铁甲战士（推荐 R2，兼顾 A0/A10）
& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.serve_live_mod `
    --model data/models/releases/Unified-A0A10-R2-128x4.pt

# 切换为纯无教师故障机器人 / 储君 / 静默猎手
& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.serve_live_mod `
    --model data/models/releases/Defect-A0-TF-PPO-S2v2.pt
```

3. **用法 B：在无头引擎上复现 RQ2 多步 PIMC-PUCT 搜索或跨角色盲测**：

```bash
# 多步 PIMC-PUCT 树搜索评测（支持 --policy / --value 指定任意路径）
python -X utf8 -u scripts/eval_puct_search.py \
    --mode a10 --preset all_eb_turn --envs 16 --allow-rebuilt-engine \
    --policy data/models/releases/Unified-A0A10-R2-128x4.pt \
    --value  data/models/releases/PublicValue-128x4.pt

# 跨角色纯前向 512 种子盲测配对（如 DEFECT / REGENT / SILENT）
python -X utf8 -u scripts/eval_char_policy.py \
    --character DEFECT --ascension 0 --envs 16 --allow-rebuilt-engine \
    --control   data/models/releases/Unified-A0A10-R2-128x4.pt \
    --treatment data/models/releases/Defect-A0-TF-PPO-S2v2.pt \
    --out data/runs/eval-defect-release
```

4. **用法 C：在自定义 Python 代码中直接加载推理**：

```python
from pathlib import Path
from sts2_rl.local_core import V115_VOCAB_SHA, load_entity_checkpoint
from sts2_rl.value_net import load_value_checkpoint

policy, pol_meta = load_entity_checkpoint(
    Path("data/models/releases/Unified-A0A10-R2-128x4.pt"), vocab_sha=V115_VOCAB_SHA
)
value_net, val_meta = load_value_checkpoint(
    Path("data/models/releases/PublicValue-128x4.pt"), vocab_sha=V115_VOCAB_SHA
)
```

---

## 🚀 快速上手

> 本仓库提供完整源码、测试、运行时补丁与实验文档；*Slay the Spire 2* 游戏本体、无头运行库与训练权重需按 [本机环境指南](docs/local-a3-v115.md) 与 [权重清单](docs/entity-weights.md) 自行准备。

### 1. 运行全套单元测试（310 项，无需游戏本体）

```bash
# Linux / macOS
python -X utf8 -m unittest discover -s tests

# Windows PowerShell
& .\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests
```

### 2. 运行 RQ2 多步 PIMC-PUCT 严格 NoSL 审计与评测

```bash
# 3 项真引擎严格 NoSL 审计（零根污染 + 纯/混合 PUCT 动态池正反序确定性）
python -X utf8 -u scripts/audit_puct_search_nosl.py --device cuda --envs 4 --allow-rebuilt-engine

# 远程 Linux 服务器一键启动：审计 -> 5 组 64 种子校准 -> 冻结最佳预设跑 512 A10 + 512 A0 盲测
./scripts/run_server_puct_rq2.sh start 16
./scripts/run_server_puct_rq2.sh status
```

### 3. 运行任意角色 100% 无教师多模式 PPO

```bash
# 支持 DEFECT / SILENT / REGENT / NECROBINDER / FOOL / IRONCLAD
./scripts/run_server_char_tf_ppo.sh start DEFECT 16
./scripts/run_server_char_tf_ppo.sh status DEFECT

# 512 种子独立盲测配对 + 64 局反序确定性复核
python -X utf8 -u scripts/eval_char_policy.py \
    --character DEFECT --ascension 0 \
    --treatment data/models/releases/Defect-A0-TF-PPO-S2v2.pt \
    --out data/runs/eval-defect-check --envs 16 --allow-rebuilt-engine
```

---

## 🎮 Steam 实机连接 Mod

本项目包含面向 Steam 正式版 `v0.115.0` 的轻量实机桥接模组 [`Sts2RlBridge`](mod/Sts2RlBridge/ModEntry.cs)，可将任意训练好的 `EntityStudent` 权重（铁甲战士、故障机器人、储君、静默猎手等）直接接入真实游戏：

- **右上角实时叠加面板**：展示当前场面 Top-3 合法动作与中文概率条；
- **快捷键控制**：`F8` 开关自动代打、`F9` 执行单步最优动作、`F6` 调节自动间隔、`F7` 显隐面板；
- **一键部署与启动**（详见 [Steam 实机 Mod 指南](docs/live-mod.md)）：

```powershell
# 1. 编译并安装 Mod 到本地 Steam 游戏目录
powershell -ExecutionPolicy Bypass -File .\scripts\install_live_mod.ps1

# 2. 启动本地低延迟推理服务（可用 --model 加载 Releases 中的任意角色权重）
& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.serve_live_mod `
    --model data/models/releases/Unified-A0A10-R2-128x4.pt
```

---

## 📂 仓库结构

```text
sts2-rl/
├── sts2_rl/                         # 核心算法库（全部严格 NoSL / Format-28）
│   ├── entity_student.py            #   等参实体注意力策略网络 EntityStudent (1.53M / 6.58M)
│   ├── value_net.py                 #   100% 无教师多任务公开价值网络 EntityValueNet (1.48M)
│   ├── puct_search.py               #   多步回合结算 PIMC-PUCT 战斗树搜索（RQ2 Stage 2）
│   ├── value_mpc.py                 #   局外 branch 前瞻与价值引导 1-ply 随机 MPC
│   ├── combat_search.py             #   两阶段风险门控 1-ply CRN 战斗搜索（scout_fast）
│   ├── char_rl.py                   #   全角色无教师多模式 PPO（课程 + 真实 Boss 快照池）
│   ├── stall_guard.py               #   公开历史防循环护栏（实机/诊断可选，评测默认关闭）
│   ├── local_core.py                #   统一推理、配对统计检验、原子落盘与哈希校验底座
│   └── corpus.py                    #   紧凑分片语料读写与校验
├── scripts/                         # 采集、训练、NoSL 审计、盲测与服务器自动化流水线
│   ├── run_server_puct_rq2.sh       #   RQ2 多步 PIMC-PUCT 全自动审计/校准/双盲测流水线
│   ├── run_server_char_tf_ppo.sh    #   跨角色无教师 PPO 训练与 512 种子盲测流水线
│   ├── audit_puct_search_nosl.py    #   多步 PUCT 零根污染与正反序确定性真引擎审计
│   ├── eval_puct_search.py          #   多步 PUCT 校准与盲测配对评测入口
│   ├── train_public_value_net.py    #   两阶段防过拟合公开价值网络训练
│   ├── train_char_teacher_free_ppo.py # 跨角色无教师 PPO 训练器
│   └── serve_live_mod.py            #   Steam 实机 Mod 本地推理服务端
├── mod/Sts2RlBridge/                # Steam v0.115.0 C# 实机桥接与叠加层 Mod
├── tests/                           # 310 项单元测试（模型、NoSL 边界、搜索树、PPO、护栏）
├── patches/                         # 无头运行时兼容补丁
└── docs/                            # 完整研究纲要、阶段路线与每轮盲测报告
```

---

## 📚 研究文档与实验报告

| 主题 | 文档入口 |
|---|---|
| 问题定义、NoSL 信息边界与理论依据 | [研究纲要](docs/research-outline.md) |
| 全局演进结论与 **62.5% → 80%+** 四阶路线图 | [阶段总结与实验路线](docs/experiment-roadmap.md) |
| 全部复现命令与实验档案索引 | [本机实验索引](docs/local-experiments.md) · [权重清单与哈希](docs/entity-weights.md) |
| 铁甲战士统一单模型与容量/A10 消融 | [`Unified-128x4` 报告](docs/local-unified-128x4.md) · [容量消融与 A10 摸底](docs/local-ablation-and-a10-probe.md) |
| 铁甲战士 A10 跨进阶迁移与单轨迹 RL 对照 | [A10 跨进阶迁移与无教师 RL 报告](docs/local-a10-unified.md) |
| RQ2 搜索与无教师公开价值网络 | [**多步 PIMC-PUCT 报告**](docs/local-puct-rq2.md) · [1-ply 战斗搜索报告](docs/local-rq2-search.md) · [公开价值网络与 MPC 报告](docs/local-value-mpc.md) |
| 全角色无教师多模式 PPO | [跨角色纯无教师 RL 报告](docs/local-multichar-teacher-free.md) |
| 环境搭建与实机部署 | [Windows/ROCm 环境](docs/local-a3-v115.md) · [Steam 实机 Mod 指南](docs/live-mod.md) |
| 早期原型与历史记录 | [旧 README](docs/legacy-readme.md) · [Mod 构建](docs/build_mod.md) · [API 参考](docs/api_reference.md) |

---

## 🙏 致谢与边界说明

- 感谢 [AlphaDefect](https://github.com/hmty-CHEN/AlphaDefect-Public) 开源了高质量的《杀戮尖塔 2》无头仿真环境 `Sts2Headless`、Format-28 观测协议、原地内存快照原语以及铁甲战士初期蒸馏参考教师；
- 感谢 [Spire Zero](https://github.com/shinnku-nikaidou/spire-zero) 为早期 v0.114.0 旁路查询与协议核对提供参考；
- 本项目的轻量等参实体策略网络、100% 无教师零特权公开价值网络、回合边界结算多步 PIMC-PUCT 树搜索、全角色无教师多模式 PPO 管线、Steam 实机 Mod 及全套严格 NoSL 实证审计体系均为独立设计与实现。

---

## 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源。仅包含算法代码、训练/评测脚本、实机 Mod 源码与研究文档，不包含任何《杀戮尖塔 2》游戏受版权保护的资产或程序集。
