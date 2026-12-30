# Slay the Spire 2 强化学习研究

研究一套能从开局独立打到终局的策略。网络读取玩家可见的局面和当前合法动作，给候选动作打分。主指标是铁甲战士 A0 的整局通关率，采用 NoSL 信息条件。种子仅用于重置环境和配对评测。

## 当前结果 · 2026-12-29

本机 v0.115.0 的冻结基线为**单一等参实体注意力网络 `Unified-128x4`**（`width=128, layers=4`，1,526,657 参数，与此前四权重三幕 Boss 组合 1,550,084 总参几乎等参）。单份权重处理整局全部战斗与非战斗决策，无场景路由，独立评测不调用教师、在线搜索或防循环护栏。

| 待验证的改动 | 有效配对 | 同批对照 → 加入候选 | 通关率差 | 结论 |
|---|---:|---:|---:|---|
| [第三幕 Boss](docs/local-boss-distill-confirm.md) | 4,095 | 56.02% → 61.05% | +5.03 个百分点 | 保留（前序） |
| [第二幕 Boss](docs/local-act2-boss-confirm.md) | 4,096 | 60.06% → 63.79% | +3.74 个百分点 | 保留（前序） |
| [第一幕 Boss](docs/local-act1-boss-confirm.md) | 4,096 | 63.55% → 65.01% | +1.46 个百分点 | 保留（前序四权重基线） |
| [前两幕精英战](docs/local-elite-distill.md) | 4,094 | 63.56% → 65.12% | +1.56 个百分点 | 候选，复验 p = 0.0525 |
| [等参统一单模型 `Unified-128x4`](docs/local-unified-128x4.md) | 4,095 | 64.22% → **89.55%** | **+25.32 个百分点** | **冻结为 A0 基线** |
| [跨进阶 R1 `Unified-A0A10-128x4`](docs/local-a10-unified.md) | 1,023 (A0/A10) | A0 90.22% → **93.84%**<br>A10 24.24% → **50.93%** | A0 **+3.62 pp**<br>A10 **+26.69 pp** | 显著正迁移（`p=0.00215` / `2.61e-44`） |
| [跨进阶 R2 `Unified-A0A10-R2-128x4`](docs/local-a10-unified.md) | 1,024 (A0/A10) | A0 94.92% → **95.80%**<br>A10 53.03% → **56.25%** | A0 **+0.88 pp**<br>A10 **+3.22 pp** | **最新跨进阶候选**（零截断，128/128 一致） |

每行使用一批独立新种子，前一行保留的策略进入下一行对照。应在同一行比较，增幅不能直接相加。[教师接管精英战的 70.25%](docs/local-elite-cards.md)用于诊断。同轮验证的[公开历史防循环护栏](docs/local-unified-128x4.md)已解决 `LZJC0007A9` 和 `LZJC000871` 截断，且在 256 个独立种子上零漂移、0 增 0 减。后续[同语料容量消融与 A10 摸底](docs/local-ablation-and-a10-probe.md)确认扩容独立贡献 `+7.53 pp`；[RQ2 严格 NoSL 有限在线战斗搜索](docs/local-rq2-search.md)在冻结 `Unified-128x4` 同权重下取得 511 对 A10 `27.40% → 34.64%`（`+7.24 pp, p=2.19e-4`）与 A0 `90.41% → 93.15%`（`+2.74 pp, p=0.0201`），而在最新强候选 [`Unified-A0A10-R2-128x4`](docs/local-a10-unified.md)（四批独立盲测累计纯前向 **A10 `56.22%` / A0 `95.83%`**）同权重下将 510 对 **A0 推升至 `97.06%`**（`+1.96 pp, p=0.0414`）；配套完成的[无教师公开价值网络 `PublicValue-128x4` 与价值引导随机 MPC](docs/local-value-mpc.md)（三幕双 Boss `AUROC=0.9012, ECE=1.27%`）以仅 `1.5×` 墙钟开销在 512 对 A0 盲测取得 `95.70% → 96.48%`（`+4/-0` 零回退），并在 A10 上定位出单步价值前瞻的火堆短视回血边界。

## 从哪里开始

- **看实验结论**　[阶段总结与技术路线](docs/experiment-roadmap.md)串联服务器训练、本机迁移、专项蒸馏和待验证问题。[研究纲要](docs/research-outline.md)保留问题定义、信息边界与原始验收记录。
- **运行本机实验**　先读 [Windows 与 ROCm 环境](docs/local-a3-v115.md)和[权重清单](docs/entity-weights.md)，再按[本机实验索引](docs/local-experiments.md)选择对应阶段。Git 仓库提供代码、补丁和报告。游戏文件、模型、数据集和运行档案需另备。
- **看服务器实验**　v0.114.0 的 G2 在 AR18 通关 1,137/2,048（55.52%）。[AR19](docs/ar19-paired.md) 至 [AR22](docs/ar22-act2-action-replay.md)研究第二幕接管、蒸馏和单步替换。两个游戏版本的成绩分开报告。

已有本机环境时，在仓库根目录用 PowerShell 查看最新结果和运行测试。

~~~powershell
& .\scripts\start-entity-local.ps1 -Mode Act1BossConfirmStatus
& .\scripts\start-entity-local.ps1 -Mode EliteStatus
& .\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests
~~~

## 代码导航

| 任务 | 入口 |
|---|---|
| 公开观测、候选打分和核心模块 | [实体网络](sts2_rl/entity_student.py)、[防循环护栏](sts2_rl/stall_guard.py)、[战斗搜索](sts2_rl/combat_search.py)、[本机核心](sts2_rl/local_core.py)、[紧凑语料](sts2_rl/corpus.py)、[早期学生](sts2_rl/student.py)、[PPO](sts2_rl/online_ppo.py) |
| 仿真、采集与蒸馏 | [整局引擎](scripts/train_alphadefect_ppo.py)、[教师与公开输入检查](scripts/study_teacher_guidance.py)、[实体模型训练](scripts/study_entity_architecture.py)、[统一整局采集](scripts/collect_unified_whole_game.py)、[统一单模训练](scripts/train_unified_student.py) |
| 本机策略与评测 | [统一首测](scripts/eval_unified_student.py)、[统一复验](scripts/confirm_unified_student.py)、[NoSL 审计](scripts/audit_unified_nosl.py)、[RQ2 搜索评测](scripts/eval_rq2_search.py)、[RQ2 NoSL 审计](scripts/audit_rq2_search_nosl.py)、[护栏回归](scripts/eval_stall_guard_regression.py)、[稳定贪心推理](scripts/stable_g2.py)、[三幕组合](scripts/eval_local_act1_boss.py) |
| Steam 实机桥接 Mod | [使用指南](docs/live-mod.md)、[Sts2RlBridge](mod/Sts2RlBridge/ModEntry.cs)、[本地推理服务](scripts/serve_live_mod.py)、[一键安装脚本](scripts/install_live_mod.ps1) |
| 维护与复现 | [运行时补丁](patches/)、[测试](tests/)、[接续说明](AGENTS.md) |

## 环境与早期路线

[AlphaDefect](https://github.com/hmty-CHEN/AlphaDefect-Public) 提供无界面整局环境与教师。[Spire Zero](https://github.com/shinnku-nikaidou/spire-zero) 已验证旁路查询和动作执行。基于冻结 `Unified-128x4` 同权重的[RQ2 严格 NoSL 有限在线战斗搜索先导验证](docs/local-rq2-search.md)已完成。

旧 STS2MCP 原型保留在仓库，涉及带界面游戏、LLM、人类轨迹、行为克隆和 REINFORCE。维护时查阅[旧 README](docs/legacy-readme.md)、[Mod 构建](docs/build_mod.md)及 [API 参考](docs/api_reference.md)。
