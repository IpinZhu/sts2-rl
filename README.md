# Slay the Spire 2 强化学习研究

研究一套能从开局独立打到终局的策略。网络读取玩家可见的局面和当前合法动作，给候选动作打分。主指标是铁甲战士 A0 的整局通关率，采用 NoSL 信息条件。种子仅用于重置环境和配对评测。

## 当前结果 · 2026-12-27

本机 v0.115.0 的冻结基线由 **G2 和三个分幕 Boss 学生**组成。普通决策由 G2 负责，进入 Boss 战后按幕切换到对应学生。独立评测不调用教师或在线搜索。

| 待验证的改动 | 有效配对 | 同批对照 → 加入候选 | 通关率差 | 结论 |
|---|---:|---:|---:|---|
| [第三幕 Boss](docs/local-boss-distill-confirm.md) | 4,095 | 56.02% → 61.05% | +5.03 个百分点 | 保留 |
| [第二幕 Boss](docs/local-act2-boss-confirm.md) | 4,096 | 60.06% → 63.79% | +3.74 个百分点 | 保留 |
| [第一幕 Boss](docs/local-act1-boss-confirm.md) | 4,096 | 63.55% → **65.01%** | +1.46 个百分点 | 保留 |
| [前两幕精英战](docs/local-elite-distill.md) | 4,094 | 63.56% → 65.12% | +1.56 个百分点 | 候选，复验 p = 0.0525 |

每行使用一批独立新种子，前一行保留的策略进入下一行对照。应在同一行比较，增幅不能直接相加。[教师接管精英战的 70.25%](docs/local-elite-cards.md)用于诊断。下一步优先检查无进展战斗，再分开验证两幕精英策略。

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
| 公开观测、候选打分和在线更新 | [实体网络](sts2_rl/entity_student.py)、[早期学生](sts2_rl/student.py)、[PPO](sts2_rl/online_ppo.py) |
| 仿真、采集与蒸馏 | [整局引擎](scripts/train_alphadefect_ppo.py)、[教师与公开输入检查](scripts/study_teacher_guidance.py)、[实体模型训练](scripts/study_entity_architecture.py) |
| 本机策略与评测 | [稳定贪心推理](scripts/stable_g2.py)、[三幕组合](scripts/eval_local_act1_boss.py)、[精英采集](scripts/collect_local_elite.py)、[训练](scripts/train_local_elite.py)、[配对评测](scripts/eval_local_elite.py) |
| 维护与复现 | [运行时补丁](patches/)、[测试](tests/)、[接续说明](AGENTS.md) |

## 环境与早期路线

[AlphaDefect](https://github.com/hmty-CHEN/AlphaDefect-Public) 提供无界面整局环境与教师。[Spire Zero](https://github.com/shinnku-nikaidou/spire-zero) 已验证旁路查询和动作执行。用同一套冻结权重比较纯策略和有限在线搜索仍是研究计划。

旧 STS2MCP 原型保留在仓库，涉及带界面游戏、LLM、人类轨迹、行为克隆和 REINFORCE。维护时查阅[旧 README](docs/legacy-readme.md)、[Mod 构建](docs/build_mod.md)及 [API 参考](docs/api_reference.md)。
