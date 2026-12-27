# Windows 本机实验索引

[项目首页](../README.md) · [研究路线和结果](experiment-roadmap.md) · [本机环境](local-a3-v115.md) · [权重清单](entity-weights.md)

本页按实验的依赖顺序组织。先确认需要的是读取已有结果、复核某轮档案，还是重新训练。下表的状态命令可以直接在仓库根目录运行，不启动训练。各轮的采集、训练和评测命令见左栏链接。

## 1. 准备环境、迁移 G2

游戏为 v0.115.0，铁甲战士 A0，公开观测格式 28。本机使用 Windows、.NET 9、RX 7900 XT 和现有 `.venv` 的原生 ROCm PyTorch。运行时按[本机 A3 指南](local-a3-v115.md)重建。仅用 A3 不需要 G2。G2 实验还会校验 A3 的运行清单、数据和前序报告。下载脚本使用[单独配置的服务器](entity-weights.md)，不会下载游戏、运行时或训练数据。

| 目的 | PowerShell 命令 |
|---|---|
| 离线核对五份权重，预览缺失项 | `& .\scripts\pull-entity-weights.ps1 -IncludeControls -WhatIf` |
| 只下载 G2 | `& .\scripts\pull-entity-weights.ps1 -Password` |
| 下载 G2 及 F3、N3、Old、Fresh | `& .\scripts\pull-entity-weights.ps1 -Password -IncludeControls` |
| 查看本机 A3 任务 | `& .\scripts\start-entity-local.ps1 -Mode Status` |
| 启动或继续本机 A3 蒸馏 | `& .\scripts\start-entity-local.ps1 -Mode Launch -MaxHours 6` |
| 在 A3 的 256 个种子上复测冻结 G2 | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.eval_local_g2` |
| 从 G2 热启动 PPO 短训并配对评测 | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.train_local_g2` |

## 2. 从整局训练到定位失利环节

[本机 A3 与迁移 G2 的同种子比较](local-g2-v115.md)解释了两个同构网络的训练经历。先验证回放来源与第二幕战斗策略，再通过第三幕资源和固定入口对照定位瓶颈。

| 目的 | PowerShell 命令 |
|---|---|
| 查看 [G2 回放来源对照](local-g2-replay.md)的采集、训练与评测进度 | `& .\scripts\start-entity-local.ps1 -Mode ReplayStatus` |
| 查看 [G2、Control、Mixed 各 2,048 局的独立复验](local-g2-confirm.md) | `& .\scripts\start-entity-local.ps1 -Mode ConfirmStatus` |
| 查看[第二幕专项 PPO](local-g2-confirm.md)的训练和配对评测进度 | `& .\scripts\start-entity-local.ps1 -Mode Act2Status` |
| 查看[第二幕战斗与非战斗分拆](local-act2-split.md)的四组进度与新种子比较 | `& .\scripts\start-entity-local.ps1 -Mode SplitStatus` |
| 查看[稳定性复跑与 G2 第二幕战斗专项 PPO](local-g2-combat.md)的进度和配对结果 | `& .\scripts\start-entity-local.ps1 -Mode CombatStatus` |
| 查看[第二幕战斗策略的 4,096 个新种子复验](local-combat-confirm.md) | `& .\scripts\start-entity-local.ps1 -Mode CombatConfirmStatus` |
| 查看[第三幕入口资源和首领战胜负对比](local-act3-resources.md) | `& .\scripts\start-entity-local.ps1 -Mode ResourcesStatus` |

## 3. 分幕 Boss 专项

依次冻结第三幕、第二幕和第一幕学生。表中的 PPO 候选与教师接管组单独记录。当前基线使用三份蒸馏权重。

| 目的 | PowerShell 命令 |
|---|---|
| 查看[第三幕金币、构筑和 Boss 打法对照](local-boss-study.md) | `& .\scripts\start-entity-local.ps1 -Mode BossStatus` |
| 查看[最终 Boss 专项蒸馏和 2,048 局独立评测](local-boss-distill.md) | `& .\scripts\start-entity-local.ps1 -Mode DistillStatus` |
| 查看[Boss 蒸馏的 4,096 个新种子复验](local-boss-distill-confirm.md) | `& .\scripts\start-entity-local.ps1 -Mode DistillConfirmStatus` |
| 查看[最终 Boss 蒸馏后继续训练 PPO 的进度与配对结果](local-boss-ppo.md) | `& .\scripts\start-entity-local.ps1 -Mode BossPPOStatus` |
| 查看[第一、二幕 Boss 战的教师接管对照](local-early-boss.md) | `& .\scripts\start-entity-local.ps1 -Mode EarlyBossStatus` |
| 查看[第二幕 Boss 专项学生的蒸馏和独立评测](local-act2-boss-distill.md) | `& .\scripts\start-entity-local.ps1 -Mode Act2BossStatus` |
| 查看[第二幕 Boss 专项学生的 4,096 个新种子复验](local-act2-boss-confirm.md) | `& .\scripts\start-entity-local.ps1 -Mode Act2BossConfirmStatus` |
| 查看[第一幕 Boss 蒸馏与三幕组合测试](local-act1-boss-distill.md) | `& .\scripts\start-entity-local.ps1 -Mode Act1BossStatus` |
| 查看[第一幕 Boss 专项的 4,096 个新种子复验与战斗损失](local-act1-boss-confirm.md) | `& .\scripts\start-entity-local.ps1 -Mode Act1BossConfirmStatus` |

四份权重和前序档案齐全时，可直接运行一局三幕组合。下例复用已评测种子，仅作运行检查。

~~~powershell
& .\.venv\Scripts\python.exe -X utf8 -m scripts.eval_local_act1_boss --seed LZFC000000
~~~

## 4. 精英战和构筑

| 目的 | PowerShell 命令 |
|---|---|
| 查看[前两幕精英战与第一幕战后选牌的接管对照](local-elite-cards.md) | `& .\scripts\start-entity-local.ps1 -Mode EliteCardsStatus` |
| 查看[前两幕精英战学生的采集、蒸馏和独立评测](local-elite-distill.md) | `& .\scripts\start-entity-local.ps1 -Mode EliteStatus` |

## 如何核对结果

- 输出保存在 `data/runs/`。每轮报告末尾列出对应目录。先看 `manifest.json` 的权重、运行时、代码和种子清单，再看 `progress.json` 和 `summary.json`。有些实验按分区分别记录。
- 在相同开局上比较整局胜负。以每个实验的有效配对或完整三元组为分母，查阅 `excluded` 或未知终局记录。教师接管用于诊断，权重独立运行才计入学生成绩。
- 复跑核对动作和终局，原始分数保持不变。最新精英战实验的首测与复验分别位于 `local-g2-v115-elite-distill-v1/pilot/` 和 `confirm/`。每个目录的 `pairs.csv` 是逐局对照，`diagnostics.json` 是分幕和资源统计。
- 脚本按记录的摘要核对已有产物，部分旧实验还依赖当时的代码和运行时。保留原目录及已有环境。改变已冻结脚本、权重或游戏版本时，另建实验目录和清单。仓库不分发这些本机产物。
