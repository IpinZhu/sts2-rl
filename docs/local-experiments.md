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

## 5. 防循环护栏与等参统一单模型（当前冻结基线）

详见[防循环护栏与 `Unified-128x4` 完整报告](local-unified-128x4.md)。公共推理、语料与护栏逻辑已解耦到 `sts2_rl/local_core.py`、`sts2_rl/corpus.py` 和 `sts2_rl/stall_guard.py`，不修改既有冻结脚本。

| 目的 | PowerShell 命令 |
|---|---|
| 复现防循环护栏回归与 256 种子独立无漂移对照 | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.eval_stall_guard_regression` |
| 采集 576 种子 v0.115.0 整局教师与三幕基线双轨迹语料 | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.collect_unified_whole_game` |
| 训练单一等参网络 `Unified-128x4`（1,526,657 参数） | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.train_unified_student` |
| 2,048 种子配对首测与 128 局反序复跑核对 | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.eval_unified_student` 与 `--repeat` |
| `Unified-128x4` 8 锚点 NoSL 隐状态扰动审计 | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_unified_nosl` |
| 4,096 种子冻结复验与 128 局反序复跑核对 | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.confirm_unified_student` |
| [同语料 `64×2` 容量消融训练与 1,024 种子三路评测](local-ablation-and-a10-probe.md) | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.train_ablation_64x2` 与 `scripts.eval_capacity_ablation` |
| [512 种子铁甲战士 A10 三路零样本摸底](local-ablation-and-a10-probe.md) | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.eval_a10_probe` |

## 6. RQ2：严格 NoSL 有限在线战斗搜索（冻结同权重对照）

详见 [RQ2 在线战斗搜索报告](local-rq2-search.md)。基于冻结 `Unified-128x4.pt` 权重实现两阶段风险门控 CRN 战斗搜索（[combat_search.py](../sts2_rl/combat_search.py)），产物保存在 `data/runs/local-rq2-search-v1/`。

| 目的 | PowerShell 命令 |
|---|---|
| 三项 NoSL 隔离、隐牌置顶与动态池反序确定性审计 | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_rq2_search_nosl` |
| 64 种子 A10 搜索机制校准集（`scout_fast` / `scout` / `fast`） | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.eval_rq2_search --mode bench --preset scout_fast` |
| 512 种子 A10 配对先导评测（`LZR1000000`–`LZR10001FF`） | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.eval_rq2_search --mode a10 --preset scout_fast` |
| 512 种子 A0 配对先导评测（`LZR0000000`–`LZR0001FF`） | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.eval_rq2_search --mode a0 --preset scout_fast` |

## 7. Steam 实机连接 Mod（`Sts2RlBridge`）

详见 [Steam 实机 Mod 指南](live-mod.md)。面向 v0.115.0 Steam 正式版，在游戏内右上角提供中文 Top-3 建议与自动代打热键（`F8`/`F9`/`F6`/`F7`）。

| 目的 | PowerShell 命令 |
|---|---|
| 构建并安装 Mod 到 Steam 目录 | `powershell -ExecutionPolicy Bypass -File .\scripts\install_live_mod.ps1` |
| 启动本地 `Unified-128x4` 推理服务 | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.serve_live_mod` |

## 8. 铁甲战士 A10 跨进阶域迁移（R1/R2）与强底座 RQ2 搜索

详见 [A10 跨进阶域迁移与强底座 RQ2 报告](local-a10-unified.md)。第一轮（R1 `Unified-A0A10-128x4`）从冻结 `Unified-128x4.pt` 热启动完成 A10 `24.24% → 50.93%` 与 A0 `90.22% → 93.84%`；第二轮（R2 `Unified-A0A10-R2-128x4`）在本机以 R1 在策略采集 1,152 种子 A10 DAgger 语料并合并本机 A0 锚点，进一步推进至 A10 `56.25%`（`LZNE` 1,024）/ A0 `95.80%`（`LZNC` 1,024）；叠加严格 NoSL `scout_fast` 搜索后达到 A0 `97.06%`（`p = 0.0414`）/ A10 `58.24%`。

| 目的 | 命令 |
|---|---|
| Windows 一键同步 v0.115.0 运行时与冻结权重到服务器并自检 | `powershell -ExecutionPolicy Bypass -File .\scripts\sync_v115_to_server.ps1` |
| 远程 Linux 服务器 R1 冒烟 / 后台启动 / 查进度 | `./scripts/run_server_a10_migration.sh smoke` / `start 16` / `status` |
| R1 分步运行（Linux 或 Windows） | `python -X utf8 -u -m scripts.collect_a10_migration_corpus` / `scripts.train_a10_unified` / `scripts.eval_a10_unified --mode both --repeat` |
| R2 在策略 A10 DAgger 采集（1,152 种子）与训练（20,480 步） | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.collect_a10_dagger_r2 --envs 32` 与 `scripts.train_a10_unified_r2` |
| R2 vs R1 1,024 A10 + 1,024 A0 配对评测与 128 局反序核对 | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.eval_a10_unified_r2 --mode both --repeat` |
| 强底座 R2 叠加 RQ2 严格 NoSL 搜索（512 A10 + 512 A0） | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.eval_rq2_on_strong --mode both --preset scout_fast --width 24` |

## 9. 纯无教师在线整局强化学习（v1 诊断与 v2 `ReST-EM + Exact-Fork DPO`）

从 `Unified-A0A10-R2-128x4.pt` 热启动，**全程零教师模型加载或查询**，仅用严格 NoSL 公开观测与整局胜负回报：
- **v1 诊断（`scripts/train_a10_teacher_free_ppo.py`）**：全步 `T=0.60` PPO 在远程服务器跑至 83 轮时将 `T=0.60` 采样胜率由 `~40%` 抬升至 `~48–50%` 且保持 A0 `96.09%` 零遗忘，但贪心验证从 `56.64%` 降至 `47.66%`（三幕 Boss `69.71% → 59.22%`），定位出全步高温探索与贪心目标失配。
- **v2 方案（`Unified-A0A10-RL2-128x4`，`sts2_rl/teacher_free_rest.py`）**：改为去重聚焦分岔探索（`action_equiv_key`，`p_group < 0.65, min_p >= 0.20, Top-3`，本机 32 种子探针采样胜率 `52.1%` 紧贴贪心 `53.1%` 且翻盘 `60%` 贪心败局），每轮 `128 A10 × 4 + 32 A0 × 2 = 576` 局自博弈，采用软目标 ReST-EM + 精确同状态首次分岔 DPO + 双 KL 锚定，每轮后做 256 A10 + 256 A0 贪心验证与软回滚保护，共 16 轮（9,216 局），结束后在全新盲测集 `1,024 A10 (RL2E) + 1,024 A0 (RL2C)` 配对评测与 128 局反序复跑核对。

| 目的 | 命令 |
|---|---|
| Windows 一键增量同步 `Unified-A0A10-R2-128x4.pt`、拉取最新代码并自检服务器 | `powershell -ExecutionPolicy Bypass -File .\scripts\sync_v115_to_server.ps1` |
| 远程 Linux 服务器 v2 冒烟 / 后台全量启动 / 查看每轮贪心曲线 / 优雅暂停 | `./scripts/run_server_teacher_free_rest.sh smoke` / `start 16` / `status` / `stop` |
| 分步运行（Linux 或 Windows） | `python -X utf8 -u -m scripts.train_a10_teacher_free_rest --envs 16` 与 `scripts.eval_a10_teacher_free_rest --mode both --repeat --envs 16` |

## 10. 无教师公开价值网络与价值引导随机 MPC（`PublicValue-128x4`）

详见[无教师公开价值网络与价值引导随机 MPC 报告](local-value-mpc.md)。零教师自博弈采集 11,520 局（2,769,078 条公开状态），两阶段防过拟合训练多任务 `EntityValueNet`（`PublicValue-128x4.pt`，三幕双 Boss `AUROC=0.9012, ECE=1.27%`），通过局外 `branch` 未来隔离与动态池反序确定性审计，在 512 种子 A0 盲测以 `1.5×` 耗时取得 `95.70% → 96.48%`（`+4/-0` 零回退），A10 盲测进三幕 `+9` 但因火堆血量偏置总胜 `57.23% → 56.64%`（`p=0.845`）。

| 目的 | PowerShell 命令 |
|---|---|
| 采集 11,520 局零教师自博弈价值语料（5 分片可断点续采） | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.collect_value_corpus --envs 28` |
| 两阶段防过拟合训练多任务公开价值网络 `PublicValue-128x4.pt` | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.train_public_value_net` |
| 局外 `branch` + 战斗 `reseed` 零根污染与反序确定性 NoSL 审计 | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.audit_value_mpc_nosl` |
| 64 种子消融校准与 512 种子 A10/A0 盲测（如 `ooc_noshop`） | `& .\.venv\Scripts\python.exe -X utf8 -u -m scripts.eval_value_mpc --mode a10 --preset ooc_noshop --width 28` |

## 11. 全角色严格 NoSL 纯无教师多模式 PPO（`DEFECT` / `REGENT` / `SILENT`）

详见[全角色纯无教师多模式 RL 报告](local-multichar-teacher-free.md)。基于通用引擎 [`sts2_rl/char_rl.py`](../sts2_rl/char_rl.py)（混合战斗课程 + 整局公开塑形 + 真实牌组 Boss 快照池 + Shared Actor-Critic），**全程零外部教师、零特权特征**，在 512 独立盲测种子（零截断、`64/64` 反序一致）上验证三位新角色 A0 显著突破：`DEFECT` `10.35% → 24.22% (S1) → 30.08% (S2v2)`（`p = 1.22×10⁻¹⁵`）、`REGENT` `3.71% → 15.62%`（`p = 1.64×10⁻¹⁰`）、`SILENT` `0.20% → 4.69%`（`p = 1.55×10⁻⁶`，进二幕 `9.6% → 92.8%`）。

| 目的 | 命令 |
|---|---|
| 本机任意角色纯无教师多模式 PPO 训练（如 `DEFECT` / `NECROBINDER` / `FOOL`） | `& .\.venv\Scripts\python.exe -X utf8 -u scripts/train_char_teacher_free_ppo.py --character DEFECT --ascension 0 --shared-critic` |
| 512 种子跨角色盲测配对复验 + 64 局反序确定性核对 | `& .\.venv\Scripts\python.exe -X utf8 -u scripts/eval_char_policy.py --character DEFECT --treatment <best.pt> --out <dir>` |
| 远程 Linux 服务器任意角色 Stage 1 / Stage 2 后台运行与状态查询 | `./scripts/run_server_char_tf_ppo.sh start REGENT 16` / `stage2 SILENT 16` / `status REGENT` |

## 12. 铁甲战士 A10 扩容对照（`256×6`）与 RQ2 多步 PIMC-PUCT 树搜索

- **扩容与方案 2 对照（2026-12-31 远程 4060 Ti 盲测完成）**：在同一 178 万 R2 语料上将等参网络扩至 `Unified-A0A10-256x6`（6,580,737 参数，SHA-256 `8e589623...`），1,024 种子盲测与 `R2 (128×4)` 统计打平（A10 `LZXE`：`53.67% → 54.45%`, `net=+8, p=0.701`；A0 `LZXC`：`95.80% → 95.21%`, `net=-6, p=0.567`；另 1,024 种子 `LZYE` A10 达 `55.76%`）；`DEFECT` A0 Stage 3 与铁甲战士 A10 方案 2（Shared-Critic 双 Boss 连打 PPO）均证实成熟主干在 `Shared Critic` + 大步长 `aKL` 漂移下会冲垮前两幕（`DEFECT` 保持 `S2v2` `30.08%`，铁甲战士保持 `55.76%`）。
- **RQ2 Stage 2：严格 NoSL 多步 PIMC-PUCT 战斗树搜索（[`sts2_rl/puct_search.py`](../sts2_rl/puct_search.py)，详见[完整报告](local-puct-rq2.md)）**：固定冻结 `Unified-A0A10-R2-128x4.pt` 策略先验与 100% 无教师公开价值网络 `PublicValue-128x4.pt` 叶估值，在多个独立 `reseed(keep_top=True, rewards=True)` 确定化世界内基于多槽位内存快照（`snapshot=slot`）展开多步多回合 PUCT 树，通过 Linux 端三项严格 NoSL 与反序确定性审计（`4/4`、`6/6`、`6/6`）。64 种子校准消融证实回合中途纯叶估值 `all_eb_pure` 为 `+0.00 pp`，改为敌方回合结算混合模式 `all_eb_turn` 跃升至 `67.19% (+7.81 pp)`；冻结后在全新 512 种子双盲测中取得：A10（`LPPE`，零截断、`64/64` 反序一致）**`293/512 (57.23%) → 320/512 (62.50%)`**（**`+27`，`+5.27 pp`, 95% CI `[+1.26, +9.28]`, `p = 0.0132`**，三幕双 Boss 胜率 `67.98% → 72.73%`，三幕 Boss 死亡分别减少 `-5 / -6 / -18`，墙钟 `75.6×`）；A0（`LPPC`，511 有效对 + 1 截断局 `LPPC00018A`，`64/64` 反序一致）**`488/511 (95.50%) → 491/511 (96.09%)`**（`+3`, `+0.59 pp`, `p = 0.678`, `bounds=[+2, +3]`, 仅 `0.85` 改判/局，墙钟 `118.8×`）。

| 目的 | 命令 |
|---|---|
| 本机 `Unified-A0A10-256x6` 训练与 1,024 种子盲测 | `& .\.venv\Scripts\python.exe -X utf8 -u scripts/train_a10_unified_256x6.py` 与 `scripts/eval_a10_unified_256x6.py` |
| RQ2 多步 PIMC-PUCT 三项严格 NoSL 零污染与反序确定性审计 | `& .\.venv\Scripts\python.exe -X utf8 -u scripts/audit_puct_search_nosl.py --device cuda --envs 4` |
| 64 种子 A10 消融校准（5 套 PUCT 预设）与 512 种子 A10/A0 盲测 | `& .\.venv\Scripts\python.exe -X utf8 -u scripts/eval_puct_search.py --mode calib --preset boss3_turn --envs 16` |
| 远程 Linux 服务器全自动审计 + 校准 + 冻结双盲测流水线 | `./scripts/run_server_puct_rq2.sh start 16` / `status` / `stop` |

## 如何核对结果

- 输出保存在 `data/runs/`。每轮报告末尾列出对应目录。先看 `manifest.json` 的权重、运行时、代码和种子清单，再看 `progress.json` 和 `summary.json`。有些实验按分区分别记录。
- 在相同开局上比较整局胜负。以每个实验的有效配对或完整三元组为分母，查阅 `excluded` 或未知终局记录。教师接管用于诊断，权重独立运行才计入学生成绩。
- 复跑核对动作和终局，原始分数保持不变。最新统一单模型实验的语料、训练、首测与 4,096 复验分别位于 `local-unified-v115-v1/` 下的 `corpus/`、`training-128x4/`、`pilot-128x4/` 与 `confirm-128x4/`，防循环回归位于 `local-stall-guard-v1/`。
- 脚本按记录的摘要核对已有产物，部分旧实验还依赖当时的代码和运行时。保留原目录及已有环境。改变已冻结脚本、权重或游戏版本时，另建实验目录和清单。仓库不分发这些本机产物。
