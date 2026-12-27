# AR14 复验结果与 AR15 自适应梯度范数实验

日期：2026-12-12。AR14 数值来自用户回传服务器 Status JSON。4096 个全新 AR14E 自然开局，J1 无未知，F2/G2 各有一局截断，不能当作失败；G2−F2 完整配对 4094。

| 模型 | 胜/负/未知 | 已知终局胜率 | Act2 / Act3 | 平均结束楼层 |
|---|---:|---:|---:|---:|
| J1 | 2022/2074/0 | 49.3652% | 3250 / 2504 | 38.1118 |
| F2 | 2027/2068/1 | 49.4994% | 3331 / 2520 | 38.5609 |
| G2 | 2049/2046/1 | 50.0366% | 3356 / 2566 | 38.8452 |

- 主比较 G2−F2：612 gain/590 loss，+0.53737 pp，exact p=0.544723，近似完整配对 95% CI [−1.12257,+2.19731] pp，计划差值界限 [+0.48828,+0.58594] pp。AR13 的 +1.76 pp 整局点估计收窄，未确认梯度投影带来整局提升。
- G2−J1：601/574，+0.65934 pp，p=0.448167；F2−J1：619/614，+0.12210 pp，p=0.909312。
- 值得注意的次指标：G2−J1 Act2 +2.61294 pp，p=0.0000201254；F2−J1 Act2 +1.97802 pp，p=0.00166731；G2−F2 Act2 仅 +0.63508 pp，p=0.317698。进入后续幕、最终通关没有对应大小的确定收益。这说明继续联合训练的前段生存信号比投影专属收益强，仍需独立确认其具体成因。
- G2 两个不同测试集点估计均约 50%，保留为工程候选初始权重，不宣称大于 50% 的真实通关率或统计优于 F2/J1。梯度投影本身不作为正式改进。AR13 梯度范数中位数比约 0.053、cosine 近零、全局裁剪 100%，提供测量驱动的下一轮假设：控制教师梯度幅值，而不再优先改方向。

## AR15 预先指定方案

| 分支 | 初始权重/anchor | 梯度混合 |
|---|---|---|
| F3 (fixed) | 冻结 G2 | gP + 0.2 * grad(teacher CE) |
| N3 (balance) | 冻结 G2 | gP + lambda * grad(teacher CE)，逐 actor optimizer step 调权 |

这里 gP 指 PPO actor、entropy 和 anchor KL 正则的合成梯度；critic 使用 detached actor feature，独立更新、不参与范数匹配。先以相同权重 0.2 得到教师梯度 gT，令 r=||gT||/||gP||，在两者非零时 N3 scale=clamp(0.15/r,0.5,4.0)，lambda=0.2*scale，即范围 [0.1,0.8]。零或未定义比率时保留 0.2；非有限值拒绝。系数是从梯度计算后取出的标量，不对系数本身反传。两组采用加法，没有投影；两模型相同初始化、critic、AdamW、全局梯度裁剪 0.5、PPO 与 KL 参数、采样温度和训练预算。不是同时改变投影和权重。目标比不是保证值，受 clamp、minibatch 状态、梯度相关和 AdamW 等影响。

- 继承 AR11 的 12 更新、2 critic-only warmup、32 局/update、8192 优化样本/update、batch64、1 epoch、temperature=.2、actor LR 1e-5、critic LR 3e-4、clip=.1、entropy=.001、anchor KL=.5、gamma=1 的完整终局奖励。每分支 384 局、98304 优化样本、1280 actor optimizer steps。若同质 actor 批次则明确失败，不悄悄改变步数；未知样本不标成负。恢复按完整更新保存，时间预算内未完成的更新丢弃。
- 同一 AR11 公共 replay corpus，配额 2:1:1、batch64、81920 teacher 样本/分支。新 replay index offset=2560；两个分支每步相同 index，但缓存样本仍可能重复；不声称新教师数据。不再调用教师或搜索。训练前 server smoke 检查实际公共 replay 梯度、CUDA 和目标范数比；其用于数学校验的合成 actor 分量不进入任何训练。
- 逐步存原始/实际范数比、权重、上下限触发次数、cosine 与 clip，记录真实到达目标的比例。拟合后固定 greedy，在新 1024 个 AR15E 种子上评估，每分支重复 G2 基线。主比较 N3−F3，辅助 N3−G2、F3−G2。AR14E 仅用于独立的旧模型复验，不进入 AR15 训练或 early stopping。Compare 重算已存配对，拒绝已知终局 baseline 不一致。
- 源 AR14 driver SHA256 da07616f6d95a4c48e119d66452a52104867aefabd96e8f3caaf9970a22f722a；递归复核 AR13/AR14 模型、计划、数据和逐局评估，不写回源实验。新目录 fixed/balance/compare-ar15-v1。
- 若 N3 真正提高范数比而整局没有改善，不能直接认为梯度幅值是主要瓶颈；以后再考察后段状态覆盖、信用分配、teacher replay 更新等变量。若有明显正信号，用新种子冻结验证而不复用测试集做选参。

## 运行

把本包解压到项目根目录（仅新增 scripts、tests、docs 文件）。建议在项目本地 PyTorch 环境执行 `python -m unittest discover -s tests -p test_entity_ar15.py -v`；首次运行也会在服务器验证源档案和真实梯度。

```powershell
& .\scripts\start-entity-ar15.ps1 -Mode Fixed -MaxHours 6 -Password
& .\scripts\start-entity-ar15.ps1 -Mode Balance -MaxHours 6 -Password -AllowParallel
& .\scripts\start-entity-ar15.ps1 -Mode FixedStatus -Password
& .\scripts\start-entity-ar15.ps1 -Mode BalanceStatus -Password
# 都 complete 后
& .\scripts\start-entity-ar15.ps1 -Mode Compare -Password
```

并行启动时检查 RAM≥6 GiB、可用 GPU VRAM≥3072 MiB；不足则顺序运行。存在峰值风险，不保证后续显存无 OOM。重跑相同 mode 继续。源验证不包括在 6 小时预算内。当前环境 6 项纯逻辑和归档模拟测试通过，2 项真正 PyTorch 测试因无 PyTorch/仓库而跳过。已验证嵌入 controller 与 payload，未在 Windows PowerShell 或真实服务器实跑。

## AR17 稳定环境复评（2026-12-12）

沿用 AR15 的 1,024 个自然开局种子和 G2、F3、N3 冻结权重，使用修正 Trial 展示编号的格式 28 引擎，每四局启动一批新进程，并验证新局战斗胜场从 0 开始。AR16 的三组两两对照各 12/12 对在策略输入、动作与终局上匹配。AR17 三个检查点均有 1,024 个已知终局。

| 检查点 | AR15 已知终局胜率 | AR17 胜局与胜率 | 同检查点配对变化 | 败转胜 / 胜转败 |
|---|---:|---:|---:|---:|
| G2 | 49.27% | 570/1,024（55.66%） | +6.35 个百分点 | 187 / 122 |
| F3 | 47.36% | 541/1,024（52.83%） | +5.47 个百分点 | 193 / 137 |
| N3 | 46.78% | 543/1,024（53.03%） | +6.25 个百分点 | 189 / 125 |

G2 的 AR15 归档有一局截断，配对差基于 1,023 个完整配对。各检查点都有约三成种子的胜负发生翻转。该变化衡量同一权重对评测口径的敏感度，涵盖进程隔离和 Trial 特征修正的联合影响。

| AR17 通关率比较 | 差值（百分点） | 配对精确检验双侧 p | 近似配对 95% 区间（百分点） |
|---|---:|---:|---:|
| N3 − F3（主比较） | +0.20 | 0.953 | [−3.08, +3.47] |
| G2 − N3 | +2.64 | 0.133 | [−0.67, +5.94] |
| G2 − F3 | +2.83 | 0.105 | [−0.47, +6.14] |

N3 相对 F3 的点估计从 AR15 的 −0.59 变为 +0.20 个百分点，仍未确认梯度范数平衡带来通关收益。G2 在同一批种子的两次评测中点估计均最高，适合作为当前复验基线，领先幅度仍需独立种子验证。

服务器归档在 `entity-stable-eval-ar17-v1/run/`，隔离引擎 SHA-256 为 `3a4e1362361cd1245317f5678b751e51dfca8b17e2dc82f99e8d3d87a272a63f`。
