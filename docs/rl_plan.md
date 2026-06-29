# 阶段 5：RL 微调规划

> 2026-06-28 草案，待 baseline 评估结果确认后定稿。

## 核心阻塞：吞吐

真游戏经 STS2MCP HTTP API，~1 动作/秒，RL 训练循环完全不可行。
**必须自建 Python 快速模拟器**。调研未找到现成 StS1/StS2 Python 模拟器可复用。

## 模拟器设计（优先级递减）

1. **战斗引擎**（最高）：卡牌打出（cost/energy/damage/block）、敌人 AI（intents/attacks）、
   状态效果（vulnerable/weak/strength）、抽牌/弃牌堆、药水、核心遗物。
   Ironclad 起始牌组 5 种（Strike×3/Defend×4/Bash×1 + Burning Blood），
   Act 1 敌人有限。基础引擎约 500-1000 行。
2. **地图导航**（低复杂度）：图遍历，N 节点 + 类型（Monster/Elite/Shop/Rest/Unknown/Treasure/Boss），
   每节点 2-4 next_options。
3. **卡牌奖励/商店/休息点**（中等）：3 选 1、金币购买、回血/升级。离散选择，无复杂动态。
4. **事件**（低优先）：随机结果表，NEOW 起始事件重要，其余可简化。
5. **可延后**：crystal_sphere 小游戏、treasure room 详细遗物交互（只建模 ~5 个核心遗物）。

## 算法：PPO + Action Masking

- BC 模型已对每个合法动作输出分数（pointer-network），PPO 把 argmax 换成
  masked softmax 采样 + log_prob 计算。架构天然兼容。
- 非法动作 mask：logits 设 -inf 再 softmax（Huang & Ontanon 2020；
  stable-baselines3 MaskablePPO 同理）。
- 变长动作空间：模型输出 N 个分数（每个合法动作一个），masked softmax 只在这 N 个上归一化。
- 自写 PPO 循环（不用 stable-baselines3，因模型架构自定义）：
  - log_prob = log_softmax(logits_masked)[chosen_idx]
  - Advantage = GAE（lambda=0.95, gamma=0.99）
  - Clip ratio=0.2, 4 epochs/batch, batch_size=256 transitions

## Reward Shaping

env.py 已有 dense reward（保留）：
- hp_delta: 1.0（玩家血量变化）
- enemy_hp_delta: 0.2（对敌伤害）
- block_gained: 0.1
- floor_advance: 2.0
- win/lose: +100/-100

新增建议：
- 能量浪费惩罚：end_turn 时未花能量 -0.01/点
- reward 按 floor/act 缩放：×(1.0 + 0.1*act)，后期决策权重更高
- lose penalty -100 保持主导

## BC Warm-Start

1. 直接加载 `bc_best.pt` 权重到 PPO policy 网络（同架构）。
2. 加独立 value head：MLP(hidden_dim→hidden_dim→1)，取 state 的 [CLS] embedding 预测 V(s)，随机初始化。
3. 前 10-20 轮 PPO 冻结 encoder 防灾难性遗忘，解冻后用更低 lr（encoder 1e-5，value head 3e-4）。
4. 早期加 KL penalty 到 BC policy（系数 0.1→0 衰减），防止偏离教师太远。
5. 预期需 ~1000-5000 模拟对局才能看到 BC 之上的提升。

## 实施路径

1. 先建战斗模拟器（单场战斗能跑通，复用 legal_actions.py 的动作推导）。
2. 模拟器接 BC 模型验证：BC 在模拟器里的胜率应接近真游戏里的胜率（校准）。
3. 加 PPO 训练循环 + value head。
4. 模拟器训练 → 真游戏验证（周期性用 sts2-bc-play 跑真局看迁移效果）。
