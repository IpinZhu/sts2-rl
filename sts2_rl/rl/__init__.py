"""Online RL 微调：BC warm-start + REINFORCE with baseline。

架构：复用 BCModel 的 encoder + scorer（policy），加 value head 预测 V(s)。
训练：每局采集轨迹 → 算 return → 更新 policy + value head。
"""
