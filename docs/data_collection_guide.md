# 数据采集操作指南

> 目标：用更强 LLM + 人工数据提升 BC 训练数据质量。
> 现有 data/runs/ 是 kimi-k2.6 老师采的（val_acc≈0.60，10 局 0 胜）。

## 一、换更强 LLM 老师采数据

provider 是纯 HTTP 脚本，换模型只需改环境变量。推荐几档：

**Claude 系**（推理强、StS2 战斗决策更稳）：
```powershell
$env:STS2_LLM_PROVIDER="claude"
$env:STS2_LLM_API_KEY="sk-ant-..."        # Anthropic 官方 key
$env:STS2_LLM_MODEL="claude-sonnet-4-5"   # 或 claude-opus-4-1 更强但贵
uv run sts2-play --character ironclad --max-tokens 4096 --debug-settle
```

**OpenAI 系**（gpt-5 战斗决策也不错）：
```powershell
$env:STS2_LLM_PROVIDER="openai"
$env:STS2_LLM_API_KEY="sk-..."
$env:STS2_LLM_MODEL="gpt-5"
uv run sts2-play --character ironclad --max-tokens 4096 --debug-settle
```

**火山方舟换更强模型**（已有 key，只改 model）：
```powershell
$env:STS2_LLM_PROVIDER="openai"
$env:STS2_LLM_BASE_URL="https://ark.cn-beijing.volces.com/api/v3"
$env:STS2_LLM_API_KEY="sk-..."   # 已有的
$env:STS2_LLM_MODEL="doubao-..."  # 换火山方舟上更强的模型
uv run sts2-play --character ironclad --max-tokens 4096 --debug-settle
```

**注意**：新会话要重设环境变量（PowerShell 当前会话有效）。`--debug-settle` 定位卡死用，
正常采数据可去掉。每局约 2-4 分钟，采 50 局约 2-3 小时。数据自动存 `data/runs/*_<provider>.jsonl`。

### 采完验证数据质量

```powershell
uv run python -c "from sts2_rl.bc.data import load_runs, stats; s=load_runs(provider='claude'); st=stats(s); print('样本:', st['total']); print('reward:', st.get('rewards')); print('步数:', st.get('steps'))"
```

reward 越接近正数越好（当前 kimi 数据总 reward 为负）。

## 二、人工录制几局

你正常玩游戏，后台自动采集。每步反推你的动作 + reward，格式和 LLM 采集完全一致。

```powershell
# 先启动游戏 + 加载 mod，然后在 PowerShell：
uv run sts2-record
```

- 采集会等你开始操作后自动启动（检测状态变化）。
- 你正常选角色、出牌、走地图、打怪，不用管采集脚本。
- 终局或 Ctrl+C 停止，数据存 `data/runs/*_human.jsonl`。
- 打 3-5 局完整对局就有价值（人类决策质量远高于 LLM）。
- 脚本会提示明显低效动作（如打攻击牌没造成伤害），可以参考但不用管。

### 人工录制注意事项

1. **操作节奏别太快**：poll_interval 默认 0.5 秒，你操作太快可能漏步。
   连续出牌可以稍微停一下。想更稳可以 `--poll-interval 0.3`。
2. **敌人回合不用操作**：脚本会自动跳过敌人回合的状态变化。
3. **可以中断**：Ctrl+C 安全停止，已采集的数据会保存。
4. **数据格式和 LLM 一致**：provider 字段是 "human"，训练时和 LLM 数据混着用。

## 三、混训 BC

新数据采完后，混训：

```powershell
# 只用新 LLM 老师数据
uv run sts2-train --provider claude --epochs 30 --hidden-dim 256 --n-layers 4

# 混训 LLM + 人工数据（推荐，人工数据质量高但量少）
uv run sts2-train --provider "claude,human" --epochs 30 --hidden-dim 256 --n-layers 4

# 只用人工数据（数据量太少不推荐单独训，但可以验证）
uv run sts2-train --provider human --epochs 30
```

**建议**：先用新 LLM 老师采 30-50 局，再加 3-5 局人工数据混训。
人工数据虽少但质量高，混进去能让模型学到更好的战斗决策模式。

## 四、验证效果

训完用 bc_best.pt 跑 10 局评估对比 baseline：

```powershell
uv run python scripts/eval_bc.py --n-games 10 --no-collect --out-report data\eval\baseline_v3.json
```

对比 baseline_v2.json（0 胜 6 负，avg_steps=157）：看胜率、avg_steps、reward 是否提升。
