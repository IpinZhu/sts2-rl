"""REINFORCE with baseline 训练循环。

每局采集轨迹 → 算 return G_t → 更新 policy (log_prob * advantage) + value head (MSE)。
checkpoint 每局保存（防游戏闪退丢数据），按 episode return 保存 best。

REINFORCE with baseline:
- advantage A_t = G_t - V(s_t)  (baseline 减方差)
- policy loss = -mean(log_prob(a_t|s_t) * A_t.detach())
- value loss = MSE(V(s_t), G_t.detach())
- 总 loss = policy_loss + value_weight * value_loss

为什么不用 PPO/AWAC：实现复杂，REINFORCE 够简单，100 局内能看到提升。
value baseline 已大幅降方差（相比纯 REINFORCE）。

CLI: uv run sts2-rl-train
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F


def compute_returns(rewards: list[float], gamma: float) -> list[float]:
    """算每个时间步的 return G_t = sum_{k>=t} gamma^{k-t} * r_k。
    从后往前累加，O(T)。
    """
    returns = [0.0] * len(rewards)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


def train_rl(
    env,
    model_path: str = "data/models/bc_best.pt",
    out_dir: str = "data/models",
    episodes: int = 50,
    gamma: float = 0.99,
    lr_policy: float = 1e-4,
    lr_value: float = 1e-3,
    value_loss_weight: float = 0.5,
    temperature: float = 1.0,
    max_steps: int = 3000,
    character: str = "ironclad",
    seed: str | None = None,
    device: str = "auto",
    checkpoint_every: int = 1,
    verbose: bool = True,
) -> dict:
    """Online RL 训练：BC warm-start + REINFORCE with baseline。

    每局：
    1. RLAgent 采集轨迹 (state, action, reward)
    2. 算 return G_t
    3. 重新 forward 算 log_prob + value
    4. policy loss = -log_prob * (G_t - V(s_t))
    5. value loss = MSE(V(s_t), G_t)
    6. backward + step
    7. 保存 checkpoint（防游戏闪退）
    """
    from ..rl_agent import RLAgent

    def log(msg: str):
        if verbose:
            print(msg, flush=True)

    # 设备
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            try:
                test = torch.tensor([1.0], device="cuda")
                _ = (test * 2).cpu()
            except Exception as e:
                print(f"[警告] CUDA 初始化失败，回退 CPU: {e}")
                device = "cpu"
    dev = torch.device(device)

    # RL agent（内部加载 BC warm-start + value head）
    agent = RLAgent(
        env=env, model_path=model_path, max_steps=max_steps,
        character=character, seed=seed, device=device, temperature=temperature,
        verbose=verbose,
    )
    # 复用 agent 的 model + tokenizer 做训练（agent 内部已加载 BC 权重）
    model = agent.model
    tokenizer = agent.tokenizer

    # 从 agent 获取 BC config（用于保存 checkpoint）
    ckpt = torch.load(model_path, map_location=dev, weights_only=False)
    cfg = ckpt["config"]
    real_vocab = ckpt["model_state"]["token_emb.weight"].shape[0]

    # optimizer：policy（encoder+scorer）用低 lr，value head 用高 lr
    policy_params = [p for n, p in model.named_parameters() if "value_head" not in n]
    value_params = [p for n, p in model.named_parameters() if "value_head" in n]
    optimizer = torch.optim.AdamW([
        {"params": policy_params, "lr": lr_policy},
        {"params": value_params, "lr": lr_value},
    ], weight_decay=0.01)

    log("== RL 训练 ==")
    log(f"BC warm-start: {model_path}")
    log(f"设备: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))
    log(f"episodes={episodes}, gamma={gamma}, temperature={temperature}")
    log(f"lr_policy={lr_policy}, lr_value={lr_value}, value_weight={value_loss_weight}")
    n_params = sum(p.numel() for p in model.parameters())
    log(f"参数量: {n_params:,} ({n_params/1e6:.2f}M)")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_return = float("-inf")
    history = []

    log(f"\n== 开始训练 ({episodes} episodes) ==")

    for ep in range(episodes):
        t0 = time.time()
        model.eval()  # rollout 时 eval（关闭 dropout）

        # 采集一局轨迹
        trajectory, summary = agent.run()

        rollout_time = time.time() - t0
        steps = summary["steps"]
        ep_return = summary["return"]

        if not trajectory:
            log(f"Ep {ep+1:3d}/{episodes} | 轨迹为空（terminal={summary['terminal']}），跳过")
            history.append({"ep": ep + 1, "steps": 0, "return": 0.0, "terminal": summary["terminal"],
                            "policy_loss": 0, "value_loss": 0, "rollout_sec": rollout_time})
            continue

        # 算 return
        rewards = [t["reward"] for t in trajectory]
        returns = compute_returns(rewards, gamma)

        # 训练：重新 forward 算 log_prob + value，累积 loss
        model.train()
        optimizer.zero_grad()

        total_policy_loss = 0.0
        total_value_loss = 0.0
        n_valid = 0

        for t, ret in zip(trajectory, returns):
            if t["input_ids"] is None:
                continue
            input_ids = t["input_ids"].to(dev)
            attention_mask = t["attention_mask"].to(dev)
            action_mask = t["action_mask"].to(dev)
            chosen_idx = t["chosen_idx"]

            scores, value = model(input_ids, attention_mask, action_mask)
            scores = scores.squeeze(0)  # (n_actions,)
            value = value.squeeze(0)  # scalar

            # masked softmax
            mask = action_mask.squeeze(0)
            scores = scores.masked_fill(~mask, float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            # 防 NaN（极端情况）
            if torch.isnan(probs).any() or (probs < 0).any():
                continue
            dist = torch.distributions.Categorical(probs=probs)
            log_prob = dist.log_prob(torch.tensor(chosen_idx, device=dev))

            advantage = ret - value.detach()
            total_policy_loss += -log_prob * advantage
            total_value_loss += F.mse_loss(value, torch.tensor(ret, device=dev))
            n_valid += 1

        if n_valid == 0:
            log(f"Ep {ep+1:3d}/{episodes} | 无有效训练样本，跳过")
            continue

        policy_loss = total_policy_loss / n_valid
        value_loss = total_value_loss / n_valid
        loss = policy_loss + value_loss_weight * value_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        train_time = time.time() - t0 - rollout_time
        total_time = time.time() - t0

        log(
            f"Ep {ep+1:3d}/{episodes} | "
            f"steps={steps} return={ep_return:.1f} | "
            f"p_loss={policy_loss.item():.4f} v_loss={value_loss.item():.4f} | "
            f"{total_time:.0f}s (rollout {rollout_time:.0f}s)"
        )

        history.append({
            "ep": ep + 1,
            "steps": steps,
            "return": ep_return,
            "terminal": summary["terminal"],
            "victory": summary.get("victory"),
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "rollout_sec": rollout_time,
            "train_sec": train_time,
        })

        # checkpoint：每 checkpoint_every 局保存
        if (ep + 1) % checkpoint_every == 0 or ep == episodes - 1:
            ckpt_path = out_dir / "rl_latest.pt"
            torch.save({
                "model_state": model.state_dict(),
                "tokenizer": {"char2id": tokenizer.char2id, "max_len": tokenizer.max_len},
                "config": {
                    "vocab_size": real_vocab,
                    "hidden_dim": cfg["hidden_dim"],
                    "n_layers": cfg["n_layers"],
                    "n_heads": cfg["n_heads"],
                    "max_len": cfg["max_len"],
                },
                "episode": ep + 1,
                "return": ep_return,
            }, ckpt_path)

            # best model（按 return）
            if ep_return > best_return:
                best_return = ep_return
                best_path = out_dir / "rl_best.pt"
                torch.save({
                    "model_state": model.state_dict(),
                    "tokenizer": {"char2id": tokenizer.char2id, "max_len": tokenizer.max_len},
                    "config": {
                        "vocab_size": real_vocab,
                        "hidden_dim": cfg["hidden_dim"],
                        "n_layers": cfg["n_layers"],
                        "n_heads": cfg["n_heads"],
                        "max_len": cfg["max_len"],
                    },
                    "episode": ep + 1,
                    "return": ep_return,
                }, best_path)
                log(f"  -> best return={ep_return:.1f} (ep {ep+1})")

    # 保存 history
    with open(out_dir / "rl_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    log(f"\n== RL 训练完成 ==")
    log(f"best return: {best_return:.1f}")
    log(f"latest: {out_dir / 'rl_latest.pt'}")
    log(f"best: {out_dir / 'rl_best.pt'}")
    log(f"history: {out_dir / 'rl_history.json'}")

    return {"best_return": best_return, "episodes": episodes, "history": history}
