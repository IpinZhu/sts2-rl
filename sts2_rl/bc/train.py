"""BC 训练：加载 claude 数据，训练动作打分模型。

训练流程：
1. 加载 data/runs/*.jsonl（provider=claude）
2. 构建 (state_text, action_texts[], chosen_index) 样本
3. 用 TextTokenizer 编码文本
4. batch 内 padding 到相同 n_actions（用 -inf 分数 mask 掉 padding 的 action）
5. 交叉熵 loss，AdamW 优化
6. checkpoint 保存到 data/models/

CLI: uv run sts2-train
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ..state_summary import describe_action
from .data import load_runs, train_val_split, stats
from .model import BCModel, TextTokenizer


class BCDataset(Dataset):
    """单个样本 = (state_text, action_texts[], chosen_index)。

    action_texts 用 describe_action 生成（跟 LLM 看到的 LEGAL ACTIONS 一致）。

    shuffle=True（训练集）时对 action_texts 做随机置换并同步重映射 chosen_index，
    消除"模型无脑选 idx=0"的位置先验。诊断：data/runs 里 chosen_index 0-2 占
    89.3%、play_card 在 legal_actions 里 100% 排位置 0，模型退化成记位置不看内容。
    打乱后位置先验失效，模型必须看 action_text 内容才能预测对。验证集 shuffle=False
    保持原序，保证评估一致性。
    """

    def __init__(self, samples: list[dict], tokenizer: TextTokenizer, max_len: int = 384,
                 shuffle: bool = False, seed: int | None = None):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.shuffle = shuffle
        # 用独立 Random 让训练打乱可复现（seed 固定时），又不影响全局 random 状态
        import random as _r
        self._rng = _r.Random(seed)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        # 编码每个 action：state_text + action_text 拼接
        action_texts = []
        for i, a in enumerate(s.get("_legal_actions_raw", [])):
            action_texts.append(describe_action(a, s.get("_state_raw", {})))

        # 如果没有 raw legal_actions（data.py 没存），用 legal_text 里的行
        if not action_texts:
            # 从 legal_text 按行拆，去掉 "  N: " 前缀
            lines = s["legal_text"].split("\n")
            action_texts = []
            for line in lines:
                if line.strip() and line.strip()[0].isdigit():
                    # "  0: xxx" -> "xxx"
                    parts = line.split(":", 1)
                    if len(parts) > 1:
                        action_texts.append(parts[1].strip())

        chosen_index = s["chosen_index"]
        n_legal = len(action_texts)

        # 训练时随机打乱 action 顺序，同步重映射 chosen_index。
        # 关键：先建一个 [0..n-1] 的 perm，打乱后 perm[new_pos] = old_pos，
        # 则 old_chosen -> new_chosen = perm.index(old_chosen)。
        if self.shuffle and n_legal > 1 and chosen_index is not None and 0 <= chosen_index < n_legal:
            perm = list(range(n_legal))
            self._rng.shuffle(perm)
            # perm[new_pos] = old_pos，所以 old->new 用反向查表
            old_to_new = {old: new for new, old in enumerate(perm)}
            action_texts = [action_texts[perm[new]] for new in range(n_legal)]
            chosen_index = old_to_new[s["chosen_index"]]

        # 编码每个 (state, action) pair
        all_ids, all_mask = [], []
        for at in action_texts:
            ids, mask = self.tokenizer.encode_pair(s["state_text"], at, max_len=self.max_len)
            all_ids.append(ids)
            all_mask.append(mask)

        return {
            "input_ids": torch.tensor(all_ids, dtype=torch.long),  # (n_actions, seq_len)
            "attention_mask": torch.tensor(all_mask, dtype=torch.long),
            "chosen_index": chosen_index,
            "n_legal": s["n_legal"],
        }


def collate_fn(batch: list[dict], max_actions: int = 20) -> dict:
    """batch 内 padding 到相同 n_actions。

    不足的用 padding（attention_mask 全 0），分数会被 mask 成 -inf。
    max_actions=20：覆盖 95% 样本，crystal_sphere 的极端情况（97 个 action）
    会被截断——如果 chosen_index 被截断，该样本跳过（chosen 设 -1，loss 忽略）。
    """
    max_n = min(max(b["n_legal"] for b in batch), max_actions)
    seq_len = batch[0]["input_ids"].shape[1]

    input_ids = torch.zeros(len(batch), max_n, seq_len, dtype=torch.long)
    attention_mask = torch.zeros(len(batch), max_n, seq_len, dtype=torch.long)
    action_mask = torch.zeros(len(batch), max_n, dtype=torch.bool)  # True=有效 action
    chosen = torch.full((len(batch),), -1, dtype=torch.long)  # -1=跳过（截断）

    for i, b in enumerate(batch):
        n = min(b["n_legal"], max_n)
        input_ids[i, :n] = b["input_ids"][:n]
        attention_mask[i, :n] = b["attention_mask"][:n]
        action_mask[i, :n] = True
        # 只有 chosen_index 在截断范围内才记录标签
        if b["chosen_index"] < n:
            chosen[i] = b["chosen_index"]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "action_mask": action_mask,
        "chosen_index": chosen,
    }


def train(
    data_dir: str = "data/runs",
    out_dir: str = "data/models",
    provider: str | list[str] | None = "claude",
    epochs: int = 20,
    batch_size: int = 4,
    lr: float = 1e-4,
    hidden_dim: int = 256,
    n_layers: int = 4,
    n_heads: int = 4,
    max_len: int = 256,
    val_ratio: float = 0.15,
    seed: int = 42,
    min_steps: int = 10,
    drop_state_types: set[str] | None = None,
    dropout: float = 0.2,
    weight_decay: float = 0.05,
    early_stop_patience: int = 5,
) -> dict:
    """训练 BC 模型。

    正则化（缓解过拟合——history 显示 epoch 13 后 val_loss 持续上涨）：
    - dropout：模型 Transformer + scorer 的 dropout（默认 0.2，原 0.1）
    - weight_decay：AdamW 权重衰减（默认 0.05，原 0.01）
    - early_stop_patience：val_acc 连续 N 轮不创新高则停（默认 5；设 0 关闭）
    数据清洗：min_steps 过滤短局，drop_state_types 丢特定状态样本。
    """

    # 设置设备：ZLUDA 兼容性检测
    device = torch.device("cpu")
    if torch.cuda.is_available():
        try:
            # 测试 ZLUDA 能否执行简单操作
            test = torch.tensor([1.0], device="cuda")
            _ = (test * 2).cpu()
            device = torch.device("cuda")
        except Exception as e:
            print(f"[警告] CUDA 初始化失败（可能是 ZLUDA 兼容问题），回退到 CPU: {e}")

    print(f"== BC 训练 ==")
    print(f"设备: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 加载数据
    print(f"\n== 加载数据 (provider={provider}, min_steps={min_steps}) ==")
    samples = load_runs(
        data_dir, provider=provider,
        min_steps_per_file=min_steps,
        drop_state_types=drop_state_types,
    )
    if not samples:
        print("[错误] 没有数据！")
        return {"error": "no data"}

    s = stats(samples)
    print(f"总样本: {s['total']}")
    print(f"状态分布: {list(s['state_types'].items())[:5]}")
    print(f"动作分布: {list(s['actions'].items())[:5]}")
    print(f"合法动作数: mean={s['n_legal_mean']:.1f}, max={s['n_legal_max']}")

    # train/val split
    train_samples, val_samples = train_val_split(samples, val_ratio=val_ratio, seed=seed)
    print(f"train: {len(train_samples)}, val: {len(val_samples)}")

    # 构建 tokenizer（在训练数据上 fit）
    print("\n== 构建 tokenizer ==")
    tokenizer = TextTokenizer(max_len=max_len)
    # 用所有训练样本的 state_text + legal_text fit tokenizer
    for s in train_samples:
        tokenizer.encode_pair(s["state_text"], s["legal_text"])
    print(f"词表大小: {tokenizer.vocab_size}")

    # 构建 dataset
    # 需要把 legal_actions 原始数据传进去（data.py 没存，重新从文件加载）
    # 简化：直接用 legal_text 的行作为 action_texts
    train_ds = BCDataset(train_samples, tokenizer, max_len=max_len, shuffle=True, seed=seed)
    val_ds = BCDataset(val_samples, tokenizer, max_len=max_len, shuffle=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    # 构建模型
    print("\n== 构建模型 ==")
    model = BCModel(
        vocab_size=tokenizer.vocab_size + 100,  # 留余量
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        max_len=max_len,
        dropout=dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {n_params:,} ({n_params/1e6:.1f}M)")
    print(f"正则化: dropout={dropout}, weight_decay={weight_decay}, early_stop_patience={early_stop_patience}")

    # 优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    # 训练循环
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_acc = 0.0
    no_improve_epochs = 0
    history = []

    print(f"\n== 开始训练 ({epochs} epochs) ==")
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        total_loss = 0
        total_correct = 0
        total_samples = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            action_mask = batch["action_mask"].to(device)
            chosen = batch["chosen_index"].to(device)

            # 跳过 chosen=-1 的样本（legal_actions 被截断）
            valid = chosen >= 0
            if not valid.any():
                continue
            input_ids = input_ids[valid]
            attention_mask = attention_mask[valid]
            action_mask = action_mask[valid]
            chosen = chosen[valid]

            scores = model(input_ids, attention_mask)  # (batch, n_actions)
            # mask 掉 padding 的 action（分数设成 -inf）
            scores = scores.masked_fill(~action_mask, float("-inf"))

            loss = criterion(scores, chosen)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item() * len(chosen)
            preds = scores.argmax(dim=-1)
            total_correct += (preds == chosen).sum().item()
            total_samples += len(chosen)

        scheduler.step()

        train_loss = total_loss / total_samples
        train_acc = total_correct / total_samples

        # 验证
        model.eval()
        val_loss, val_acc, val_samples = 0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                action_mask = batch["action_mask"].to(device)
                chosen = batch["chosen_index"].to(device)

                # 跳过 chosen=-1 的样本
                valid = chosen >= 0
                if not valid.any():
                    continue
                input_ids = input_ids[valid]
                attention_mask = attention_mask[valid]
                action_mask = action_mask[valid]
                chosen = chosen[valid]

                scores = model(input_ids, attention_mask)
                scores = scores.masked_fill(~action_mask, float("-inf"))
                loss = criterion(scores, chosen)

                val_loss += loss.item() * len(chosen)
                preds = scores.argmax(dim=-1)
                val_acc += (preds == chosen).sum().item()
                val_samples += len(chosen)

        val_loss /= max(val_samples, 1)
        val_acc /= max(val_samples, 1)

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch+1:3d}/{epochs} | "
            f"train loss={train_loss:.4f} acc={train_acc:.3f} | "
            f"val loss={val_loss:.4f} acc={val_acc:.3f} | "
            f"{elapsed:.1f}s"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": scheduler.get_last_lr()[0],
        })

        # 保存最佳模型 + early stopping 计数
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve_epochs = 0
            ckpt_path = out_dir / "bc_best.pt"
            torch.save({
                "model_state": model.state_dict(),
                "tokenizer": {"char2id": tokenizer.char2id, "max_len": tokenizer.max_len},
                "config": {
                    "vocab_size": tokenizer.vocab_size + 100,
                    "hidden_dim": hidden_dim,
                    "n_layers": n_layers,
                    "n_heads": n_heads,
                    "max_len": max_len,
                },
                "epoch": epoch + 1,
                "val_acc": val_acc,
            }, ckpt_path)
            print(f"  -> best model saved (val_acc={val_acc:.3f})")
        elif early_stop_patience > 0:
            no_improve_epochs += 1
            if no_improve_epochs >= early_stop_patience:
                print(f"  -> early stop: val_acc 连续 {no_improve_epochs} 轮未创新高，停止训练（best={best_val_acc:.3f}）")
                break

    # save final model + history
    final_path = out_dir / "bc_final.pt"
    torch.save({
        "model_state": model.state_dict(),
        "tokenizer": {"char2id": tokenizer.char2id, "max_len": tokenizer.max_len},
        "config": {
            "vocab_size": tokenizer.vocab_size + 100,
            "hidden_dim": hidden_dim,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "max_len": max_len,
        },
        "epoch": epochs,
        "val_acc": val_acc,
    }, final_path)

    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"\n== done ==")
    print(f"best val_acc: {best_val_acc:.3f}")
    print(f"final: {final_path}")
    print(f"best: {out_dir / 'bc_best.pt'}")

    return {
        "best_val_acc": best_val_acc,
        "final_val_acc": val_acc,
        "epochs": epochs,
        "n_params": n_params,
    }
