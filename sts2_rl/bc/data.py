"""BC 数据加载：从 data/runs/*.jsonl 构建 Dataset。

数据格式（每行一个 JSON）：
    {step, state_type, state, legal_actions, chosen_index, chosen_action, ...}

BC 任务：给定 state 文本，预测 chosen_index（legal_actions 下标）。
用 summarize_state(state) + render_legal_actions(legal, state) 生成文本输入，
跟 LLM 决策时看到的 prompt 完全一致——这样 BC 学的就是模仿 LLM 的决策。

支持：过滤 provider、过滤空动作、过滤短局、丢弃指定 state_type、train/val split。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterator

# 延迟 import：data 模块不应依赖 torch（可以先测数据加载逻辑）
# torch Dataset 在 model.py 里再继承


def load_runs(
    data_dir: str = "data/runs",
    provider: str | list[str] | None = "claude",
    min_steps_per_file: int = 10,
    drop_state_types: set[str] | None = None,
) -> list[dict]:
    """加载所有 jsonl 文件，返回样本列表。

    每个样本：{state_text, legal_text, chosen_index, n_legal, state, legal_actions,
              chosen_action, file, step}
    provider: 加载指定 provider 的数据。支持字符串("claude")、列表(["claude","human"])、
        逗号分隔字符串("claude,human")、None=全部。混训 LLM+human 数据时用列表。
    min_steps_per_file: 跳过步数太少的文件（mod_error 早期终止的短局是纯噪声，
        默认 10；设 0 关闭）。历史数据里大量 0-7 步短局是连接失败/500 噪声，
        BC 学不到东西反而稀释有效信号。
    drop_state_types: 丢弃特定 state_type 的样本（如 {"crystal_sphere"} 避免学
        卡循环的 toggle 流程）。默认 None=不丢。
    """
    from ..state_summary import summarize_state, render_legal_actions

    samples = []
    files = sorted(Path(data_dir).glob("*.jsonl"))
    n_skipped_short = 0

    for fn in files:
        records = []
        with open(fn, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))

        if not records:
            continue

        # 检查 provider（支持字符串/列表/逗号分隔/None）
        file_provider = records[0].get("provider", "")
        if provider:
            # 归一化成 set
            if isinstance(provider, str):
                want = set(p.strip() for p in provider.split(",") if p.strip())
            else:
                want = set(provider)
            if file_provider not in want:
                continue

        # 过滤太短的文件
        if min_steps_per_file > 0 and len(records) < min_steps_per_file:
            n_skipped_short += 1
            continue

        for rec in records:
            state = rec.get("state") or {}
            legal = rec.get("legal_actions") or []
            chosen_idx = rec.get("chosen_index")
            chosen_action = rec.get("chosen_action")

            # 跳过无动作记录（可能是终局/空局）
            if chosen_idx is None or chosen_action is None:
                continue
            if not legal:
                continue
            if chosen_idx < 0 or chosen_idx >= len(legal):
                continue

            # 丢弃指定 state_type 的样本（如 crystal_sphere 卡循环）
            st = state.get("state_type", "?")
            if drop_state_types and st in drop_state_types:
                continue

            # 生成文本（跟 LLM 看到的完全一致）
            state_text = summarize_state(state)
            legal_text = render_legal_actions(legal, state)

            samples.append({
                "state_text": state_text,
                "legal_text": legal_text,
                "chosen_index": chosen_idx,
                "n_legal": len(legal),
                "state_type": state.get("state_type", "?"),
                "chosen_action": chosen_action.get("action", "?"),
                "file": fn.name,
                "step": rec.get("step", 0),
            })

    return samples


def train_val_split(
    samples: list[dict], val_ratio: float = 0.15, seed: int = 42
) -> tuple[list[dict], list[dict]]:
    """按文件分 train/val（同一局的数据不能跨 split，避免数据泄露）。"""
    import random

    rng = random.Random(seed)

    # 按文件分组
    file_groups: dict[str, list[dict]] = {}
    for s in samples:
        file_groups.setdefault(s["file"], []).append(s)

    files = sorted(file_groups.keys())
    rng.shuffle(files)

    n_val = max(1, int(len(files) * val_ratio))
    val_files = set(files[:n_val])

    train, val = [], []
    for f in files:
        if f in val_files:
            val.extend(file_groups[f])
        else:
            train.extend(file_groups[f])

    return train, val


def stats(samples: list[dict]) -> dict:
    """统计样本分布。"""
    from collections import Counter

    state_types = Counter(s["state_type"] for s in samples)
    actions = Counter(s["chosen_action"] for s in samples)
    n_legal_dist = Counter(s["n_legal"] for s in samples)

    return {
        "total": len(samples),
        "state_types": dict(state_types.most_common()),
        "actions": dict(actions.most_common()),
        "n_legal_dist": dict(sorted(n_legal_dist.items())),
        "n_legal_max": max(n_legal_dist.keys()) if n_legal_dist else 0,
        "n_legal_mean": sum(s["n_legal"] for s in samples) / max(len(samples), 1),
    }
