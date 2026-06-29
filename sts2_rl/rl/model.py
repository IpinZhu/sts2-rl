"""RL 模型：BCModel + value head。

复用 BC 的 encoder + scorer（policy 部分），新增 value head 预测 V(s)。
value head 取所有 (state, action) pair 的 [CLS] 均值作为 state 表示 → MLP → 标量。
这样复用 BC encoder 学到的 state 表示，不破坏 BC 权重。

加载：BC checkpoint 的 model_state 只含 encoder/scorer 权重，value_head 随机初始化。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..bc.model import BCModel


class RLModel(BCModel):
    """BC policy + value head。forward 返回 (scores, value)。"""

    def __init__(
        self,
        vocab_size: int = 5000,
        hidden_dim: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        max_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__(vocab_size, hidden_dim, n_layers, n_heads, max_len, dropout)
        # value head：state 表示 → V(s) 标量
        # state 表示 = 所有 action pair 的 [CLS] 均值（复用 BC encoder）
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        input_ids: torch.Tensor,  # (batch, n_actions, seq_len)
        attention_mask: torch.Tensor,  # (batch, n_actions, seq_len)
        action_mask: torch.Tensor | None = None,  # (batch, n_actions) True=有效
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 (scores, value)。
        scores: (batch, n_actions) 每个 action 的分数
        value: (batch,) V(s) 标量
        """
        batch, n_actions, seq_len = input_ids.shape

        # 展平成 (batch * n_actions, seq_len) 共享编码
        flat_ids = input_ids.view(batch * n_actions, seq_len)
        flat_mask = attention_mask.view(batch * n_actions, seq_len)

        # embedding + encoder
        x = self.token_emb(flat_ids)
        x = self.pos_emb(x)
        key_mask = (flat_mask == 0)
        x = self.encoder(x, src_key_padding_mask=key_mask)  # (B*N, L, H)

        # 取 [CLS] 位置输出
        cls_out = x[:, 0, :]  # (B*N, H)

        # policy: scorer 打分
        scores = self.scorer(cls_out).squeeze(-1)  # (B*N,)
        scores = scores.view(batch, n_actions)

        # value: 所有有效 action 的 [CLS] 均值 → value_head → V(s)
        cls_batch = cls_out.view(batch, n_actions, -1)  # (B, N, H)
        if action_mask is not None:
            # 用 action_mask 加权均值（忽略 padding 的 action）
            mask_f = action_mask.float().unsqueeze(-1)  # (B, N, 1)
            n_valid = mask_f.sum(dim=1).clamp(min=1.0)  # (B, 1)
            state_repr = (cls_batch * mask_f).sum(dim=1) / n_valid  # (B, H)
        else:
            state_repr = cls_batch.mean(dim=1)  # (B, H)

        value = self.value_head(state_repr).squeeze(-1)  # (B,)
        return scores, value

    @torch.no_grad()
    def act(
        self,
        input_ids: torch.Tensor,  # (1, n_actions, seq_len)
        attention_mask: torch.Tensor,
        action_mask: torch.Tensor,
        temperature: float = 1.0,
    ) -> tuple[int, float, float]:
        """推理时采样一个 action。返回 (action_idx, log_prob, value)。

        masked softmax 采样（不是 argmax），保留探索性。
        temperature < 1 更确定，> 1 更随机。
        """
        scores, value = self.forward(input_ids, attention_mask, action_mask)
        scores = scores.squeeze(0)  # (n_actions,)
        value = value.item()

        # mask 掉无效 action
        mask = action_mask.squeeze(0)  # (n_actions,)
        scores = scores.masked_fill(~mask, float("-inf"))

        # softmax 采样
        probs = torch.softmax(scores / temperature, dim=-1)
        # 处理 NaN（全部 mask 的极端情况）
        if torch.isnan(probs).any():
            probs = mask.float() / mask.float().sum()
        dist = torch.distributions.Categorical(probs=probs)
        idx = int(dist.sample().item())
        log_prob = float(dist.log_prob(torch.tensor(idx)).item())
        return idx, log_prob, value
