"""BC 模型：状态文本编码 + 动作打分（pointer network 思路）。

输入：state_text + 每个 legal_action 的文本
模型：小型 Transformer 编码器（字符/词级），对 (state, action) pair 打分
输出：每个 action 的分数，softmax 后选最高

为什么不用固定维度分类：不同状态的 legal_actions 数量差异巨大（1-98），
无法用固定输出维度。改为对每个 action 打分，选 argmax。

设计：共享编码器编码 state_text 和 action_text，拼接后取 [CLS] → MLP → 分数。
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class TextTokenizer:
    """字符级 tokenizer（中文+英文混合，简单可靠，不需要预训练词表）。

    把文本编码成 token id 序列。支持中文（每字一个 token）和英文（每字一个 token）。
    特殊 token: [PAD]=0, [CLS]=1, [SEP]=2
    """

    PAD = 0
    CLS = 1
    SEP = 2

    def __init__(self, max_len: int = 512):
        self.max_len = max_len
        # 字符词表，动态构建
        self.char2id: dict[str, int] = {}
        # 预留特殊 token
        self.char2id["[PAD]"] = 0
        self.char2id["[CLS]"] = 1
        self.char2id["[SEP]"] = 2
        self._next_id = 3

    def _get_id(self, ch: str) -> int:
        if ch not in self.char2id:
            self.char2id[ch] = self._next_id
            self._next_id += 1
        return self.char2id[ch]

    def encode(self, text: str, max_len: Optional[int] = None) -> tuple[list[int], list[int]]:
        """编码文本为 (token_ids, attention_mask)。截断到 max_len。"""
        ml = max_len or self.max_len
        # [CLS] + tokens + [SEP]
        tokens = [self.CLS]
        for ch in text:
            tokens.append(self._get_id(ch))
            if len(tokens) >= ml - 1:
                break
        tokens.append(self.SEP)

        # padding
        attn = [1] * len(tokens) + [0] * (ml - len(tokens))
        tokens = tokens + [self.PAD] * (ml - len(tokens))
        return tokens[:ml], attn[:ml]

    def encode_pair(self, text_a: str, text_b: str, max_len: Optional[int] = None) -> tuple[list[int], list[int]]:
        """编码文本对：[CLS] text_a [SEP] text_b [SEP]"""
        ml = max_len or self.max_len
        tokens = [self.CLS]
        for ch in text_a:
            tokens.append(self._get_id(ch))
            if len(tokens) >= ml - 2:
                break
        tokens.append(self.SEP)
        for ch in text_b:
            tokens.append(self._get_id(ch))
            if len(tokens) >= ml - 1:
                break
        tokens.append(self.SEP)

        attn = [1] * len(tokens) + [0] * (ml - len(tokens))
        tokens = tokens + [self.PAD] * (ml - len(tokens))
        return tokens[:ml], attn[:ml]

    @property
    def vocab_size(self) -> int:
        return self._next_id

    def save(self, path: str):
        import json
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"char2id": self.char2id, "max_len": self.max_len}, f)

    def load(self, path: str):
        import json
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.char2id = data["char2id"]
        self.max_len = data["max_len"]
        self._next_id = max(self.char2id.values()) + 1


class PositionalEmbedding(nn.Module):
    """正弦位置编码。"""

    def __init__(self, max_len: int, hidden_dim: int):
        super().__init__()
        pe = torch.zeros(max_len, hidden_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, hidden_dim, 2).float() * (-torch.log(torch.tensor(10000.0)) / hidden_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, hidden_dim) -> 加上位置编码。"""
        return x + self.pe[:, : x.size(1), :]


class BCModel(nn.Module):
    """BC 动作打分模型。

    对每个 (state_text, action_text) pair 打分，softmax 后选最高。
    共享 Transformer 编码器，对 state+action 拼接编码，取 [CLS] → MLP → 分数。
    """

    def __init__(
        self,
        vocab_size: int = 5000,
        hidden_dim: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        max_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        # nn.Embedding 用 _sparse=False（默认）应该兼容 ZLUDA。
        # 不用 padding_idx 避免 sparse gradient path。
        self.vocab_size = vocab_size
        self.token_emb = nn.Embedding(vocab_size, hidden_dim)
        self.pos_emb = PositionalEmbedding(max_len, hidden_dim)
        # 用 ReLU 代替 GELU：ZLUDA 对 GELU 的某些 kernel 支持不稳定
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, n_layers)
        # [CLS] → 标量分数
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        input_ids: torch.Tensor,  # (batch, n_actions, seq_len)
        attention_mask: torch.Tensor,  # (batch, n_actions, seq_len)
    ) -> torch.Tensor:
        """返回每个 action 的分数 (batch, n_actions)。"""
        batch, n_actions, seq_len = input_ids.shape

        # 展平成 (batch * n_actions, seq_len) 共享编码
        flat_ids = input_ids.view(batch * n_actions, seq_len)
        flat_mask = attention_mask.view(batch * n_actions, seq_len)

        # embedding
        x = self.token_emb(flat_ids)  # (B*N, L, H)
        x = self.pos_emb(x)  # 位置编码

        # transformer encoder
        # attention_mask 需要转成 bool (True=attend, False=ignore)
        key_mask = (flat_mask == 0)  # (B*N, L) True=padding
        x = self.encoder(x, src_key_padding_mask=key_mask)  # (B*N, L, H)

        # 取 [CLS] 位置（index 0）的输出
        cls_out = x[:, 0, :]  # (B*N, H)

        # 打分
        scores = self.scorer(cls_out).squeeze(-1)  # (B*N,)
        return scores.view(batch, n_actions)


    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """推理时返回 argmax 下标。"""
        scores = self.forward(input_ids, attention_mask)
        return scores.argmax(dim=-1)
