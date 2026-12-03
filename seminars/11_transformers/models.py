"""SASRec and BERT4Rec, following the papers and original author implementations.

SASRec: kang205/SASRec (model.py, modules.py).
BERT4Rec: FeiSun/BERT4Rec (modeling.py, run.py).
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SASRecBlock(nn.Module):
    """Single-head attention and a d -> d -> d ReLU feed-forward network."""

    def __init__(self, hidden_dim, dropout):
        super().__init__()
        self.attention_norm = nn.LayerNorm(hidden_dim, eps=1e-8)
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.attention_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(hidden_dim, eps=1e-8)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.Dropout(dropout),
        )

    def forward(self, x, padding_mask):
        # The author's implementation normalizes Q and its residual, but not K/V.
        normalized = self.attention_norm(x)
        q, k, v = self.query(normalized), self.key(x), self.value(x)
        scores = q @ k.transpose(-1, -2) / math.sqrt(x.size(-1))
        future = torch.ones(x.size(1), x.size(1), dtype=torch.bool, device=x.device).triu(1)
        blocked = future[None] | padding_mask[:, None, :]
        # A finite mask also keeps all-padding query rows finite with left padding.
        scores = scores.masked_fill(blocked, torch.finfo(scores.dtype).min)
        weights = self.attention_dropout(scores.softmax(dim=-1))
        attended = (weights @ v).masked_fill(padding_mask[:, :, None], 0)
        x = normalized + attended
        normalized = self.ffn_norm(x)
        x = normalized + self.ffn(normalized)
        return x.masked_fill(padding_mask[:, :, None], 0)


class SASRec(nn.Module):
    """Original single-head SASRec with shifted targets and sampled BCE."""

    def __init__(self, num_items, max_history=200, hidden_dim=64,
                 num_heads=1, num_layers=2, dropout=0.2):
        super().__init__()
        if num_heads != 1:
            raise ValueError("Original SASRec uses one attention head.")
        self.num_items = num_items
        self.max_history = max_history
        self.item_embedding = nn.Embedding(num_items + 1, hidden_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_history, hidden_dim)
        self.input_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([SASRecBlock(hidden_dim, dropout) for _ in range(num_layers)])
        self.output_norm = nn.LayerNorm(hidden_dim, eps=1e-8)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.xavier_uniform_(module.weight)
                if isinstance(module, nn.Linear):
                    nn.init.zeros_(module.bias)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

    def forward(self, input_ids):
        # Right-align positions: shortening the input preserves recent position IDs.
        length = input_ids.size(1)
        positions = torch.arange(self.max_history - length, self.max_history, device=input_ids.device)
        padding_mask = input_ids == 0
        x = self.item_embedding(input_ids) * math.sqrt(self.item_embedding.embedding_dim)
        x = self.input_dropout(x + self.position_embedding(positions))
        x = x.masked_fill(padding_mask[:, :, None], 0)
        for block in self.blocks:
            x = block(x, padding_mask)
        return self.output_norm(x).masked_fill(padding_mask[:, :, None], 0)

    def item_logits(self, hidden):
        logits = F.linear(hidden, self.item_embedding.weight)
        logits[..., 0] = -torch.inf
        return logits

    def loss(self, input_ids, targets, negatives=None):
        selected = targets > 0
        hidden = self(input_ids)[selected]
        if negatives is None:
            # Real tracks occupy rows 1..N; class indices for cross-entropy start at zero.
            logits = F.linear(hidden, self.item_embedding.weight[1:])
            return F.cross_entropy(logits, targets[selected] - 1)
        positive_scores = (hidden * self.item_embedding(targets[selected])).sum(dim=-1)
        negative_scores = (hidden * self.item_embedding(negatives[selected])).sum(dim=-1)
        return (F.softplus(-positive_scores) + F.softplus(negative_scores)).mean()

    def predict(self, history):
        # Evaluation histories are right-padded; SASRec consumes left-padded input.
        lengths = (history > 0).sum(dim=1)
        index = torch.arange(history.size(1), device=history.device)[None]
        index = index - (history.size(1) - lengths[:, None])
        left_padded = history.gather(1, index.clamp(min=0)).masked_fill(index < 0, 0)
        return self.item_logits(self(left_padded)[:, -1])


class BERT4RecBlock(nn.Module):
    """Bidirectional multi-head attention, post-LN, and a d -> 4d -> d GELU FFN."""

    def __init__(self, hidden_dim, num_heads, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout,
                                               batch_first=True)
        self.attention_norm = nn.LayerNorm(hidden_dim, eps=1e-12)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim), nn.GELU(),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim, eps=1e-12)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, padding_mask):
        attended, _ = self.attention(x, x, x, key_padding_mask=padding_mask, need_weights=False)
        x = self.attention_norm(x + self.dropout(attended))
        return self.ffn_norm(x + self.dropout(self.ffn(x)))


class BERT4Rec(nn.Module):
    """Original BERT4Rec encoder and transformed, tied masked-item prediction head."""

    def __init__(self, num_items, max_history=200, hidden_dim=64,
                 num_heads=2, num_layers=2, dropout=0.2):
        super().__init__()
        self.num_items = num_items
        self.max_history = max_history
        self.mask_id = num_items + 1
        self.item_embedding = nn.Embedding(num_items + 2, hidden_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_history + 1, hidden_dim)
        self.embedding_norm = nn.LayerNorm(hidden_dim, eps=1e-12)
        self.input_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            BERT4RecBlock(hidden_dim, num_heads, dropout) for _ in range(num_layers)
        ])
        # The author code also normalizes the GELU projection before tied scoring.
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim, eps=1e-12),
        )
        self.output_bias = nn.Parameter(torch.zeros(num_items + 1))
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.trunc_normal_(module.weight, std=0.02, a=-0.04, b=0.04)
                if isinstance(module, nn.Linear):
                    nn.init.zeros_(module.bias)
            if isinstance(module, nn.MultiheadAttention):
                nn.init.trunc_normal_(module.in_proj_weight, std=0.02, a=-0.04, b=0.04)
                nn.init.zeros_(module.in_proj_bias)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

    def forward(self, input_ids):
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        x = self.item_embedding(input_ids) + self.position_embedding(positions)
        x = self.input_dropout(self.embedding_norm(x))
        for block in self.blocks:
            x = block(x, input_ids == 0)
        return x

    def item_logits(self, hidden):
        projected = self.output_projection(hidden)
        logits = F.linear(projected, self.item_embedding.weight[:self.num_items + 1], self.output_bias)
        logits[..., 0] = -torch.inf
        return logits

    def loss(self, input_ids, targets):
        selected = targets > 0
        logits = self.item_logits(self(input_ids)[selected])
        return F.cross_entropy(logits, targets[selected])

    def predict(self, history):
        lengths = (history > 0).sum(dim=1)
        inputs = F.pad(history, (0, 1))
        rows = torch.arange(len(history), device=history.device)
        inputs[rows, lengths] = self.mask_id
        return self.item_logits(self(inputs)[rows, lengths])
