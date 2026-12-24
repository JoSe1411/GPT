"""GPT from Karpathy's "Let's build GPT", with an optional KV cache."""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 2048
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 192


class KVCache:
    """Keys and values of every token seen so far, for every layer."""

    def __init__(self, cfg, batch, max_len, like):
        shape = (cfg.n_layer, batch, cfg.n_head, max_len, cfg.n_embd // cfg.n_head)
        self.k = like.new_zeros(shape)
        self.v = like.new_zeros(shape)
        self.len = 0  # advanced by GPT.forward once all layers have written

    def update(self, layer, k, v):
        end = self.len + k.size(2)
        self.k[layer, :, :, self.len:end] = k
        self.v[layer, :, :, self.len:end] = v
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]


class SelfAttention(nn.Module):
    def __init__(self, cfg, layer):
        super().__init__()
        self.layer = layer
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)

    def forward(self, x, mask, cache):
        B, T, C = x.shape
        # (B, T, 3C) -> 3 x (B, heads, T, head_size)
        q, k, v = self.qkv(x).view(B, T, 3, self.n_head, -1).permute(2, 0, 3, 1, 4)
        if cache is not None:
            k, v = cache.update(self.layer, k, v)
        att = q @ k.transpose(-2, -1) * k.size(-1) ** -0.5
        if mask is not None:
            # Finite, not -inf: a padding row has nothing to attend to, and NaNs
            # there would leak into real tokens through 0 * NaN.
            att = att.masked_fill(~mask, torch.finfo(att.dtype).min)
        out = att.softmax(-1) @ v
        return self.proj(out.transpose(1, 2).reshape(B, T, C))


class Block(nn.Module):
    def __init__(self, cfg, layer):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = SelfAttention(cfg, layer)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.ffwd = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.ReLU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
        )

    def forward(self, x, mask, cache):
        x = x + self.attn(self.ln1(x), mask, cache)
        return x + self.ffwd(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None, cache=None, pad=None):
        """With targets: (logits, loss). Without: (last-position logits, None).

        cache: idx holds only the tokens that are not in the cache yet.
        pad:   (B,) number of left-padding tokens in each row.
        """
        start = cache.len if cache is not None else 0
        total = start + idx.size(1)
        cols = torch.arange(total, device=idx.device)
        pos = cols[start:]
        mask = None
        if idx.size(1) > 1:
            mask = pos[:, None] >= cols  # causal; a single new token sees everything
        if pad is not None:
            real = (cols >= pad[:, None])[:, None, None, :]
            mask = real if mask is None else mask & real
            pos = (pos - pad[:, None]).clamp(min=0)

        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x, mask, cache)
        if cache is not None:
            cache.len = total
        x = self.ln_f(x)
        if targets is None:
            return self.lm_head(x[:, -1]), None
        logits = self.lm_head(x)
        return logits, F.cross_entropy(logits.flatten(0, 1), targets.flatten())
