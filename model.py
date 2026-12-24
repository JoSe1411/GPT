"""A small GPT, in the shape of GPT-2 and Karpathy's nanoGPT.

Read it top to bottom: GPTConfig -> CausalSelfAttention -> MLP -> Block -> GPT.
Shapes use B = batch size, T = sequence length (<= block_size),
C = n_embd (embedding width), nh = n_head, hs = head size = C // nh, V = vocab_size.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 128  # set from data/meta.pkl in train.py
    block_size: int = 256  # longest context the model sees, in tokens
    n_layer: int = 6       # number of transformer blocks stacked
    n_head: int = 6        # attention heads per block
    n_embd: int = 384      # width of every token's vector
    dropout: float = 0.1   # 0.0 turns dropout off
    use_sdpa: bool = True  # True: PyTorch's fused attention. False: the hand-written version below


class CausalSelfAttention(nn.Module):
    """Every position looks back at itself and earlier positions, never later ones."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must split evenly across heads"
        self.n_head = cfg.n_head
        self.dropout = cfg.dropout
        self.use_sdpa = cfg.use_sdpa
        # One matrix makes query, key and value for all heads at once: C -> 3C.
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        # After the heads are joined back together, mix them: C -> C.
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        # Lower-triangular True/False matrix: row t may see columns 0..t.
        # A buffer moves with .to(device) but is not a trained parameter.
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size), persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        hs = C // self.n_head
        q, k, v = self.qkv(x).split(C, dim=2)              # each (B, T, C)
        # Split C into nh heads of size hs and put the head axis second,
        # so every head does its own attention in parallel.
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)  # (B, nh, T, hs)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)

        if self.use_sdpa:
            # Same maths as the else branch, fused into one fast kernel.
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
            )
        else:
            # How well each query matches each key. Dividing by sqrt(hs) keeps the
            # scores near unit size, so softmax doesn't saturate at the start.
            att = (q @ k.transpose(-2, -1)) / math.sqrt(hs)          # (B, nh, T, T)
            # The causal mask: future positions get -inf, which softmax turns into 0.
            att = att.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
            att = F.softmax(att, dim=-1)                              # each row sums to 1
            att = self.attn_drop(att)
            y = att @ v                                               # (B, nh, T, hs)

        y = y.transpose(1, 2).contiguous().view(B, T, C)   # join the heads: (B, T, C)
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    """Per-position feed-forward layer: widen 4x, GELU, narrow back. No mixing across positions."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Attention (tokens talk to each other), then MLP (each token thinks alone).

    Pre-norm, as in GPT-2: normalise first, then add the result back onto x.
    The plain `x + ...` path is the residual stream; gradients flow straight
    through it, which is what lets deep stacks train.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)  # token id -> vector
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)  # position 0..T-1 -> vector
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)  # vector -> one score per token
        # Weight tying, as in GPT-2: the input embedding and the output layer share
        # one matrix. Fewer parameters, and it usually helps a little.
        self.lm_head.weight = self.wte.weight

        self.apply(self._init_weights)
        # GPT-2 trick: shrink the layers that write into the residual stream, so the
        # stream doesn't grow with depth. One attention proj and one MLP proj per block.
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self):
        """Trained parameters. The tied matrix counts once; the position table is included."""
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence of {T} is longer than block_size {self.cfg.block_size}"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))  # (B, T, C); pos broadcasts over B
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))           # (B, T, V)
        loss = None
        if targets is not None:
            # Every position is one classification problem: which of V tokens comes next?
            # Flatten (B, T) into B*T rows so cross_entropy sees a plain batch.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, stop_ids=None):
        """Extend idx (B, T) by up to max_new_tokens, one token at a time.

        temperature: divides the logits. Below 1 sharpens the choice, above 1 flattens it.
                     0 means always take the single most likely token (greedy).
        top_k:       keep only the k most likely tokens before sampling.
        stop_ids:    optional list of token ids; with batch size 1, stop once the
                     generated tail equals this sequence (for "<|endoftext|>").
        """
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]   # the model can't see further back than this
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]                  # only the last position predicts the next token
            if temperature == 0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                probs = F.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
            if stop_ids and idx.size(0) == 1 and idx[0, -len(stop_ids):].tolist() == list(stop_ids):
                break
        return idx
