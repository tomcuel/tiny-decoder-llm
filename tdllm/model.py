"""Decoder-only Transformer, Llama-style: RMSNorm, RoPE, grouped-query attention, SwiGLU, no biases."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


# ---------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------
class RMSNorm(nn.Module):
    """Like LayerNorm without mean-centering and bias."""

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()  # normalise in fp32 for stability
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.type_as(x) * self.weight


# ---------------------------------------------------------
# Rotary positional embeddings (RoPE)
# Each (q, k) pair of channels is rotated by an angle ∝ position, so q·k depends only on the
# *relative* distance between tokens
# ---------------------------------------------------------
def precompute_rope(head_dim, max_len, theta=10000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))  # (hd/2,)
    t = torch.arange(max_len).float()
    freqs = torch.outer(t, inv_freq)              # (T, hd/2)
    emb = torch.cat([freqs, freqs], dim=-1)       # (T, hd)
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x, cos, sin):
    # x: (B, H, T, hd)   cos/sin: (T, hd)
    return (x * cos + rotate_half(x) * sin).type_as(x)


# ---------------------------------------------------------
# KV cache: keep past keys/values so generation only processes the new token
# ---------------------------------------------------------
class KVCache:
    def __init__(self):
        self.k = None
        self.v = None

    @property
    def length(self):
        return 0 if self.k is None else self.k.size(2)

    def update(self, k, v):
        if self.k is None:
            self.k, self.v = k, v
        else:
            self.k = torch.cat([self.k, k], dim=2)
            self.v = torch.cat([self.v, v], dim=2)
        return self.k, self.v


# ---------------------------------------------------------
# Causal self-attention with grouped-query attention
# ---------------------------------------------------------
class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

    def forward(self, x, cos, sin, kv_cache=None):
        B, T, _ = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(k, v)      # cache stores only the n_kv_heads (that's the GQA saving)

        # GQA: each K/V head is shared by a group of query heads
        rep = self.n_heads // self.n_kv_heads
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        S = k.size(2)  # total key length (past + current)
        if T == S:                     # normal training / prompt prefill
            attn_mask, is_causal = None, True
        elif T == 1:                   # decoding one token: it may see everything before it
            attn_mask, is_causal = None, False
        else:                          # several new tokens on top of a cache
            attn_mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
            is_causal = False

        # Uses FlashAttention / memory-efficient kernels when available
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            is_causal=is_causal,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(y)


# ---------------------------------------------------------
# Feed-forward: SwiGLU
# ---------------------------------------------------------
class SwiGLU(nn.Module):
    """(SiLU(x W_gate) ⊙ x W_up) W_down"""

    def __init__(self, cfg):
        super().__init__()
        hidden = cfg.hidden_dim
        self.w_gate = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w_up = nn.Linear(cfg.d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


# ---------------------------------------------------------
# Transformer block (pre-norm)
# ---------------------------------------------------------
class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, kv_cache=None):
        x = x + self.resid_dropout(self.attn(self.attn_norm(x), cos, sin, kv_cache))
        x = x + self.ffn(self.ffn_norm(x))
        return x


# ---------------------------------------------------------
# Sampling
# ---------------------------------------------------------
def sample_next(logits, temperature=1.0, top_k=None, top_p=None):
    """logits: (B, vocab) -> next ids: (B, 1). temperature 0 = greedy."""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)

    logits = logits.float() / temperature

    if top_k is not None:                                    # keep the k most likely tokens
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = float("-inf")

    if top_p is not None and top_p < 1.0:                    # nucleus: smallest set with prob ≥ p
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = sorted_logits.softmax(dim=-1)
        remove = (probs.cumsum(dim=-1) - probs) > top_p      # always keeps the top token
        sorted_logits[remove] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)

    return torch.multinomial(logits.softmax(dim=-1), num_samples=1)


# ---------------------------------------------------------
# The full decoder-only LM
# ---------------------------------------------------------
class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight   # same matrix for input and output

        cos, sin = precompute_rope(cfg.head_dim, cfg.context_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # GPT-2 style init; residual output projections scaled down by depth
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())  # tied weights counted once

    def forward(self, idx, targets=None, kv_caches=None, all_logits=False):
        B, T = idx.shape
        start = kv_caches[0].length if kv_caches is not None else 0
        assert start + T <= self.cfg.context_len, "sequence longer than context_len"

        x = self.drop(self.tok_emb(idx))
        cos = self.rope_cos[start : start + T]
        sin = self.rope_sin[start : start + T]
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, None if kv_caches is None else kv_caches[i])
        x = self.norm(x)

        if targets is None:
            # inference: only the last position is needed to pick the next token
            return self.lm_head(x if all_logits else x[:, [-1], :]), None

        logits = self.lm_head(x)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)).float(),
            targets.reshape(-1),
            ignore_index=-100,          # used by SFT to skip prompt / padding tokens
        )
        return logits, loss

    def configure_optimizer(self, lr, weight_decay, betas=(0.9, 0.95)):
        # weight decay on matrices only, not on norms' gains or biases
        decay = [p for p in self.parameters() if p.requires_grad and p.dim() >= 2]
        no_decay = [p for p in self.parameters() if p.requires_grad and p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        fused = next(self.parameters()).is_cuda
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=fused)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None,
                 stop_ids=None, use_cache=True):
        """idx: (1, T) prompt ids. Returns prompt + generated ids."""
        self.eval()
        max_len = self.cfg.context_len

        caches = [KVCache() for _ in self.blocks] if use_cache else None
        logits, _ = self(idx[:, -max_len:], kv_caches=caches)          # prefill the prompt

        for _ in range(max_new_tokens):
            next_id = sample_next(logits[:, -1, :], temperature, top_k, top_p)
            idx = torch.cat([idx, next_id], dim=1)
            if stop_ids is not None and next_id.item() in stop_ids:
                break

            if not use_cache:
                logits, _ = self(idx[:, -max_len:])                     # recompute everything
            elif caches[0].length >= max_len:
                # context window full: slide it by re-prefilling the last max_len tokens
                caches = [KVCache() for _ in self.blocks]
                logits, _ = self(idx[:, -max_len:], kv_caches=caches)
            else:
                logits, _ = self(next_id, kv_caches=caches)             # O(1) new token
        return idx
