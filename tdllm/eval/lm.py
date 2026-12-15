"""Language-model evaluation: fixed-window val loss, bits per byte, baselines."""
import contextlib
import math

import numpy as np
import torch


def default_eval_tokens(device):
    return 500_000 if device == "cuda" else 50_000


@torch.no_grad()
def val_loss(model, data, n_tokens, context_len=None, batch_size=8, autocast=None, device="cpu"):
    """Mean loss over the first `n_tokens` of `data`, in fixed consecutive windows,
    so every model is scored on exactly the same tokens."""
    was_training = model.training
    model.eval()
    n_tokens = min(n_tokens, len(data) - 1)
    T = min(context_len or model.cfg.context_len, model.cfg.context_len, n_tokens)
    n_windows = n_tokens // T
    total, count = 0.0, 0
    for start in range(0, n_windows, batch_size):
        rows = range(start, min(start + batch_size, n_windows))
        x = torch.from_numpy(np.stack([data[r * T : r * T + T] for r in rows]).astype(np.int64)).to(device)
        y = torch.from_numpy(np.stack([data[r * T + 1 : r * T + T + 1] for r in rows]).astype(np.int64)).to(device)
        with autocast or contextlib.nullcontext():
            _, loss = model(x, y)
        total += loss.item() * len(rows)
        count += len(rows)
    model.train(was_training)
    return total / count


def bytes_per_token(tok, tokens):
    """Measured on the same tokens used for val_loss."""
    tokens = [int(t) for t in tokens]
    return len(tok.decode(tokens).encode("utf-8")) / len(tokens)


def bits_per_byte(loss, bytes_per_tok):
    return loss / math.log(2) / bytes_per_tok


def uniform_baseline(vocab_size):
    return math.log(vocab_size)


def unigram_baseline(train, val, vocab_size, max_train_tokens=20_000_000):
    """Loss of a context-free model: add-one smoothed token frequencies from train, scored on val."""
    counts = np.bincount(np.asarray(train[:max_train_tokens]), minlength=vocab_size).astype(np.float64) + 1
    logp = np.log(counts / counts.sum())
    return float(-logp[np.asarray(val)].mean())


class LMEvaluator:
    """Bundles the eval tokens, bytes/token and baselines for one tokenized corpus."""

    def __init__(self, tok, val, train=None, n_tokens=50_000):
        self.val = val
        self.train = train
        self.n_tokens = min(n_tokens, len(val) - 1)
        self.bytes_per_token = bytes_per_token(tok, val[: self.n_tokens])
        self.uniform = uniform_baseline(tok.vocab_size)
        self.unigram = unigram_baseline(train, val[: self.n_tokens], tok.vocab_size) if train is not None else None

    def bpb(self, loss):
        return bits_per_byte(loss, self.bytes_per_token)

    def loss(self, model, data=None, autocast=None, device="cpu", context_len=None, batch_size=8):
        """batch_size only changes the memory needed, not the result."""
        data = self.val if data is None else data
        return val_loss(model, data, self.n_tokens, context_len, batch_size, autocast=autocast, device=device)

    def describe(self):
        lines = [f"bytes per token     : {self.bytes_per_token:.2f}",
                 f"uniform baseline    : loss {self.uniform:.3f} | {self.bpb(self.uniform):.2f} bits/byte"]
        if self.unigram is not None:
            lines.append(f"unigram baseline    : loss {self.unigram:.3f} | {self.bpb(self.unigram):.2f} bits/byte")
        return "\n".join(lines)
