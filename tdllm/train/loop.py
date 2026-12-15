"""Shared training-step logic: AMP, gradient accumulation, clipping, LR schedule, update ratios."""
import math
from collections import defaultdict

import torch

from .distill import distill_loss


def get_lr(step, max_steps, max_lr, min_lr_ratio=0.1, warmup_steps=0):
    """Linear warmup, then cosine down to min_lr_ratio x max_lr."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    min_lr = max_lr * min_lr_ratio
    return min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (max_lr - min_lr)


def set_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr


def make_scaler(dtype):
    # loss scaling is only needed for fp16; disabled scalers are pass-throughs
    return torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))


def train_step(model, run, optimizer, scaler, batches, autocast, grad_clip, teacher=None, tau=1.0, alpha=0.5):
    """One optimizer step over `batches` (an iterable of (x, y), one per accumulation micro-step).

    `run` is the (optionally torch.compile'd) callable used for the forward pass; `model` owns the
    parameters. With a frozen `teacher` (and alpha > 0) the loss is the distillation loss.
    Returns floats for the last micro-batch, un-accumulated: {"loss", "ce", "kl" (None without a
    teacher), "grad_norm" (before clipping)}.
    """
    batches = list(batches)
    n = len(batches)
    distill = teacher is not None and alpha > 0
    kl = None
    for x, y in batches:
        with autocast:
            logits, loss = run(x, y)
            ce = loss
            if distill:
                with torch.no_grad():
                    t_logits, _ = teacher(x, all_logits=True)
                loss, kl, ce = distill_loss(logits, t_logits, y, tau, alpha, ce=ce)
            loss = loss / n
        scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return {"loss": loss.item() * n, "ce": ce.item(), "kl": kl.item() if kl is not None else None,
            "grad_norm": grad_norm.item()}


# ---------------------------------------------------------
# Update / weight ratio ‖Δw‖/‖w‖ per layer
# ---------------------------------------------------------
def layer_groups(model):
    """Matrices grouped by layer, to see which layers are learning."""
    groups = defaultdict(list)
    for name, p in model.named_parameters():
        if p.dim() < 2:
            continue
        key = f"layer{name.split('.')[1]}" if name.startswith("blocks.") else "embedding"
        groups[key].append(p)
    return groups


def snapshot(groups):
    return {k: [p.detach().clone() for p in ps] for k, ps in groups.items()}


def update_ratios(groups, before):
    metrics = {}
    for k, ps in groups.items():
        upd = sum((p.detach() - b).float().norm() ** 2 for p, b in zip(ps, before[k])).sqrt()
        w = sum(b.float().norm() ** 2 for b in before[k]).sqrt()
        metrics[f"update_ratio/{k}"] = (upd / (w + 1e-12)).item()
    metrics["update_ratio/mean"] = sum(metrics.values()) / len(metrics)
    return metrics
