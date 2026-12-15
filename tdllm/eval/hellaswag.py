"""HellaSwag: pick the most plausible of 4 endings by mean log-probability per token.

References: random 25%, GPT-2 small (124M) ≈ 29-30%.
"""
import contextlib
import random

import torch
import torch.nn.functional as F

RANDOM_ACC = 0.25
GPT2_SMALL_ACC = 0.295


def load_hellaswag(n=None):
    """Validation set (10,042 questions) from the Hub, shuffled with seed 0."""
    from datasets import load_dataset
    data = [{"ctx": ex["ctx"], "endings": ex["endings"], "label": int(ex["label"])}
            for ex in load_dataset("Rowan/hellaswag", split="validation")]
    random.Random(0).shuffle(data)
    return data[:n] if n else data


@torch.no_grad()
def hellaswag_acc(model, tok, examples, autocast=None, device="cpu"):
    was_training = model.training
    model.eval()
    correct = 0
    for ex in examples:
        ctx = tok.encode(ex["ctx"])
        endings = [tok.encode(" " + e) for e in ex["endings"]]
        L = max(len(ctx) + len(e) for e in endings)
        x = torch.full((len(endings), L), tok.EOS, dtype=torch.long)
        mask = torch.zeros((len(endings), L))
        for i, e in enumerate(endings):
            x[i, : len(ctx) + len(e)] = torch.tensor(ctx + e)
            mask[i, len(ctx) : len(ctx) + len(e)] = 1
        x, mask = x[:, -model.cfg.context_len:].to(device), mask[:, -model.cfg.context_len:].to(device)
        with autocast or contextlib.nullcontext():
            logits, _ = model(x, all_logits=True)
        logp = F.log_softmax(logits[:, :-1].float(), dim=-1)
        token_logp = logp.gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1) * mask[:, 1:]
        score = token_logp.sum(1) / mask[:, 1:].sum(1).clamp(min=1)
        correct += int(score.argmax().item() == ex["label"])
    model.train(was_training)
    return correct / max(1, len(examples))
