"""Supervised fine-tuning loop (resumable), with forgetting check and comparison to an instruct model.

python -m tdllm.train.sft --config configs/run/sft_smoltalk.yaml
"""
import contextlib
import gc
import json
import os
import random

import torch

from .. import env as envlib
from ..use.chat import reply
from ..use.generate import load
from ..config import RunConfig, parse_args, save_config
from ..data.corpus import data_dir, load_split
from ..data import conversations
from ..data.conversations import collate, length_grouped_batches
from ..eval.hellaswag import hellaswag_acc, load_hellaswag
from ..eval.lm import LMEvaluator, default_eval_tokens
from .monitor import Logger
from . import checkpoint, distill
from .loop import get_lr, make_scaler, set_lr, train_step
from .pretrain import seed_everything


def load_base(base, device, context_len=2048):
    """Scratch checkpoint (.pt) or HF Llama repo -> (model, tokenizer)."""
    return load(base, device, context_len)


@torch.no_grad()
def sft_val_loss(model, examples, pad_id, batch_size=8, autocast=None, device="cpu"):
    """Loss on held-out conversations, weighted by the number of trained tokens."""
    was_training = model.training
    model.eval()
    total, n_tokens = 0.0, 0
    for b in length_grouped_batches(examples, batch_size, shuffle=False):
        x, y = collate([examples[i] for i in b], pad_id, device)
        with autocast or contextlib.nullcontext():
            _, loss = model(x, y)
        k = (y != -100).sum().item()
        total += loss.item() * k
        n_tokens += k
    model.train(was_training)
    return total / max(1, n_tokens)


def answer_questions(model, tok, questions, max_new_tokens=80, seed=0):
    """{question: reply}, each question always drawn with its own fixed seed so that two evaluations can be compared."""
    out = {}
    for i, question in enumerate(questions):
        with checkpoint.fixed_seed(seed + i):
            out[question] = reply(model, tok, [{"role": "user", "content": question}],
                                  min(max_new_tokens, model.cfg.context_len // 2), stream=False)
    return out


def pretrain_evaluator(cfg, tok, device):
    """Evaluator on the pre-training val tokens, if they exist for this tokenizer (forgetting check)."""
    local = data_dir(cfg.data)
    meta_path = os.path.join(local, "meta.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path) as f:
        if json.load(f).get("tokenizer") != tok.name:
            return None
    return LMEvaluator(tok, load_split(local, "val"), n_tokens=default_eval_tokens(device))


def sft(cfg: RunConfig, env=None, quiet=False, stop_after_step=None):
    """Fine-tunes cfg.sft.base on smol-smoltalk. Returns (history, summary)."""
    env = env or envlib.setup()
    sc = cfg.sft
    seed_everything(sc.seed)

    model, tok = load_base(sc.base, env.device, context_len=max(2048, sc.max_len))
    max_len = min(sc.max_len, model.cfg.context_len)

    # ---------------- data ----------------
    train, test = conversations.load_smoltalk(tok, max_len, sc.n_examples, sc.n_test, sc.seed)
    lengths = [len(x) for x, _ in train]
    n_trained = sum(sum(l != -100 for l in y) for _, y in train)
    print(f"{len(train):,} train / {len(test)} test conversations | {sum(lengths) / 1e6:.2f}M tokens "
          f"| median length {sorted(lengths)[len(lengths) // 2]} | trained-on share {n_trained / sum(lengths):.0%}")

    # ---------------- optimizer, schedule, checkpoint ----------------
    optimizer = model.configure_optimizer(sc.max_lr, weight_decay=0.0)
    scaler = make_scaler(env.dtype)
    dc = cfg.distill
    teacher = None
    if dc.teacher:
        teacher, t_tok = distill.load_teacher(dc, env, max_len)
        distill.check_compatible(t_tok, tok, teacher.cfg, model.cfg, max_len)
    n_batches = len(length_grouped_batches(train, sc.batch_size, shuffle=False))
    steps_per_epoch = n_batches // sc.grad_accum
    total_steps = steps_per_epoch * sc.epochs
    assert total_steps > 0, "not enough examples for one optimizer step"

    ckpt_dir = sc.ckpt_dir or envlib.default_ckpt_dir(sc.run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    latest, best = os.path.join(ckpt_dir, "latest.pt"), os.path.join(ckpt_dir, "best.pt")
    save_config(cfg, os.path.join(ckpt_dir, "config.yaml"))
    if os.path.exists(latest):
        saved_base = checkpoint.load(latest)["config"]["sft"]["base"]
        if saved_base != sc.base:
            raise ValueError(f"{latest} fine-tunes {saved_base!r}, not {sc.base!r}: "
                             "use another sft.run_name / sft.ckpt_dir, or delete that checkpoint")
    ck = checkpoint.resume(latest, model, optimizer, scaler)
    if ck:
        distill.check_resume(ck, dc)
    step0 = ck["step"] if ck else 0
    best_val = ck["extra"].get("best_val", float("inf")) if ck else float("inf")
    logger = Logger(sc.run_name, history=ck["history"] if ck else None, samples=ck["extra"].get("samples") if ck else None)
    summary = dict(ck["extra"].get("summary", {})) if ck else {}

    pre_eval = pretrain_evaluator(cfg, tok, env.device)
    hellaswag = load_hellaswag(sc.hellaswag_n) if sc.hellaswag_n else None
    if not ck:   # "before" metrics, measured once
        v = sft_val_loss(model, test, tok.EOS, autocast=env.autocast, device=env.device)
        logger.log({"sft/val_loss": v}, 0)
        print(f"step 0/{total_steps} | val {v:.3f}")
        logger.sample(answer_questions(model, tok, sc.sample_questions), 0, quiet)
        if pre_eval:
            summary["pretrain_val_before"] = pre_eval.loss(model, autocast=env.autocast, device=env.device, batch_size=2)
        if hellaswag:
            summary["hellaswag_before"] = hellaswag_acc(model, tok, hellaswag, env.autocast, env.device)
        if teacher is not None:
            summary["teacher_sft_val_loss"] = sft_val_loss(teacher, test, tok.EOS, autocast=env.autocast, device=env.device)
            print(f"teacher {dc.teacher}: SFT val loss {summary['teacher_sft_val_loss']:.3f} "
                  f"| distilling with alpha {dc.alpha}, tau {dc.tau}")

    # ---------------- loop ----------------
    budget = checkpoint.TimeBudget(sc.max_hours)
    batches, batches_epoch = None, None
    model.train()
    for step in range(step0, total_steps):
        epoch, i = divmod(step, steps_per_epoch)
        if batches_epoch != epoch:   # same order after a resume: the shuffle is seeded by the epoch
            batches = length_grouped_batches(train, sc.batch_size, rng=random.Random(sc.seed + epoch))
            batches_epoch = epoch
        lr = get_lr(step, total_steps, sc.max_lr, 0.1, sc.warmup_steps)
        set_lr(optimizer, lr)
        micro = (collate([train[j] for j in b], tok.EOS, env.device)
                 for b in batches[i * sc.grad_accum : (i + 1) * sc.grad_accum])
        out = train_step(model, model, optimizer, scaler, micro, env.autocast, sc.grad_clip, teacher, dc.tau, dc.alpha)
        loss = out["ce"]      # CE on the assistant tokens, comparable with runs without a teacher
        done = step + 1

        if done % sc.log_interval == 0:
            m = {"sft/train_loss": loss, "sft/grad_norm": out["grad_norm"], "lr": lr}
            if out["kl"] is not None:
                m.update({"sft/kl": out["kl"], "sft/distill_loss": out["loss"]})
            logger.log(m, done)
        if done % sc.eval_every == 0 or done == total_steps:
            v = sft_val_loss(model, test, tok.EOS, autocast=env.autocast, device=env.device)
            logger.log({"sft/val_loss": v}, done)
            if not quiet:
                print(f"step {done}/{total_steps} | epoch {epoch} | train {loss:.3f} | val {v:.3f} | lr {lr:.1e}")
            logger.sample(answer_questions(model, tok, sc.sample_questions), done, quiet)
            model.train()
            extra = {"best_val": min(best_val, v), "epoch": epoch, "summary": summary, "samples": logger.samples}
            checkpoint.save(latest, model, optimizer, scaler, done, logger.history, cfg, extra, tok)
            if v < best_val:
                best_val = v
                checkpoint.save(best, model, optimizer, scaler, done, logger.history, cfg, extra, tok)
            if done < total_steps and (budget.exceeded() or done == stop_after_step):
                print(f"time budget reached at step {done}: re-run to resume")
                logger.close()
                return logger.history, summary

    # ---------------- after SFT: forgetting check + comparison ----------------
    # training is over: give back the memory of the gradients, the optimizer and the teacher first. With them, these
    # measures (2048-token windows × 49k logits) ran out of memory on a T4
    model.zero_grad(set_to_none=True)
    del optimizer, scaler, teacher
    gc.collect()
    if env.is_cuda:
        torch.cuda.empty_cache()
    summary["sft_val_loss"] = sft_val_loss(model, test, tok.EOS, autocast=env.autocast, device=env.device)
    if pre_eval:
        summary["pretrain_val_after"] = pre_eval.loss(model, autocast=env.autocast, device=env.device, batch_size=2)
    if hellaswag:
        summary["hellaswag_after"] = hellaswag_acc(model, tok, hellaswag, env.autocast, env.device)
    if sc.compare_repo:
        official, _ = load_base(sc.compare_repo, env.device, context_len=max(2048, sc.max_len))
        summary["compare_val_loss"] = sft_val_loss(official, test, tok.EOS, autocast=env.autocast, device=env.device)
        del official
    for path in (latest, best):      # the checkpoints above were saved before these scores existed
        if os.path.exists(path):
            checkpoint.update_summary(path, summary)
    for k, v in summary.items():
        print(f"{k:22s} {v:.4f}" if isinstance(v, float) else f"{k:22s} {v}")
    if "pretrain_val_before" in summary and "pretrain_val_after" in summary:
        print(f"forgetting: pre-training val loss {summary['pretrain_val_after'] - summary['pretrain_val_before']:+.3f}")
    logger.close()
    return logger.history, summary


def main(argv=None):
    cfg, _ = parse_args(__doc__, argv)
    sft(cfg)


if __name__ == "__main__":
    from tdllm.env import run_and_exit
    run_and_exit(main)
