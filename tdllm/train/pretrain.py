"""Pre-training loop with monitoring, checkpoint / resume and a time budget.

python -m tdllm.train.pretrain --config configs/run/fineweb_t4.yaml --set train.max_hours=6
Re-running the same command resumes from the latest checkpoint.
"""
import math
import os
import random
import time
from dataclasses import replace

import numpy as np
import torch

from .. import env as envlib
from ..config import RunConfig, parse_args, save_config
from ..data.corpus import get_batch, load_split, prepare_from_config
from ..eval.hellaswag import hellaswag_acc, load_hellaswag
from ..eval.lm import LMEvaluator, default_eval_tokens
from ..model import GPT
from .monitor import Logger
from ..use.generate import complete
from .sizing import flops_per_token, sizing_report
from . import checkpoint, distill
from .loop import get_lr, layer_groups, make_scaler, set_lr, snapshot, train_step, update_ratios


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(cfg, tok, device):
    mcfg = cfg.model if cfg.model.vocab_size else replace(cfg.model, vocab_size=tok.vocab_size)
    assert mcfg.vocab_size >= tok.vocab_size, "model vocab smaller than the tokenizer's"
    return GPT(mcfg).to(device)


def continue_prompts(model, tok, prompts, n_tokens=60, seed=0):
    """{prompt: continuation}, each prompt always drawn with its own fixed seed so that two evaluations can be compared."""
    out = {}
    for i, prompt in enumerate(prompts):
        with checkpoint.fixed_seed(seed + i):
            out[prompt] = complete(model, tok, prompt, n_tokens, temperature=0.8, top_k=50)
    return out


def pretrain(cfg: RunConfig, env=None, quiet=False, stop_after_step=None):
    """Trains (or resumes) cfg.train.run_name. Returns the metric history.

    stop_after_step: stop cleanly right after the eval + checkpoint at that step (for tests).
    """
    env = env or envlib.setup()
    tc = cfg.train
    seed_everything(tc.seed)

    # ---------------- data ----------------
    tok, meta, data_dir = prepare_from_config(cfg.data)
    train_data, val_data = load_split(data_dir, "train"), load_split(data_dir, "val")

    # ---------------- model, optimizer, schedule ----------------
    model = build_model(cfg, tok, env.device)
    cfg = replace(cfg, model=model.cfg)
    mcfg, T = model.cfg, model.cfg.context_len
    optimizer = model.configure_optimizer(tc.max_lr, tc.weight_decay)
    scaler = make_scaler(env.dtype)
    dc = cfg.distill
    teacher = None
    if dc.teacher:
        teacher, t_tok = distill.load_teacher(dc, env, T)
        distill.check_compatible(t_tok, tok, teacher.cfg, mcfg, T)
    tps = tc.batch_size * tc.grad_accum * T
    max_steps = tc.max_steps or (tc.train_tokens or meta["train_tokens"]) // tps
    assert max_steps > 0, "no training steps: check train.max_steps / train_tokens"

    ckpt_dir = tc.ckpt_dir or envlib.default_ckpt_dir(tc.run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    latest, best = os.path.join(ckpt_dir, "latest.pt"), os.path.join(ckpt_dir, "best.pt")
    save_config(cfg, os.path.join(ckpt_dir, "config.yaml"))

    ck = checkpoint.resume(latest, model, optimizer, scaler)
    if ck:
        distill.check_resume(ck, dc)
    step0 = ck["step"] if ck else 0
    best_val = ck["extra"].get("best_val", float("inf")) if ck else float("inf")
    if ck and step0 >= max_steps:
        print(f"run already finished at step {step0}: {latest}")
        return ck["history"]
    logger = Logger(tc.run_name, history=ck["history"] if ck else None, samples=ck["extra"].get("samples") if ck else None)

    if not quiet and not ck:
        print(sizing_report(mcfg, replace(tc, max_steps=max_steps), meta["train_tokens"],
                            env.peak_flops, env.gpu_name, teacher.cfg if teacher else None))

    # ---------------- evaluation setup ----------------
    evaluator = LMEvaluator(tok, val_data, train_data, tc.eval_tokens or default_eval_tokens(env.device))
    if not quiet:
        print(evaluator.describe())
    if teacher is not None and not ck:   # reference line for the student's val loss, measured once
        t_val = evaluator.loss(teacher, autocast=env.autocast, device=env.device)
        logger.log({"val/teacher_loss": t_val}, 0)
        print(f"teacher {dc.teacher}: val loss {t_val:.3f} | {evaluator.bpb(t_val):.3f} bits/byte "
              f"| distilling with alpha {dc.alpha}, tau {dc.tau}")
    hellaswag = load_hellaswag(tc.hellaswag_n) if tc.hellaswag_n else None

    run = torch.compile(model) if tc.compile else model     # evaluation uses the uncompiled module
    groups = layer_groups(model)
    fpt = flops_per_token(mcfg, teacher.cfg if teacher else None)   # MFU / ETA include the teacher's forward
    budget = checkpoint.TimeBudget(tc.max_hours)
    if env.is_cuda:
        torch.cuda.reset_peak_memory_stats()
    t_last, steps_since = time.time(), 0
    model.train()

    for step in range(step0, max_steps + 1):
        lr = get_lr(step, max_steps, tc.max_lr, tc.min_lr_ratio, tc.warmup_steps)
        set_lr(optimizer, lr)

        # ---------------- eval + checkpoint (not again at the step the run resumed from) ----------------
        if (step % tc.eval_interval == 0 and not (ck and step == step0)) or step == max_steps:
            vl = evaluator.loss(model, autocast=env.autocast, device=env.device)
            tl = evaluator.loss(model, train_data, autocast=env.autocast, device=env.device)
            hs = hellaswag_acc(model, tok, hellaswag, env.autocast, env.device) if hellaswag else None
            logger.log({"val/loss": vl, "train/eval_loss": tl, "val/perplexity": math.exp(min(vl, 50)),
                        "val/bits_per_byte": evaluator.bpb(vl), "val/generalization_gap": vl - tl,
                        "val/hellaswag": hs}, step)
            if not quiet:
                hs_str = f" | hellaswag {hs:.1%}" if hs is not None else ""
                print(f"step {step:6d}/{max_steps} | val {vl:.3f} | train {tl:.3f} | bpb {evaluator.bpb(vl):.3f} "
                      f"| gap {vl - tl:+.3f}{hs_str}")
            logger.sample(continue_prompts(model, tok, tc.sample_prompts), step, quiet)
            model.train()

            extra = {"best_val": min(best_val, vl), "max_steps": max_steps, "samples": logger.samples}
            checkpoint.save(latest, model, optimizer, scaler, step, logger.history, cfg, extra, tok)
            if vl < best_val:
                best_val = vl
                checkpoint.save(best, model, optimizer, scaler, step, logger.history, cfg, extra, tok)

            if step == max_steps:
                break
            if budget.exceeded() or step == stop_after_step:
                print(f"time budget reached at step {step}: re-run to resume")
                break
            t_last, steps_since = time.time(), 0       # don't count eval time in throughput

        # ---------------- train step ----------------
        log_now = step % tc.log_interval == 0
        if log_now:   # snapshot weights to measure the size of this update
            before = snapshot(groups)
        batches = (get_batch(train_data, tc.batch_size, T, env.device) for _ in range(tc.grad_accum))
        out = train_step(model, run, optimizer, scaler, batches, env.autocast, tc.grad_clip, teacher, dc.tau, dc.alpha)
        steps_since += 1

        # ---------------- logging ----------------
        if log_now:
            if env.is_cuda:
                torch.cuda.synchronize()
            tok_s = steps_since * tps / (time.time() - t_last)
            # train/loss stays the CE on the true token, comparable with runs without a teacher
            m = {"train/loss": out["ce"], "lr": lr, "grad_norm": out["grad_norm"], "perf/tokens_per_s": tok_s,
                 "perf/mfu": fpt * tok_s / env.peak_flops if env.peak_flops else None,
                 "perf/gpu_mem_GB": torch.cuda.max_memory_allocated() / 1e9 if env.is_cuda else None}
            if out["kl"] is not None:
                m.update({"train/kl": out["kl"], "train/distill_loss": out["loss"]})
            m.update(update_ratios(groups, before))
            logger.log(m, step)
            if not quiet:
                eta_h = (max_steps - step) * tps / tok_s / 3600
                mfu_str = f" | MFU {m['perf/mfu']:.1%}" if m["perf/mfu"] else ""
                kl_str = f" | kl {out['kl']:.3f}" if out["kl"] is not None else ""
                print(f"  step {step:6d} | loss {out['ce']:.3f}{kl_str} | lr {lr:.2e} | grad {out['grad_norm']:.2f} "
                      f"| upd {m['update_ratio/mean']:.1e} | {tok_s:,.0f} tok/s{mfu_str} | ETA {eta_h:.2f} h")
            t_last, steps_since = time.time(), 0

    logger.close()
    return logger.history


def main(argv=None):
    cfg, _ = parse_args(__doc__, argv)
    pretrain(cfg)


if __name__ == "__main__":
    from tdllm.env import run_and_exit
    run_and_exit(main)
