"""Sizing a model *before* training: parameters, FLOPs, data budget, memory, MFU, batch finder, benchmark, profiler.

| Question                   | Formula / tool                                      |
|----------------------------|-----------------------------------------------------|
| How many parameters?       | ≈ 12 · n_layers · d_model² + vocab · d_model        |
| Compute per token?         | ≈ 6 · N FLOPs (+ attention 12 · L · d · T)          |
| How much data?             | Chinchilla: ≈ 20 · N tokens                         |
| Fits in GPU memory?        | ≈ 16 bytes · N (weights + grads + 2 Adam states)    |
| How efficient?             | MFU = FLOPs/token · tokens/s ÷ peak FLOPs           |

python -m tdllm.train.sizing --config configs/run/fineweb_t4.yaml [--measure]
"""
import contextlib
import time
from dataclasses import replace

import torch

from ..config import parse_args
from ..env import PEAK_FLOPS, setup
from ..model import GPT

SMOLLM2_VOCAB = 49152


def param_breakdown(cfg):
    """Parameter count per component. Its sum equals GPT(cfg).num_params()."""
    d, L, V = cfg.d_model, cfg.n_layers, cfg.vocab_size
    hd, H, KV = cfg.head_dim, cfg.n_heads, cfg.n_kv_heads
    hidden = cfg.hidden_dim
    parts = {
        "embedding" + (" (tied with lm_head)" if cfg.tie_embeddings else ""): V * d,
        "attention (q,k,v,o) x layers": L * (d * H * hd + 2 * d * KV * hd + H * hd * d),
        "FFN (SwiGLU, 3 matrices) x layers": L * 3 * d * hidden,
        "norm gains": (2 * L + 1) * d,
    }
    if not cfg.tie_embeddings:
        parts["lm_head"] = V * d
    return parts


def n_matmul_params(cfg):
    """Parameters used in matmuls: every 2-D weight except the embedding lookups, plus the LM head."""
    parts = param_breakdown(cfg)
    n = sum(v for k, v in parts.items() if k.startswith(("attention", "FFN")))
    return n + cfg.vocab_size * cfg.d_model


def flops_per_token(cfg, teacher_cfg=None):
    """6N for the matmuls (2 forward + 4 backward) + attention scores (PaLM appendix B),
    plus the frozen teacher's forward pass when distilling."""
    flops = 6 * n_matmul_params(cfg) + 12 * cfg.n_layers * cfg.d_model * cfg.context_len
    if teacher_cfg is not None:
        flops += teacher_forward_flops(teacher_cfg, cfg.context_len)
    return flops


def teacher_forward_flops(teacher_cfg, context_len):
    """Forward only: 2N + 4·L·d·T, a third of a training step's FLOPs."""
    return flops_per_token(replace(teacher_cfg, context_len=context_len)) / 3


def chinchilla_tokens(n_params):
    return 20 * n_params


def static_memory_bytes(n_params):
    """fp32 weights (4) + grads (4) + Adam m and v (8) = 16 bytes / param, before activations."""
    return 16 * n_params


def mfu(cfg, tokens_per_s, peak):
    return flops_per_token(cfg) * tokens_per_s / peak if peak else None


def tokens_per_step(cfg, tc):
    return tc.batch_size * tc.grad_accum * cfg.context_len


def sizing_report(cfg, tc, train_tokens_available=None, peak=None, gpu_name=None, teacher_cfg=None):
    """The full on-paper report for a model + run config, as a string."""
    parts = param_breakdown(cfg)
    N = sum(parts.values())
    lines = []
    for name, n_p in parts.items():
        lines.append(f"{name:38s} {n_p:>14,}  ({n_p / N:5.1%})")
    lines.append(f"{'total':38s} {N:>14,}")
    lines.append(f"rule of thumb 12·L·d² + V·d = {12 * cfg.n_layers * cfg.d_model**2 + cfg.vocab_size * cfg.d_model:,}")

    fpt = flops_per_token(cfg, teacher_cfg)
    tps = tokens_per_step(cfg, tc)
    if tc.max_steps:
        steps = tc.max_steps
    else:
        budget = tc.train_tokens or train_tokens_available or 0
        steps = budget // tps
    total_tokens = steps * tps
    lines += ["",
              f"FLOPs per token (train)   : {fpt / 1e6:.1f} MFLOPs",
              f"tokens per step           : {tps:,}",
              f"steps                     : {steps:,}",
              f"tokens over the whole run : {total_tokens / 1e6:.1f}M",
              f"total training compute    : {fpt * total_tokens:.2e} FLOPs"]
    if teacher_cfg is not None:
        ratio = fpt / flops_per_token(cfg)
        lines += [f"teacher forward FLOPs/tok : {teacher_forward_flops(teacher_cfg, cfg.context_len) / 1e6:.1f} MFLOPs "
                  f"({sum(param_breakdown(teacher_cfg).values()) / 1e6:.1f}M-param teacher)",
                  f"distillation overhead     : one step ≈ {ratio:.2f}× a plain step",
                  f"equal-compute baseline    : {round(steps * ratio):,} steps without the teacher "
                  f"(--set train.max_steps={round(steps * ratio)})"]
    if peak:
        lines.append(f"time at 30% MFU           : {fpt * total_tokens / (0.3 * peak) / 3600:.2f} h on {gpu_name}")
    else:
        lines.append(f"time at 30% MFU on T4      : {fpt * total_tokens / (0.3 * PEAK_FLOPS['T4']) / 3600:.2f} h")

    lines.append("")
    if train_tokens_available:
        epochs = total_tokens / train_tokens_available
        lines += [f"training set              : {train_tokens_available / 1e6:.2f}M tokens",
                  f"epochs over the data      : {epochs:.1f}",
                  f"Chinchilla-optimal params for this data: {train_tokens_available / 20 / 1e6:.3f}M"]
        if epochs > 4:
            lines.append("WARNING: > 4 epochs on this data: expect val loss to plateau / rise (overfitting).")
    lines += [f"Chinchilla-optimal tokens : {chinchilla_tokens(N) / 1e6:.1f}M  (20 x params)",
              f"tokens per parameter      : {total_tokens / N:.1f}",
              "",
              f"static training memory    : {static_memory_bytes(N) / 1e9:.3f} GB "
              "(+ activations, which scale with batch x context x layers)"]
    return "\n".join(lines)


# ---------------------------------------------------------
# Measurements (need a model / data / GPU)
# ---------------------------------------------------------
def measure_flops(model, x, y, autocast=None):
    """FLOPs/token of one forward + backward with FlopCounterMode, to check the formula."""
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as counter:
        with autocast or contextlib.nullcontext():
            _, loss = model(x, y)
        loss.backward()
    model.zero_grad(set_to_none=True)
    return counter.get_total_flops() / x.numel()


def find_max_batch(cfg, get_batch, device, autocast=None, start=8, limit=512):
    """Largest batch that fits (GPU only): doubles until OOM. get_batch(bs) -> (x, y)."""
    if device != "cuda":
        print("batch finder skipped (no GPU)")
        return None
    bs, best = start, None
    while bs <= limit:
        m = opt = x = y = loss = None
        try:
            torch.cuda.reset_peak_memory_stats()
            m = GPT(cfg).to(device)
            opt = m.configure_optimizer(1e-4, 0.0)
            x, y = get_batch(bs)
            with autocast or contextlib.nullcontext():
                _, loss = m(x, y)
            loss.backward()
            opt.step()
            mem = torch.cuda.max_memory_allocated() / 1e9
            print(f"batch {bs:4d}: peak memory {mem:.2f} GB / {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            best, bs = bs, bs * 2
        except torch.cuda.OutOfMemoryError:
            print(f"batch {bs:4d}: out of memory")
            break
        finally:
            del m, opt, x, y, loss
            torch.cuda.empty_cache()
    return best


def benchmark(cfg, get_batch, env, variants, steps=20, warmup=5):
    """variants: [(name, use_amp, use_compile, batch_size)] -> {name: (tokens/s, MFU or None)}.

    Typical: fp32 vs AMP vs AMP + compile vs a bigger batch."""
    results = {}
    for name, use_amp, use_compile, batch_size in variants:
        m = GPT(cfg).to(env.device)
        opt = m.configure_optimizer(1e-4, 0.1)
        run = torch.compile(m) if use_compile else m
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and env.dtype == torch.float16))
        for i in range(warmup + steps):
            if i == warmup:
                if env.is_cuda:
                    torch.cuda.synchronize()
                t0 = time.time()
            x, y = get_batch(batch_size)
            with env.autocast if use_amp else contextlib.nullcontext():
                _, loss = run(x, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        if env.is_cuda:
            torch.cuda.synchronize()
        tok_s = steps * batch_size * cfg.context_len / (time.time() - t0)
        results[name] = (tok_s, mfu(cfg, tok_s, env.peak_flops))
        mfu_str = f"{results[name][1]:6.1%}" if results[name][1] else "   n/a"
        print(f"{name:32s} {tok_s:>10,.0f} tok/s   MFU {mfu_str}")
        del m, opt, run
    return results


def default_variants(env, batch_size, max_batch=None):
    variants = [("fp32", False, False, batch_size)]
    if env.is_cuda:
        variants += [("mixed precision", True, False, batch_size),
                     ("mixed precision + compile", True, True, batch_size)]
        if max_batch and max_batch > batch_size:
            variants.append((f"mixed precision, batch {max_batch // 2}", True, False, max_batch // 2))
    return variants


def profile_table(model, get_batch, env, batch_size, steps=3, row_limit=12):
    """torch.profiler table: expect matmuls and attention at the top."""
    from torch.profiler import ProfilerActivity, profile
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if env.is_cuda else [])
    with profile(activities=activities) as prof:
        for _ in range(steps):
            x, y = get_batch(batch_size)
            with env.autocast:
                _, loss = model(x, y)
            loss.backward()
    model.zero_grad(set_to_none=True)
    averages = prof.key_averages()
    if env.is_cuda:
        sort_key = "device_time_total" if hasattr(averages[0], "device_time_total") else "cuda_time_total"
    else:
        sort_key = "cpu_time_total"
    return averages.table(sort_by=sort_key, row_limit=row_limit)


# ---------------------------------------------------------
# Command line
# ---------------------------------------------------------
def main(argv=None):
    def extra(p):
        p.add_argument("--measure", action="store_true",
                       help="also measure FLOPs, max batch, throughput and a profile (random tokens)")
    cfg, args = parse_args(__doc__, argv, extra)
    mcfg = cfg.model
    if not mcfg.vocab_size:
        mcfg = replace(mcfg, vocab_size=cfg.data.bpe_vocab_size if cfg.data.tokenizer == "bpe" else SMOLLM2_VOCAB)
    env = setup()
    train_tokens = cfg.data.train_tokens or None
    teacher_cfg = None
    if cfg.distill.teacher:
        from .distill import teacher_model_config
        teacher_cfg = teacher_model_config(cfg.distill)
    print(sizing_report(mcfg, cfg.train, train_tokens, env.peak_flops, env.gpu_name, teacher_cfg))
    if not args.measure:
        return

    def get_batch(bs):
        x = torch.randint(0, mcfg.vocab_size, (bs, mcfg.context_len + 1), device=env.device)
        return x[:, :-1], x[:, 1:]

    model = GPT(mcfg).to(env.device)
    x, y = get_batch(2)
    measured = measure_flops(model, x, y, env.autocast)
    print(f"\nFLOPs/token measured {measured / 1e6:.1f}M vs formula {flops_per_token(mcfg) / 1e6:.1f}M "
          f"(ratio {measured / flops_per_token(mcfg):.2f})")
    max_batch = find_max_batch(mcfg, get_batch, env.device, env.autocast)
    benchmark(mcfg, get_batch, env, default_variants(env, cfg.train.batch_size, max_batch))
    print(profile_table(model, get_batch, env, min(cfg.train.batch_size, 8)))


if __name__ == "__main__":
    main()
