"""Evaluate checkpoints and/or HF repos on the same yardstick: val loss, bits/byte, HellaSwag.

python -m tdllm.eval.evaluate --ckpt checkpoints/fineweb_t4/best.pt --hf-repo HuggingFaceTB/SmolLM2-135M
"""
import argparse
from dataclasses import replace

from .. import env as envlib
from ..config import DataConfig, add_config_args, config_from_args
from ..data.corpus import load_split, prepare_from_config
from .hellaswag import GPT2_SMALL_ACC, RANDOM_ACC, hellaswag_acc, load_hellaswag
from .lm import LMEvaluator, default_eval_tokens
from ..train import checkpoint
from ..train.sft import load_base


def evaluate(models, data_cfg, env, hellaswag_n=1000, eval_tokens=0):
    """models: [(name, model, tok)] -> rows [(name, params, val loss, bpb, hellaswag)].

    Val loss / bpb are only reported for models using the data's tokenizer (same tokens for all)."""
    # existing token files of any size are reused; otherwise only the val split is tokenized
    data_tok, _, local = prepare_from_config(replace(data_cfg, train_tokens=1))
    evaluator = LMEvaluator(data_tok, load_split(local, "val"), n_tokens=eval_tokens or default_eval_tokens(env.device))
    hellaswag = load_hellaswag(hellaswag_n) if hellaswag_n else None
    rows = []
    for name, model, tok in models:
        vl = bpb = hs = None
        if tok.name == data_tok.name:
            vl = evaluator.loss(model, autocast=env.autocast, device=env.device)
            bpb = evaluator.bpb(vl)
        if hellaswag:
            hs = hellaswag_acc(model, tok, hellaswag, env.autocast, env.device)
        rows.append((name, model.num_params(), vl, bpb, hs))
    return rows


def format_table(rows):
    fmt = lambda v, f: format(v, f) if v is not None else "n/a"
    lines = [f"{'model':40s} {'params':>8s} {'val loss':>9s} {'bits/byte':>10s} {'HellaSwag':>10s}"]
    for name, n_p, vl, bpb, hs in rows:
        lines.append(f"{name:40s} {n_p / 1e6:7.1f}M {fmt(vl, '9.3f'):>9s} {fmt(bpb, '10.3f'):>10s} {fmt(hs, '10.1%'):>10s}")
    lines.append(f"HellaSwag references: random {RANDOM_ACC:.0%}, GPT-2 small ≈ {GPT2_SMALL_ACC:.1%}")
    return "\n".join(lines)


def main(argv=None):
    p = add_config_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--ckpt", action="append", default=[], help="checkpoint .pt (repeatable)")
    p.add_argument("--hf-repo", action="append", default=[], help="HF Llama repo (repeatable)")
    p.add_argument("--hellaswag-n", type=int, default=1000)
    p.add_argument("--eval-tokens", type=int, default=0)
    p.add_argument("--context-len", type=int, default=1024, help="context for HF models")
    args = p.parse_args(argv)
    assert args.ckpt or args.hf_repo, "give at least one --ckpt or --hf-repo"

    env = envlib.setup()
    models = []
    data_cfg = config_from_args(args).data if args.config or args.overrides else None
    for path in args.ckpt:
        model, tok, ck = checkpoint.load_model(path, env.device)
        if data_cfg is None and ck.get("config"):
            data_cfg = DataConfig(**ck["config"]["data"])
        models.append((path, model, tok))
    for repo in args.hf_repo:
        model, tok = load_base(repo, env.device, context_len=args.context_len)
        models.append((repo, model, tok))
    data_cfg = data_cfg or DataConfig(name="fineweb-edu", tokenizer="hf", val_tokens=2_000_000)
    print(format_table(evaluate(models, data_cfg, env, args.hellaswag_n, args.eval_tokens)))


if __name__ == "__main__":
    from tdllm.env import run_and_exit
    run_and_exit(main)
