"""Logit distillation: a frozen teacher's next-token distributions as extra training targets.

loss = α · τ² · KL( softmax(teacher / τ) ‖ softmax(student / τ) )  +  (1 − α) · CE(student, true token)

Teacher and student must share the tokenizer, so both distributions are over the same vocabulary.
"""
import json
import os

import torch
import torch.nn.functional as F

from ..config import ModelConfig


def distill_loss(s_logits, t_logits, y, tau=1.0, alpha=0.5, ce=None):
    """Over positions with y != -100 (in SFT: the assistant tokens). Returns (loss, kl, ce); kl and ce detached.

    `ce` can be passed in when the student's forward already computed it (same mask, same mean)."""
    mask = y != -100
    s = s_logits[mask].float()                     # (n_tokens, vocab)
    t = t_logits[mask].float()
    # KL(teacher ‖ student) per token; tau² keeps its gradient scale independent of tau
    kl = F.kl_div(F.log_softmax(s / tau, -1), F.log_softmax(t / tau, -1),
                  log_target=True, reduction="batchmean") * tau**2
    if ce is None:
        ce = F.cross_entropy(s, y[mask])
    return alpha * kl + (1 - alpha) * ce, kl.detach(), ce.detach()


def freeze(model, dtype=None):
    """Eval mode, no gradients; optionally half precision (forward only), keeping the RoPE tables in fp32."""
    model.eval().requires_grad_(False)
    if dtype is not None and dtype != torch.float32:
        model.to(dtype)
        if hasattr(model, "rope_cos"):
            model.rope_cos, model.rope_sin = model.rope_cos.float(), model.rope_sin.float()
    return model


def teacher_dtype(dcfg, env):
    """auto: the run's autocast dtype on CUDA (bf16 / fp16), fp32 elsewhere."""
    if dcfg.teacher_dtype == "fp32" or not env.is_cuda:
        return torch.float32
    return env.dtype


def load_teacher(dcfg, env, context_len):
    """Checkpoint (.pt) or HF Llama repo -> (frozen teacher, its tokenizer).

    Loading draws no random numbers, so a run with a teacher sees the same batches as one without."""
    from .sft import load_base
    with torch.random.fork_rng(devices=[]):
        model, tok = load_base(dcfg.teacher, env.device, context_len=max(2048, context_len))
    return freeze(model, teacher_dtype(dcfg, env)), tok


def teacher_model_config(dcfg, context_len=2048):
    """The teacher's ModelConfig without loading its weights (for the sizing report)."""
    if dcfg.teacher.endswith(".pt") or os.path.exists(dcfg.teacher):
        from .checkpoint import load
        return ModelConfig(**load(dcfg.teacher)["model_config"])
    from huggingface_hub import hf_hub_download
    from ..hf_import import hf_config_to_model_config
    with open(hf_hub_download(dcfg.teacher, "config.json")) as f:
        return hf_config_to_model_config(json.load(f), context_len)


def _vocabulary(tok):
    if hasattr(tok, "merges"):                                   # from-scratch BPE
        return ("bpe", sorted(tok.to_dict()["merges"]), sorted(tok.special.items()))
    return ("hf", tok.t.get_vocab(with_added_tokens=True))


def check_compatible(teacher_tok, student_tok, teacher_cfg, student_cfg, context_len):
    """Raises ValueError unless the teacher can supply targets for this student."""
    if _vocabulary(teacher_tok) != _vocabulary(student_tok):
        raise ValueError(f"teacher tokenizer ({teacher_tok.name}) differs from the student's ({student_tok.name}): "
                         "logit distillation needs the same vocabulary")
    if teacher_cfg.vocab_size != student_cfg.vocab_size:
        raise ValueError(f"teacher logits have {teacher_cfg.vocab_size} entries, the student's {student_cfg.vocab_size}")
    if teacher_cfg.context_len < context_len:
        raise ValueError(f"teacher context {teacher_cfg.context_len} < student sequences of {context_len} tokens")


def check_resume(ck, dcfg):
    """Refuse to continue a checkpoint trained with other distillation settings."""
    from dataclasses import asdict
    saved = (ck.get("config") or {}).get("distill") or {"teacher": ""}
    current = asdict(dcfg)
    if not saved.get("teacher") and not current["teacher"]:
        return
    if saved != current:
        raise ValueError(f"checkpoint was trained with distill={saved}, the config says {current}: "
                         "use another run_name / ckpt_dir, or delete that checkpoint")
