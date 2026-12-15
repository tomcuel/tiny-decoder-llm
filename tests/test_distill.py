import os

import pytest
import torch
import torch.nn.functional as F

from tdllm.config import DistillConfig, ModelConfig, load_config
from tdllm.train.sizing import flops_per_token, sizing_report, teacher_forward_flops
from tdllm.tokenizer import BPETokenizer
from tdllm.train import checkpoint
from tdllm.train.distill import check_compatible, check_resume, distill_loss, freeze
from tdllm.train.pretrain import pretrain
from tdllm.train.sft import sft

from conftest import fake_corpus, tiny_model, tiny_run_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------
# The loss
# ---------------------------------------------------------
def _logits(seed=0, V=50, N=64):
    torch.manual_seed(seed)
    s = torch.randn(1, N, V, requires_grad=True)
    t = torch.randn(1, N, V) * 2
    y = torch.randint(0, V, (1, N))
    y[0, :10] = -100
    return s, t, y


def test_distill_loss_limits():
    s, t, y = _logits()
    _, kl, _ = distill_loss(s, s.detach(), y)
    assert kl.abs() < 1e-6                                              # same distribution -> KL 0
    loss, _, ce = distill_loss(s, t, y, alpha=0.0)
    assert torch.allclose(loss, F.cross_entropy(s[0, 10:], y[0, 10:]))  # alpha 0 -> plain CE
    loss, kl, _ = distill_loss(s, t, y, alpha=1.0)
    assert torch.allclose(loss, kl) and kl > 0                          # alpha 1 -> pure KL
    loss2, _, _ = distill_loss(s, t, y, alpha=0.3, ce=ce)               # precomputed CE gives the same loss
    assert torch.allclose(loss2, distill_loss(s, t, y, alpha=0.3)[0])


def test_distill_loss_masks_positions():
    s, t, y = _logits()
    t2 = t.clone()
    t2[0, :10] = torch.randn(10, t.size(-1)) * 5     # changing masked positions changes nothing
    assert torch.allclose(distill_loss(s, t, y)[0], distill_loss(s, t2, y)[0])


def test_tau_squared_keeps_gradient_scale():
    s, t, y = _logits()
    norms = []
    for tau in [1, 2, 4, 8]:
        s.grad = None
        distill_loss(s, t, y, tau=tau, alpha=1.0)[0].backward()
        norms.append(s.grad.norm().item())
    assert max(norms) / min(norms) < 2       # without tau² the ratio would be ~ 64²


def test_freeze_half_keeps_rope_fp32():
    m = freeze(tiny_model(), torch.bfloat16)
    assert not any(p.requires_grad for p in m.parameters()) and not m.training
    assert m.tok_emb.weight.dtype == torch.bfloat16 and m.rope_cos.dtype == torch.float32
    x = torch.randint(0, m.cfg.vocab_size, (1, 8))
    assert torch.isfinite(m(x, all_logits=True)[0].float()).all()


# ---------------------------------------------------------
# Config, compatibility, sizing
# ---------------------------------------------------------
def test_distill_config():
    cfg = load_config(os.path.join(ROOT, "configs", "run", "fineweb_t4_distill.yaml"), ["distill.alpha=0.9"])
    assert cfg.distill.teacher == "HuggingFaceTB/SmolLM2-135M" and cfg.distill.alpha == 0.9
    assert load_config(None).distill.teacher == ""      # off by default
    assert load_config(os.path.join(ROOT, "configs", "run", "fineweb_t4_distill.yaml"),
                       ["distill.teacher="]).distill.teacher == ""     # an empty override turns it off
    with pytest.raises(KeyError):
        load_config(None, ["distill.nope=1"])


def test_check_compatible():
    tok = BPETokenizer().train(fake_corpus(200), 300, verbose=False)
    other = BPETokenizer().train(fake_corpus(200, seed=1) + " zzz qqq", 300, verbose=False)
    t_cfg = ModelConfig(vocab_size=300, context_len=64)
    s_cfg = ModelConfig(vocab_size=300, context_len=32)
    check_compatible(tok, BPETokenizer.from_dict(tok.to_dict()), t_cfg, s_cfg, 32)
    with pytest.raises(ValueError, match="tokenizer"):
        check_compatible(other, tok, t_cfg, s_cfg, 32)        # same size, different merges
    with pytest.raises(ValueError, match="context"):
        check_compatible(tok, tok, t_cfg, s_cfg, 128)
    with pytest.raises(ValueError, match="logits"):
        check_compatible(tok, tok, ModelConfig(vocab_size=320, context_len=64), s_cfg, 32)


def test_check_resume():
    on = DistillConfig(teacher="t.pt")
    check_resume({"config": {}}, DistillConfig())                     # old plain checkpoint, plain run
    check_resume({"config": {"distill": vars(on)}}, on)
    with pytest.raises(ValueError):
        check_resume({"config": {"distill": vars(DistillConfig())}}, on)
    with pytest.raises(ValueError):
        check_resume({"config": {"distill": vars(on)}}, DistillConfig(teacher="t.pt", alpha=0.9))


def test_sizing_with_teacher():
    s = ModelConfig(vocab_size=1000, context_len=128, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2)
    t = ModelConfig(vocab_size=1000, context_len=512, d_model=256, n_layers=6, n_heads=8, n_kv_heads=4)
    assert teacher_forward_flops(t, 128) == pytest.approx(flops_per_token(ModelConfig(**{**vars(t), "context_len": 128})) / 3)
    assert flops_per_token(s, t) == pytest.approx(flops_per_token(s) + teacher_forward_flops(t, 128))
    report = sizing_report(s, load_config(None, ["train.max_steps=100"]).train, teacher_cfg=t)
    ratio = flops_per_token(s, t) / flops_per_token(s)
    assert "distillation overhead" in report and f"--set train.max_steps={round(100 * ratio)}" in report


# ---------------------------------------------------------
# Training with a teacher
# ---------------------------------------------------------
@pytest.fixture
def teacher_ckpt(corpus_dir, tmp_path, monkeypatch):
    """A small pre-trained teacher sharing the runs' tokenizer (trained on the same fake corpus)."""
    monkeypatch.chdir(tmp_path)
    pretrain(tiny_run_config(corpus_dir, str(tmp_path / "teacher"), max_steps=6, eval_interval=6), quiet=True)
    return str(tmp_path / "teacher" / "best.pt")


STUDENT = ["model.d_model=16", "model.n_heads=2", "model.n_kv_heads=1"]


def student_config(corpus_dir, ckpt_dir, teacher=None, alpha=0.5, **train):
    cfg = tiny_run_config(corpus_dir, ckpt_dir, **train)
    sets = STUDENT + ([f"distill.teacher={teacher}", f"distill.alpha={alpha}", "distill.tau=2.0"] if teacher else [])
    return load_config(os.path.join(ROOT, "configs", "run", "cpu_debug.yaml"),
                       [f"data.local_dir={cfg.data.local_dir}", "data.bpe_vocab_size=300", "data.val_tokens=3000",
                        "model.n_layers=2", "model.context_len=32", f"train.ckpt_dir={ckpt_dir}",
                        "train.batch_size=4", "train.eval_tokens=512", "train.log_interval=2"]
                       + [f"train.{k}={v}" for k, v in train.items()] + sets)


def _weights(path):
    return checkpoint.load(path)["model"]


def test_alpha_zero_matches_plain_run(teacher_ckpt, corpus_dir, tmp_path):
    kw = dict(max_steps=6, eval_interval=3, warmup_steps=2)
    pretrain(student_config(corpus_dir, str(tmp_path / "plain"), **kw), quiet=True)
    h = pretrain(student_config(corpus_dir, str(tmp_path / "a0"), teacher_ckpt, alpha=0.0, **kw), quiet=True)
    a, b = _weights(str(tmp_path / "plain" / "latest.pt")), _weights(str(tmp_path / "a0" / "latest.pt"))
    assert all(torch.equal(a[k], b[k]) for k in a)      # loading the teacher draws no random numbers
    assert "val/teacher_loss" in h and "train/kl" not in h


def test_distilled_pretrain_resumes_exactly(teacher_ckpt, corpus_dir, tmp_path):
    kw = dict(max_steps=10, eval_interval=5, warmup_steps=2)
    h_a = pretrain(student_config(corpus_dir, str(tmp_path / "a"), teacher_ckpt, **kw), quiet=True)
    pretrain(student_config(corpus_dir, str(tmp_path / "b"), teacher_ckpt, **kw), quiet=True, stop_after_step=5)
    h_b = pretrain(student_config(corpus_dir, str(tmp_path / "b"), teacher_ckpt, **kw), quiet=True)
    a, b = _weights(str(tmp_path / "a" / "latest.pt")), _weights(str(tmp_path / "b" / "latest.pt"))
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-6), k
    assert [s for s, _ in h_b["val/loss"]] == [0, 5, 10]
    assert "train/kl" in h_a and "train/distill_loss" in h_a
    assert len(h_b["val/teacher_loss"]) == 1                     # measured once, not again on resume
    assert a.keys() == {k for k in a if not k.startswith("teacher")}   # the teacher is never saved with the student

    # changing the distillation settings of an existing run is refused
    with pytest.raises(ValueError, match="distill"):
        pretrain(student_config(corpus_dir, str(tmp_path / "a"), teacher_ckpt, alpha=0.9, max_steps=12,
                                eval_interval=5, warmup_steps=2), quiet=True)


def test_mismatched_teacher_refused(corpus_dir, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    other = BPETokenizer().train(fake_corpus(200, seed=3) + " xyzzy", 300, verbose=False)
    path = str(tmp_path / "other.pt")
    checkpoint.save(path, tiny_model(vocab_size=300, context_len=32), None, None, 0, {}, {}, tokenizer=other)
    with pytest.raises(ValueError, match="tokenizer"):
        pretrain(student_config(corpus_dir, str(tmp_path / "s"), path, max_steps=2, eval_interval=2), quiet=True)


def test_distilled_sft_resumes_exactly(corpus_dir, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tok = BPETokenizer().train(fake_corpus(300), 300, verbose=False)
    base, teacher = str(tmp_path / "base.pt"), str(tmp_path / "teacher.pt")
    checkpoint.save(base, tiny_model(vocab_size=300, context_len=64), None, None, 0, {}, {}, tokenizer=tok)
    checkpoint.save(teacher, tiny_model(vocab_size=300, context_len=64, d_model=96), None, None, 0, {}, {},
                    tokenizer=tok)

    def cfg(d):
        return load_config(None, [
            f"sft.base={base}", "data.tokenizer=bpe", f"data.local_dir={corpus_dir}", "data.bpe_vocab_size=300",
            "sft.n_examples=64", "sft.n_test=8", "sft.batch_size=4", "sft.grad_accum=2", "sft.epochs=2",
            "sft.eval_every=4", "sft.log_interval=2", "sft.max_len=48", "sft.warmup_steps=2", "sft.max_lr=1e-3",
            f"sft.ckpt_dir={tmp_path / d}", f"distill.teacher={teacher}", "distill.alpha=0.5", "distill.tau=1.0"])

    h_a, summary = sft(cfg("a"), quiet=True)
    sft(cfg("b"), quiet=True, stop_after_step=12)
    sft(cfg("b"), quiet=True)
    a, b = _weights(str(tmp_path / "a" / "latest.pt")), _weights(str(tmp_path / "b" / "latest.pt"))
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-6), k
    assert "sft/kl" in h_a and "teacher_sft_val_loss" in summary
