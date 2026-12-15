import io

import pytest
import torch

from tdllm.use.chat import chatml, reply
from tdllm.config import load_config
from tdllm.tokenizer import BPETokenizer
from tdllm.train import checkpoint
from tdllm.train.sft import sft

from conftest import fake_corpus, tiny_model


@pytest.fixture
def base_ckpt(tmp_path):
    tok = BPETokenizer().train(fake_corpus(300), 300, verbose=False)
    model = tiny_model(vocab_size=tok.vocab_size, context_len=64)
    path = str(tmp_path / "base.pt")
    checkpoint.save(path, model, None, None, 0, {}, {}, tokenizer=tok)
    return path, model, tok


def sft_config(base, corpus_dir, ckpt_dir):
    return load_config(None, [
        f"sft.base={base}", "data.tokenizer=bpe", f"data.local_dir={corpus_dir}", "data.bpe_vocab_size=300",
        "sft.n_examples=64", "sft.n_test=8", "sft.batch_size=4", "sft.grad_accum=2", "sft.epochs=2",
        "sft.eval_every=4", "sft.log_interval=2", "sft.max_len=48", "sft.warmup_steps=2", "sft.max_lr=1e-3",
        f"sft.ckpt_dir={ckpt_dir}"])


def test_sft_resume_matches_uninterrupted(base_ckpt, corpus_dir, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base = base_ckpt[0]
    h_a, summary = sft(sft_config(base, corpus_dir, str(tmp_path / "a")), quiet=True)
    sft(sft_config(base, corpus_dir, str(tmp_path / "b")), quiet=True, stop_after_step=12)  # mid epoch 2
    assert checkpoint.load(str(tmp_path / "b" / "latest.pt"))["extra"]["epoch"] == 1
    h_b, _ = sft(sft_config(base, corpus_dir, str(tmp_path / "b")), quiet=True)

    a, b = checkpoint.load(str(tmp_path / "a" / "latest.pt")), checkpoint.load(str(tmp_path / "b" / "latest.pt"))
    assert a["step"] == b["step"] == 16
    for k in a["model"]:
        assert torch.allclose(a["model"][k], b["model"][k], atol=1e-6), k
    assert [s for s, _ in h_b["sft/val_loss"]] == [s for s, _ in h_a["sft/val_loss"]] == [0, 4, 8, 12, 16]
    assert h_a["sft/val_loss"][-1][1] < h_a["sft/val_loss"][0][1]
    assert [s for s, _ in a["extra"]["samples"]] == [0, 4, 8, 12, 16] and len(a["extra"]["samples"][0][1]) == 3
    assert [s for s, _ in b["extra"]["samples"]] == [0, 4, 8, 12, 16]        # kept across the resume
    assert "sft_val_loss" in summary and "pretrain_val_before" not in summary
    for name in ("latest.pt", "best.pt"):                                    # the final scores are in the files
        assert checkpoint.load(str(tmp_path / "a" / name))["extra"]["summary"] == summary


def test_finished_sft_rerun_only_measures_again(base_ckpt, corpus_dir, tmp_path, monkeypatch):
    """A run whose final measures crashed: running it again doesn't train, and fills in the missing scores."""
    monkeypatch.chdir(tmp_path)
    cfg = sft_config(base_ckpt[0], corpus_dir, str(tmp_path / "a"))
    _, summary = sft(cfg, quiet=True)
    latest = str(tmp_path / "a" / "latest.pt")
    before = checkpoint.load(latest)
    checkpoint.update_summary(latest, {})
    monkeypatch.setattr("tdllm.train.sft.train_step", lambda *a, **k: pytest.fail("trained again"))
    _, again = sft(cfg, quiet=True)
    after = checkpoint.load(latest)
    assert again == summary == after["extra"]["summary"] and after["step"] == before["step"]
    assert all(torch.equal(before["model"][k], after["model"][k]) for k in before["model"])
    assert after["optimizer"]["state"].keys() == before["optimizer"]["state"].keys()


def test_val_loss_does_not_depend_on_batch_size(base_ckpt):
    import numpy as np
    from tdllm.eval.lm import val_loss
    data = np.random.default_rng(0).integers(0, 300, 1000).astype(np.uint16)
    a, b = (val_loss(base_ckpt[1], data, 900, batch_size=n) for n in (8, 2))
    assert a == pytest.approx(b, abs=1e-5)


def test_chatml_and_reply(base_ckpt):
    _, model, tok = base_ckpt
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
    ids = chatml(tok, msgs)
    assert tok.decode(ids) == "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    assert ids.count(tok.IM_START) == 3 and ids.count(tok.IM_END) == 2
    out = io.StringIO()
    torch.manual_seed(0)
    text = reply(model, tok, msgs, max_new_tokens=20, out=out)
    assert out.getvalue() == text + "\n"
    assert "<|im_end|>" not in text
    # long conversations are truncated to fit context_len - max_new_tokens
    long = [{"role": "user", "content": fake_corpus(5)}]
    reply(model, tok, long, max_new_tokens=16, stream=False)
