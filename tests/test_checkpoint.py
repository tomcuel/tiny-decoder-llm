import os

import torch

from tdllm.train.monitor import samples_html
from tdllm.train import checkpoint
from tdllm.train.loop import make_scaler
from tdllm.train.pretrain import continue_prompts, pretrain

from conftest import tiny_model, tiny_run_config


def _state(path):
    ck = checkpoint.load(path)
    return ck["model"], ck["optimizer"], ck


def test_resume_matches_uninterrupted_run(corpus_dir, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)        # TensorBoard logs go to ./runs
    kw = dict(max_steps=10, eval_interval=5, warmup_steps=2)

    # A: 10 steps in one go
    pretrain(tiny_run_config(corpus_dir, str(tmp_path / "a"), **kw), quiet=True)
    # B: 5 steps, stop, rebuild everything from scratch, resume, 5 more
    cfg_b = tiny_run_config(corpus_dir, str(tmp_path / "b"), **kw)
    pretrain(cfg_b, quiet=True, stop_after_step=5)
    assert checkpoint.load(str(tmp_path / "b" / "latest.pt"))["step"] == 5
    history = pretrain(tiny_run_config(corpus_dir, str(tmp_path / "b"), **kw), quiet=True)

    model_a, opt_a, ck_a = _state(str(tmp_path / "a" / "latest.pt"))
    model_b, opt_b, ck_b = _state(str(tmp_path / "b" / "latest.pt"))
    assert ck_a["step"] == ck_b["step"] == 10
    for k in model_a:
        assert torch.allclose(model_a[k], model_b[k], atol=1e-6), k
    for i, s in opt_a["state"].items():
        for k, v in s.items():
            assert torch.allclose(v, opt_b["state"][i][k], atol=1e-6), (i, k)
    # the resumed run did not repeat the step-5 eval
    assert [s for s, _ in history["val/loss"]] == [0, 5, 10]
    assert [s for s, _ in ck_a["history"]["val/loss"]] == [0, 5, 10]
    assert os.path.exists(tmp_path / "b" / "best.pt")

    # re-running a finished run is a no-op
    again = pretrain(tiny_run_config(corpus_dir, str(tmp_path / "b"), **kw), quiet=True)
    assert [s for s, _ in again["val/loss"]] == [0, 5, 10]


def test_atomic_save_and_empty_scaler(tmp_path):
    m = tiny_model()
    opt = m.configure_optimizer(1e-3, 0.1)
    path = str(tmp_path / "ck" / "latest.pt")
    checkpoint.save(path, m, opt, make_scaler(torch.bfloat16), 3, {"val/loss": [(0, 1.0)]}, {"a": 1})
    assert os.path.exists(path) and not os.path.exists(path + ".tmp")
    ck = checkpoint.load(path)
    assert ck["scaler"] == {}       # bf16 / fp32 runs save an empty scaler state

    class EnabledScaler:            # stands in for an fp16 GradScaler on a GPU
        loaded = False
        def is_enabled(self): return True
        def load_state_dict(self, s): EnabledScaler.loaded = True

    m2 = tiny_model()
    ck = checkpoint.resume(path, m2, m2.configure_optimizer(1e-3, 0.1), EnabledScaler())
    assert ck["step"] == 3 and not EnabledScaler.loaded
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), m2.state_dict().values()))
    assert checkpoint.resume(str(tmp_path / "missing.pt"), m2) is None


def test_time_budget():
    assert not checkpoint.TimeBudget(0).exceeded()
    b = checkpoint.TimeBudget(1e-3)
    b.t0 -= 10   # pretend 10 s elapsed (> 3.6 s)
    assert b.exceeded()


def test_resume_refuses_other_model_config(tmp_path):
    import pytest
    m = tiny_model()
    path = str(tmp_path / "latest.pt")
    checkpoint.save(path, m, None, None, 1, {}, {})
    with pytest.raises(ValueError, match="different model config"):
        checkpoint.resume(path, tiny_model(d_model=32))


def test_samples_are_comparable_stored_and_do_not_touch_training(corpus_dir, tmp_path, monkeypatch, capsys):
    """Same weights -> same text at every eval; asking for samples must not change the trained weights."""
    monkeypatch.chdir(tmp_path)
    prompts = ["the plant", "a river"]

    def run(name, stop=None, **kw):
        cfg = tiny_run_config(corpus_dir, name, max_steps=6, eval_interval=2, run_name=name)
        for k, v in kw.items():
            setattr(cfg.train, k, v)
        pretrain(cfg, stop_after_step=stop)
        return checkpoint.load(f"{name}/latest.pt")
    with_samples, without = run("a", sample_prompts=prompts), run("b", sample_prompts=[])
    assert "[the plant]" in capsys.readouterr().out
    for k in with_samples["model"]:
        assert torch.equal(with_samples["model"][k], without["model"][k]), k

    samples = with_samples["extra"]["samples"]
    assert [s for s, _ in samples] == [0, 2, 4, 6] and all(list(t) == prompts for _, t in samples)
    run("c", stop=2, sample_prompts=prompts)
    assert run("c", sample_prompts=prompts)["extra"]["samples"] == samples       # interrupted + resumed: nothing lost

    model, tok, _ = checkpoint.load_model("a/latest.pt")
    assert continue_prompts(model, tok, prompts) == samples[-1][1]
    page = samples_html([(i, {"<p>": f"text {i}"}) for i in range(20)], max_rows=3)
    assert "&lt;p&gt;" in page and all(f"text {i}<" in page for i in (0, 10, 19)) and page.count("<tr>") == 4
