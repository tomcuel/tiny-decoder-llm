import glob
import os
import subprocess
import sys

from tdllm.train import sizing
from tdllm.eval import evaluate
from tdllm.train import checkpoint, pretrain

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_cpu_debug_smoke(corpus_dir, tmp_path, monkeypatch, capsys):
    """python -m tdllm.train.pretrain --config configs/run/cpu_debug.yaml (fake corpus, ~1M params, 50 steps)."""
    monkeypatch.chdir(tmp_path)
    config = os.path.join(ROOT, "configs", "run", "cpu_debug.yaml")
    pretrain.main(["--config", config, "--set", f"data.local_dir={corpus_dir}", "--set", "train.ckpt_dir=ck"])
    out = capsys.readouterr().out
    assert "step     50/50" in out and "tok/s" in out and "upd" in out and "ETA" in out
    ck = checkpoint.load("ck/latest.pt")
    assert ck["step"] == 50 and os.path.exists("ck/best.pt") and os.path.exists("ck/config.yaml")
    assert 0.5e6 < sum(v.numel() for k, v in ck["model"].items() if k != "lm_head.weight") < 1.5e6
    val = [v for _, v in ck["history"]["val/loss"]]
    assert val[-1] < val[0] - 1.0, "the model should learn something in 50 steps"
    for key in ["train/loss", "lr", "grad_norm", "perf/tokens_per_s", "update_ratio/mean",
                "val/bits_per_byte", "val/generalization_gap", "val/perplexity"]:
        assert key in ck["history"], key
    assert glob.glob("runs/cpu_debug/events.out.tfevents.*"), "no TensorBoard log"

    # the trained checkpoint can be evaluated and sized
    evaluate.main(["--ckpt", "ck/best.pt", "--hellaswag-n", "0"])
    assert "bits/byte" in capsys.readouterr().out
    sizing.main(["--config", config])
    assert "Chinchilla" in capsys.readouterr().out


def test_cpu_debug_distilled(corpus_dir, tmp_path, monkeypatch, capsys):
    """cpu_debug teaches a 4× narrower student through the CLI; size reports the teacher's overhead."""
    monkeypatch.chdir(tmp_path)
    config = os.path.join(ROOT, "configs", "run", "cpu_debug.yaml")
    common = ["--config", config, "--set", f"data.local_dir={corpus_dir}", "--set", "train.max_steps=20"]
    pretrain.main(common + ["--set", "train.ckpt_dir=teacher", "--set", "train.run_name=teacher"])
    student = common + ["--set", "train.ckpt_dir=student", "--set", "train.run_name=student",
                        "--set", "model.d_model=32", "--set", "distill.teacher=teacher/best.pt"]
    pretrain.main(student)
    out = capsys.readouterr().out
    assert "teacher teacher/best.pt: val loss" in out and "| kl " in out and "distillation overhead" in out
    ck = checkpoint.load("student/latest.pt")
    assert ck["step"] == 20 and ck["config"]["distill"]["teacher"] == "teacher/best.pt"
    assert {"train/kl", "train/distill_loss", "val/teacher_loss"} <= set(ck["history"])
    sizing.main(["--config", config, "--set", "model.d_model=32", "--set", "distill.teacher=teacher/best.pt"])
    assert "equal-compute baseline" in capsys.readouterr().out


def test_every_command_starts():
    """Each module doubles as a command: --help must work (no circular import when run with -m)."""
    for module in ["data.corpus", "train.pretrain", "train.sft", "eval.evaluate", "train.sizing", "use.chat", "use.generate", "use.app", "use.publish"]:
        r = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", "-m", f"tdllm.{module}", "--help"],
                           cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0 and "usage:" in r.stdout, f"{module}: {r.stderr[-500:]}"
