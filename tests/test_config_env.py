import contextlib
import math
import os

import pytest
import torch

from tdllm import env
from tdllm.config import auto_config_path, load_config, parse_value
from tdllm.train.loop import get_lr, make_scaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_all_run_configs_load():
    for name in os.listdir(os.path.join(ROOT, "configs", "run")):
        load_config(os.path.join(ROOT, "configs", "run", name))


def test_cli_overrides():
    cfg = load_config(os.path.join(ROOT, "configs", "run", "cpu_debug.yaml"),
                      ["model.d_model=512", "train.max_lr=3e-4", "train.compile=true", "train.run_name=x"])
    assert cfg.model.d_model == 512 and cfg.train.max_lr == 3e-4 and cfg.train.compile is True
    assert load_config(None, ['train.sample_prompts=["a b", "c"]']).train.sample_prompts == ["a b", "c"]
    assert load_config(None, ["train.sample_prompts=In 1789"]).train.sample_prompts == ["In 1789"]     # a single prompt
    assert cfg.train.run_name == "x" and cfg.model.n_layers == 4      # model YAML still applied
    with pytest.raises(KeyError):
        load_config(None, ["model.not_a_field=1"])
    assert parse_value("512") == 512 and parse_value("The") == "The"   # "1e-3" is coerced by field type


def test_llama_only_configs():
    m = load_config(os.path.join(ROOT, "configs", "run", "fineweb_t4.yaml")).model
    assert (m.d_model, m.n_layers, m.n_heads, m.n_kv_heads) == (512, 8, 8, 4)
    with pytest.raises(KeyError):                       # the old architecture switch is gone
        load_config(None, ["model.preset=gpt2"])


@pytest.mark.parametrize("device,expected", [("cuda", "fineweb_t4"), ("mps", "cpu_debug"), ("cpu", "cpu_debug")])
def test_auto_config(device, expected):
    assert load_config(auto_config_path(device)).train.run_name == expected


def test_config_checkpoints_resolve_on_kaggle(monkeypatch, tmp_path):
    """checkpoints/<run>/best.pt (as an SFT base or distillation teacher) is in the state folder on Kaggle."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(env, "KAGGLE_WORKING", str(tmp_path / "working"))
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    path = "checkpoints/fineweb_t4/best.pt"
    assert env.resolve_ckpt(path) == path
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    assert env.resolve_ckpt(path) == os.path.join(env.default_ckpt_dir("fineweb_t4"), "best.pt")


@pytest.mark.parametrize("capability,dtype", [((7, 5), torch.float16), ((8, 0), torch.bfloat16),
                                              ((8, 9), torch.bfloat16), ((9, 0), torch.bfloat16)])
def test_precision_selection_mocked(capability, dtype):
    assert env.select_dtype("cuda", capability) == dtype


def test_precision_uses_capability_not_is_bf16_supported(monkeypatch):
    # a T4 claims emulated bf16 support; fp16 must still be picked
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (7, 5))
    assert env.select_dtype("cuda") == torch.float16


def test_cpu_precision_and_scaler():
    assert env.select_dtype("cpu") == torch.float32
    assert isinstance(env.autocast_ctx("cpu", torch.float32), contextlib.nullcontext)
    assert not make_scaler(torch.float32).is_enabled()
    assert not make_scaler(torch.bfloat16).is_enabled()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fp16 path needs CUDA")
def test_fp16_scaler_enabled():
    assert make_scaler(torch.float16).is_enabled()


def test_peak_flops_and_paths(monkeypatch):
    assert env.peak_flops("Tesla T4") == 65e12 and env.peak_flops("cpu") is None
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    assert env.default_ckpt_dir("run") == "checkpoints/run" and env.runs_dir() == "runs"
    assert env.restore_state() is None   # no-op outside Kaggle
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    assert env.in_kaggle() and not env.kaggle_interactive()
    assert env.default_ckpt_dir("run") == "/kaggle/working/tdllm_state/run"
    assert env.runs_dir() == "/kaggle/working/tdllm_state/runs"


def test_kaggle_restore_state(monkeypatch, tmp_path):
    """Version 2 finds version 1's output under /kaggle/input and copies it back; newer local files win."""
    working, inp = tmp_path / "working", tmp_path / "input"
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    monkeypatch.setattr(env, "KAGGLE_WORKING", str(working))
    monkeypatch.setattr(env, "KAGGLE_INPUT", str(inp))
    assert env.restore_state(verbose=False) == str(working / "tdllm_state")   # nothing to restore yet

    old = inp / "notebooks" / "me" / "tdllm-pretrain" / "tdllm_state"         # nested mount layout
    (old / "fineweb_t4").mkdir(parents=True)
    (old / "fineweb_t4" / "latest.pt").write_text("v1")
    (old / "data" / "fw").mkdir(parents=True)
    (old / "data" / "fw" / "train.bin").write_text("tokens")
    (working / "tdllm_state" / "fineweb_t4").mkdir(parents=True)
    (working / "tdllm_state" / "fineweb_t4" / "best.pt").write_text("this session")
    (working / "tdllm_state" / "fineweb_t4" / "latest.pt").write_text("this session")

    assert env.find_previous_state() == str(old)
    root = env.restore_state(verbose=False)
    assert (working / "tdllm_state" / "data" / "fw" / "train.bin").read_text() == "tokens"
    assert (working / "tdllm_state" / "fineweb_t4" / "latest.pt").read_text() == "this session"
    assert env.copy_missing(str(old), root) == 0   # idempotent

    # a second notebook's output attached too (e.g. SFT): both are restored, the newest copy of a file wins
    other = inp / "notebooks" / "me" / "tdllm-sft" / "tdllm_state"
    (other / "sft_smoltalk").mkdir(parents=True)
    (other / "sft_smoltalk" / "best.pt").write_text("sft")
    (other / "data" / "fw").mkdir(parents=True)
    (other / "data" / "fw" / "train.bin").write_text("newer tokens")
    os.utime(old / "fineweb_t4" / "latest.pt", (1, 1)); os.utime(old / "data" / "fw" / "train.bin", (1, 1))
    (working / "tdllm_state" / "data" / "fw" / "train.bin").unlink()
    assert env.find_previous_states() == [str(other), str(old)]
    env.restore_state(verbose=False)
    assert (working / "tdllm_state" / "sft_smoltalk" / "best.pt").read_text() == "sft"
    assert (working / "tdllm_state" / "data" / "fw" / "train.bin").read_text() == "newer tokens"


def test_lr_schedule():
    kw = dict(max_steps=1000, max_lr=1e-3, min_lr_ratio=0.1, warmup_steps=100)
    assert math.isclose(get_lr(0, **kw), 1e-3 / 100)              # warmup start
    assert math.isclose(get_lr(99, **kw), 1e-3)                   # warmup end = peak
    assert math.isclose(get_lr(100, **kw), 1e-3)                  # cosine starts at the peak
    assert max(get_lr(s, **kw) for s in range(1001)) <= 1e-3 + 1e-12
    assert math.isclose(get_lr(550, **kw), 0.5 * (1e-3 + 1e-4))   # half-way
    assert math.isclose(get_lr(1000, **kw), 1e-4)                 # final = min_lr
    assert math.isclose(get_lr(5000, **kw), 1e-4)
