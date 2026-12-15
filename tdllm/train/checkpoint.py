"""Checkpoints that survive session ends: atomic save, resume, best checkpoint, time budget."""
import contextlib
import os
import random
import time
from dataclasses import asdict, is_dataclass

import numpy as np
import torch

from ..config import ModelConfig
from ..env import resolve_ckpt
from ..model import GPT
from ..tokenizer import load_tokenizer


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


@contextlib.contextmanager
def fixed_seed(seed=0):
    """Same random draws every time inside the block, and no effect on training: the RNG state is put back after."""
    state = rng_state()
    torch.manual_seed(seed)
    try:
        yield
    finally:
        set_rng_state(state)


def save(path, model, optimizer, scaler, step, history, config, extra=None, tokenizer=None):
    """Writes path + ".tmp" then os.replace: a disconnect mid-write never leaves a half-written file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if is_dataclass(config):
        config = asdict(config)
    torch.save({
        "model": model.state_dict(),
        "model_config": asdict(model.cfg),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else {},
        "step": step,
        "history": {k: list(v) for k, v in (history or {}).items()},
        "config": config,
        "rng": rng_state(),
        "tokenizer": tokenizer.to_spec() if tokenizer is not None else None,
        "extra": extra or {},
    }, path + ".tmp")
    os.replace(path + ".tmp", path)


def update_summary(path, summary):
    """Writes the final scores of a finished run into an existing checkpoint (everything else is unchanged)."""
    ck = load(path)
    ck["extra"]["summary"] = dict(summary)
    torch.save(ck, path + ".tmp")
    os.replace(path + ".tmp", path)


def load(path):
    # CPU first: RNG states must stay CPU tensors; load_state_dict moves weights to the model's device
    return torch.load(resolve_ckpt(path), map_location="cpu", weights_only=False)


def resume(path, model, optimizer=None, scaler=None, restore_rng=True):
    """Loads model / optimizer / scaler / RNG from `path`. Returns the checkpoint dict, or None if absent."""
    if not path or not os.path.exists(path):
        return None
    ck = load(path)
    saved = ck.get("model_config")
    if saved and saved != asdict(model.cfg):
        diff = {k: (v, getattr(model.cfg, k)) for k, v in saved.items() if getattr(model.cfg, k, None) != v}
        raise ValueError(f"{path} was saved with a different model config {diff} (saved, current): "
                         "use another run_name / ckpt_dir, or delete that checkpoint")
    model.load_state_dict(ck["model"])
    if optimizer is not None and ck.get("optimizer"):
        optimizer.load_state_dict(ck["optimizer"])
    # a bf16 run saves an empty scaler state; loading it into an enabled fp16 scaler raises
    if scaler is not None and ck.get("scaler") and scaler.is_enabled():
        scaler.load_state_dict(ck["scaler"])
    if restore_rng and ck.get("rng"):
        set_rng_state(ck["rng"])
    print(f"resumed from step {ck['step']}")
    return ck


def load_model(path, device="cpu"):
    """Checkpoint -> (model, tokenizer or None, checkpoint dict), for evaluation and chat."""
    ck = load(path)
    model = GPT(ModelConfig(**ck["model_config"]))
    model.load_state_dict(ck["model"])
    tok = load_tokenizer(ck["tokenizer"]) if ck.get("tokenizer") else None
    return model.to(device), tok, ck


class TimeBudget:
    """max_hours <= 0 means no budget. Checked right after an eval + checkpoint."""

    def __init__(self, max_hours):
        self.max_hours = max_hours
        self.t0 = time.time()

    def exceeded(self):
        return self.max_hours > 0 and (time.time() - self.t0) / 3600 > self.max_hours
