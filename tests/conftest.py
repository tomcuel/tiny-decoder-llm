import os
import random

import pytest
import torch

from tdllm.config import ModelConfig, load_config
from tdllm.data.conversations import tokenize_conversations
from tdllm.model import GPT

WORDS = ("the plant cell water light energy heat earth ocean river climate history science number "
         "student teacher learn read write measure grow change move store protect produce describe "
         "large small early common natural important simple different average local global modern "
         "carbon oxygen protein bacteria animal forest energy planet paris rome london europe africa").split()


def fake_corpus(n_lines=1500, seed=0):
    """Web-page-looking text (headings, punctuation, digits, unicode) without any download."""
    rng = random.Random(seed)
    lines = []
    for i in range(n_lines):
        heading = rng.choice(["BIOLOGY", "HISTORY", "PHYSICS", "WORLD GEOGRAPHY"])
        words = " ".join(rng.choice(WORDS) for _ in range(rng.randint(4, 12)))
        lines.append(f"{heading}:\n{words.capitalize()}{rng.choice(['.', ',', '!', '?', ';'])} {i % 97} café\n")
    return "\n".join(lines)


def fake_smoltalk(tok, max_len, n_examples, n_test=500, seed=0):
    """Stands in for data.conversations.load_smoltalk: one-word answers, short enough for tiny contexts."""
    rng = random.Random(seed)

    def talk():
        a, b = rng.sample(WORDS, 2)
        return [{"role": "user", "content": f"last: {a} {b}"}, {"role": "assistant", "content": b}]
    return tuple(tokenize_conversations(tok, [talk() for _ in range(n)], max_len) for n in (n_examples, n_test))


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    """All tests run on CPU, even on a Mac with MPS or a machine with a GPU."""
    from tdllm import env
    monkeypatch.setattr(env, "detect_device", lambda: "cpu")


@pytest.fixture
def corpus_dir(tmp_path, monkeypatch):
    """A data dir, with the FineWeb-Edu and smol-smoltalk downloads replaced by fake text."""
    from tdllm.data import conversations, corpus as dp
    monkeypatch.setattr(dp, "iter_documents", lambda name: iter([fake_corpus()]))
    monkeypatch.setattr(conversations, "load_smoltalk", fake_smoltalk)
    return str(tmp_path / "data" / "corpus")


def tiny_run_config(corpus_dir, ckpt_dir, **train):
    """cpu_debug, shrunk further, reading the fake corpus."""
    sets = [f"data.local_dir={corpus_dir}", "data.bpe_vocab_size=300", "data.val_tokens=3000",
            "model.d_model=32", "model.n_layers=2", "model.n_heads=4", "model.n_kv_heads=2", "model.context_len=32",
            f"train.ckpt_dir={ckpt_dir}", "train.batch_size=4", "train.eval_tokens=512", "train.log_interval=2"]
    sets += [f"train.{k}={v}" for k, v in train.items()]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return load_config(os.path.join(root, "configs", "run", "cpu_debug.yaml"), sets)


def tiny_model(**kw):
    torch.manual_seed(0)
    cfg = ModelConfig(**{"vocab_size": 300, "context_len": 32, "d_model": 64, "n_layers": 2,
                         "n_heads": 4, "n_kv_heads": 2, **kw})
    return GPT(cfg).eval()
