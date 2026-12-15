import json
import os

import numpy as np
import pytest
import torch

from tdllm.data import corpus as dp
from tdllm.data.corpus import get_batch, load_split, prepare_corpus
from tdllm.tokenizer import BPETokenizer

from conftest import fake_corpus


@pytest.fixture(scope="module")
def tok():
    return BPETokenizer().train(fake_corpus(300), 300, verbose=False)


def fake_docs(monkeypatch, n_docs=50, calls=None):
    docs = [fake_corpus(5, seed=i) for i in range(n_docs)]

    def iter_documents(name):
        if calls is not None:
            calls.append(name)
        yield from docs
    monkeypatch.setattr(dp, "iter_documents", iter_documents)
    return docs


def test_tokenize_split_and_meta(tok, tmp_path, monkeypatch):
    docs = fake_docs(monkeypatch)
    local = str(tmp_path / "local")
    meta = prepare_corpus("fake", tok, 0, 500, local, docs_per_batch=8)
    val, train = load_split(local, "val"), load_split(local, "train")
    assert val.dtype == np.uint16 and len(val) == meta["val_tokens"] == 500
    assert len(train) == meta["train_tokens"] and meta["exhausted"]
    # the first val_tokens go to val.bin, the rest to train.bin, with EOS after every document
    stream = [t for d in docs for t in tok.encode(d) + [tok.EOS]]
    assert list(val) + list(train) == stream


def test_stops_when_both_targets_reached(tok, tmp_path, monkeypatch):
    fake_docs(monkeypatch, n_docs=200)
    meta = prepare_corpus("fake", tok, 1000, 300, str(tmp_path / "l"), docs_per_batch=4)
    assert meta["val_tokens"] == 300 and meta["train_tokens"] >= 1000 and not meta["exhausted"]
    assert meta["docs"] < 200


def test_local_files_reused(tok, tmp_path, monkeypatch):
    calls = []
    fake_docs(monkeypatch, calls=calls)
    local = str(tmp_path / "local")
    prepare_corpus("fake", tok, 0, 500, local)
    prepare_corpus("fake", tok, 0, 500, local)
    assert len(calls) == 1
    prepare_corpus("fake", tok, 0, 10**9, local)      # asks for more than is there -> re-tokenize
    assert len(calls) == 2


def test_files_from_another_tokenizer_are_not_reused(tok, tmp_path, monkeypatch):
    calls = []
    fake_docs(monkeypatch, calls=calls)
    local = str(tmp_path / "local")
    meta = prepare_corpus("fake", tok, 0, 500, local)
    with open(os.path.join(local, "meta.json"), "w") as f:
        json.dump({**meta, "tokenizer": "other"}, f)
    prepare_corpus("fake", tok, 0, 500, local)
    assert calls == ["fake", "fake"]


def test_corpus_sample_stops_early(monkeypatch):
    read = []
    monkeypatch.setattr(dp, "iter_documents", lambda name: (read.append(i) or "x" * 100 for i in range(1000)))
    assert len(dp.corpus_sample("fake", 250)) == 250 and len(read) == 3


def test_unknown_corpus_refused():
    with pytest.raises(ValueError, match="unknown corpus"):
        next(dp.iter_documents("nope"))


def test_get_batch_shift():
    data = np.arange(1000, dtype=np.uint16)
    x, y = get_batch(data, 8, 16)
    assert x.shape == y.shape == (8, 16) and x.dtype == torch.int64
    assert torch.equal(y, x + 1)


def test_get_tokenizer_trains_and_caches(corpus_dir):
    from tdllm.config import DataConfig
    dcfg = DataConfig(tokenizer="bpe", bpe_vocab_size=300, local_dir=corpus_dir)
    tok = dp.get_tokenizer(dcfg, verbose=False)
    assert tok.vocab_size == 300 and os.path.exists(os.path.join(corpus_dir, "tokenizer.json"))
    assert dp.get_tokenizer(dcfg).to_dict() == tok.to_dict()


def test_data_dir_per_tokenizer(monkeypatch):
    from tdllm.config import DataConfig
    monkeypatch.setattr(dp, "state_root", lambda: None)
    assert dp.data_dir(DataConfig(tokenizer="bpe", bpe_vocab_size=512)) == "data/fineweb-edu-bpe512"
    assert dp.data_dir(DataConfig(name="fineweb-edu", tokenizer="hf")) == "data/fineweb-edu-SmolLM2-135M"
    monkeypatch.setattr(dp, "state_root", lambda: "/kaggle/working/tdllm_state")   # Kaggle: saved
    assert dp.data_dir(DataConfig(tokenizer="bpe", bpe_vocab_size=512)) == \
        "/kaggle/working/tdllm_state/data/fineweb-edu-bpe512"
