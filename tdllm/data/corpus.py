"""Pre-training data: corpus -> uint16 train.bin / val.bin, memmap batches.

On Kaggle the token files live in the saved state folder, so the next version reuses them (see env.restore_state).

python -m tdllm.data.corpus --config configs/run/fineweb_t4.yaml      # tokenize now (training does it if needed)
"""
import json
import os
import time

import numpy as np
import torch

from ..config import parse_args
from ..env import state_root
from ..tokenizer import BPETokenizer, HFTokenizer

BPE_TRAIN_CHARS = 1_000_000     # the from-scratch BPE tokenizer is pure Python: ~5-15 s on this much text


# ---------------------------------------------------------
# Sources
# ---------------------------------------------------------
def iter_documents(name):
    """Yields raw text documents (streamed: the dataset is never downloaded in full)."""
    if name != "fineweb-edu":
        raise ValueError(f"unknown corpus {name!r}")
    from datasets import load_dataset
    for doc in load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True):
        yield doc["text"]


def _close(docs):
    """Stop a stream left half-read now. Otherwise Python cleans it up at exit, and Hugging Face's streaming
    can block there forever: the command prints "done" but never ends (a whole Kaggle session lost once)."""
    close = getattr(docs, "close", None)
    if close:
        close()


def corpus_sample(name, n_chars=BPE_TRAIN_CHARS):
    """The first n_chars characters of the corpus, to train the from-scratch BPE tokenizer."""
    parts, n = [], 0
    docs = iter_documents(name)
    for doc in docs:
        parts.append(doc)
        n += len(doc)
        if n >= n_chars:
            break
    _close(docs)
    return "\n".join(parts)[:n_chars]


# ---------------------------------------------------------
# Paths + tokenizer for a DataConfig
# ---------------------------------------------------------
def data_dir(dcfg):
    """One folder per corpus and tokenizer: <data>/<name>-<tokenizer> (on Kaggle: inside the saved state folder)."""
    sub = f"{dcfg.name}-" + (f"bpe{dcfg.bpe_vocab_size}" if dcfg.tokenizer == "bpe" else dcfg.hf_repo.split("/")[-1])
    return dcfg.local_dir or os.path.join(state_root() or "", "data", sub)


def get_tokenizer(dcfg, verbose=True):
    """HF tokenizer, or the from-scratch BPE tokenizer: loaded from the data folder, or trained on a sample."""
    if dcfg.tokenizer == "hf":
        return HFTokenizer(dcfg.hf_repo)
    local = data_dir(dcfg)
    path = os.path.join(local, "tokenizer.json")
    if os.path.exists(path):
        tok = BPETokenizer.load(path)
        if tok.vocab_size == dcfg.bpe_vocab_size:
            return tok
    t0 = time.time()
    tok = BPETokenizer().train(corpus_sample(dcfg.name), dcfg.bpe_vocab_size, verbose=verbose)
    print(f"trained BPE tokenizer ({tok.vocab_size} tokens) in {time.time() - t0:.1f}s")
    os.makedirs(local, exist_ok=True)
    tok.save(path)
    return tok


# ---------------------------------------------------------
# Corpus -> token files
# ---------------------------------------------------------
def _meta_ok(folder, train_tokens, val_tokens, tokenizer_name):
    path = os.path.join(folder, "meta.json") if folder else None
    if not path or not os.path.exists(path):
        return None
    with open(path) as f:
        meta = json.load(f)
    if meta.get("tokenizer") != tokenizer_name:
        return None
    if not all(os.path.exists(os.path.join(folder, f"{s}.bin")) for s in ("train", "val")):
        return None
    covers = meta["val_tokens"] >= val_tokens and (meta["train_tokens"] >= train_tokens > 0
                                                   or meta.get("exhausted", False))
    return meta if covers else None


def prepare_corpus(name, tokenizer, train_tokens, val_tokens, local_dir, docs_per_batch=1024):
    """Tokenize `name` into local_dir/{train,val}.bin (+ meta.json). train_tokens=0 means the whole corpus.

    Valid files already in local_dir are reused.
    """
    tok_name = tokenizer.name
    meta = _meta_ok(local_dir, train_tokens, val_tokens, tok_name)
    if meta:
        print("using existing local token files:", meta)
        return meta
    assert tokenizer.vocab_size < 2**16, "token ids are stored as uint16"
    os.makedirs(local_dir, exist_ok=True)
    eos = tokenizer.EOS
    target = train_tokens if train_tokens > 0 else float("inf")
    f_val = open(os.path.join(local_dir, "val.bin"), "wb")
    f_train = open(os.path.join(local_dir, "train.bin"), "wb")
    n_val = n_train = n_docs = 0
    t0, buffer, last_print = time.time(), [], 0
    exhausted = True

    def flush(texts):
        nonlocal n_val, n_train
        for ids in tokenizer.encode_batch(texts):
            arr = np.array(ids + [eos], dtype=np.uint16)
            k = max(0, min(len(arr), val_tokens - n_val))   # the first val_tokens go to val.bin
            if k:
                f_val.write(arr[:k].tobytes()); n_val += k
            if k < len(arr):
                f_train.write(arr[k:].tobytes()); n_train += len(arr) - k

    def progress():
        dt = time.time() - t0
        rate = (n_val + n_train) / max(dt, 1e-9)
        eta = f"{(target - n_train) / rate / 60:.0f} min" if target != float("inf") else "?"
        print(f"{n_docs:,} docs | {n_val:,} val + {n_train:,} train tokens | {rate / 1e6:.2f}M tok/s | ETA {eta}")

    docs = iter_documents(name)
    for doc in docs:
        buffer.append(doc); n_docs += 1
        if len(buffer) == docs_per_batch:
            flush(buffer); buffer = []
            if n_docs - last_print >= docs_per_batch * 50:
                progress(); last_print = n_docs
            if n_val >= val_tokens and n_train >= target:   # both targets must be reached
                exhausted = False
                break
    _close(docs)
    if buffer:
        flush(buffer)
    f_val.close(); f_train.close()
    progress()

    meta = {"train_tokens": n_train, "val_tokens": n_val, "docs": n_docs, "tokenizer": tok_name,
            "vocab_size": tokenizer.vocab_size, "exhausted": exhausted}
    with open(os.path.join(local_dir, "meta.json"), "w") as f:
        json.dump(meta, f)
    print("done:", meta)
    return meta


def prepare_from_config(dcfg, tokenizer=None):
    """get_tokenizer + prepare_corpus for a DataConfig. Returns (tokenizer, meta, local_dir)."""
    tokenizer = tokenizer or get_tokenizer(dcfg)
    local = data_dir(dcfg)
    small = 0 < dcfg.train_tokens < 10_000_000       # small samples: check the target more often
    meta = prepare_corpus(dcfg.name, tokenizer, dcfg.train_tokens, dcfg.val_tokens, local,
                          docs_per_batch=128 if small else 1024)
    return tokenizer, meta, local


def load_split(local_dir, split):
    return np.memmap(os.path.join(local_dir, f"{split}.bin"), dtype=np.uint16, mode="r")


# ---------------------------------------------------------
# Batches straight from disk
# ---------------------------------------------------------
def get_batch(data, batch_size, context_len, device="cpu"):
    """Random windows; y = x shifted by one."""
    ix = np.random.randint(0, len(data) - context_len - 1, batch_size)
    x = np.stack([data[i : i + context_len] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1 : i + 1 + context_len] for i in ix]).astype(np.int64)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    if str(device).startswith("cuda"):
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def main(argv=None):
    cfg, _ = parse_args(__doc__, argv)
    prepare_from_config(cfg.data)


if __name__ == "__main__":
    from tdllm.env import run_and_exit
    run_and_exit(main)
