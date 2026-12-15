"""SFT data: ChatML with loss masking, length-grouped batches, smol-smoltalk."""
import random

import torch


# ---------------------------------------------------------
# ChatML: <|im_start|>{role}\n{content}<|im_end|>\n
# ---------------------------------------------------------
def encode_conversation(tok, messages, max_len):
    """Returns (input ids, labels), already shifted by one and truncated to max_len.

    Labels are -100 on system/user turns, role headers and the trailing newline; the assistant
    content *and* its <|im_end|> are trained, so the model learns the reply and when to stop.
    """
    newline = tok.encode("\n")
    ids, labels = [], []
    for m in messages:
        header = tok.encode(f"<|im_start|>{m['role']}\n")
        body = tok.encode(m["content"]) + [tok.IM_END]
        ids += header + body + newline
        if m["role"] == "assistant":
            labels += [-100] * len(header) + body + [-100] * len(newline)
        else:
            labels += [-100] * (len(header) + len(body) + len(newline))   # system / user turns: context only
    ids, labels = ids[: max_len + 1], labels[: max_len + 1]
    return ids[:-1], labels[1:]


def tokenize_conversations(tok, conversations, max_len):
    """Drops examples left with no trained tokens (e.g. the reply was truncated away)."""
    out = []
    for messages in conversations:
        ids, labels = encode_conversation(tok, messages, max_len)
        if any(l != -100 for l in labels):
            out.append((ids, labels))
    return out


def load_smoltalk(tok, max_len, n_examples, n_test=500, seed=0):
    """HuggingFaceTB/smol-smoltalk -> (train, test) lists of (ids, labels)."""
    from datasets import load_dataset
    train = load_dataset("HuggingFaceTB/smol-smoltalk", split="train").shuffle(seed=seed)
    train = train.select(range(min(n_examples, len(train))))
    test = load_dataset("HuggingFaceTB/smol-smoltalk", split="test").shuffle(seed=seed)
    test = test.select(range(min(n_test, len(test))))
    return (tokenize_conversations(tok, (ex["messages"] for ex in train), max_len),
            tokenize_conversations(tok, (ex["messages"] for ex in test), max_len))


# ---------------------------------------------------------
# Batching
# ---------------------------------------------------------
def length_grouped_batches(examples, batch_size, shuffle=True, rng=None):
    """Shuffle, sort by length within chunks of 50 batches, then shuffle the batches: little padding."""
    rng = rng or random
    idx = list(range(len(examples)))
    if shuffle:
        rng.shuffle(idx)
    chunk = batch_size * 50
    batches = []
    for c in range(0, len(idx), chunk):
        part = sorted(idx[c : c + chunk], key=lambda i: len(examples[i][0]))
        batches += [part[j : j + batch_size] for j in range(0, len(part), batch_size)]
    if shuffle:
        rng.shuffle(batches)
    return batches


def collate(batch, pad_id, device="cpu"):
    """Right-pad inputs with EOS and labels with -100 (causal attention: padding never affects real tokens)."""
    L = max(len(x) for x, _ in batch)
    x = torch.full((len(batch), L), pad_id, dtype=torch.long)
    y = torch.full((len(batch), L), -100, dtype=torch.long)
    for i, (ids, labels) in enumerate(batch):
        x[i, : len(ids)] = torch.tensor(ids)
        y[i, : len(labels)] = torch.tensor(labels)
    return x.to(device), y.to(device)
