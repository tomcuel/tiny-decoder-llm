import random

import pytest

from tdllm.data.conversations import collate, encode_conversation, length_grouped_batches, tokenize_conversations
from tdllm.tokenizer import BPETokenizer

from conftest import fake_corpus


@pytest.fixture(scope="module")
def tok():
    return BPETokenizer().train(fake_corpus(300), 350, verbose=False)


MESSAGES = [{"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What do plants make?"},
            {"role": "assistant", "content": "Oxygen and sugar."},
            {"role": "user", "content": "From what?"},
            {"role": "assistant", "content": "Light!"}]


def test_only_assistant_content_and_im_end_are_trained(tok):
    ids, labels = encode_conversation(tok, MESSAGES, 1000)
    trained = [l for l in labels if l != -100]
    expected = []
    for m in MESSAGES:
        if m["role"] == "assistant":
            expected += tok.encode(m["content"]) + [tok.IM_END]
    assert trained == expected
    assert tok.decode(trained) == "Oxygen and sugar.<|im_end|>Light!<|im_end|>"


def test_shift(tok):
    ids, labels = encode_conversation(tok, MESSAGES, 1000)
    full = []
    for m in MESSAGES:
        full += tok.encode(f"<|im_start|>{m['role']}\n") + tok.encode(m["content"]) + [tok.IM_END] + tok.encode("\n")
    assert ids == full[:-1] and len(labels) == len(ids)
    for i, l in enumerate(labels):   # every label is the next input token
        if l != -100:
            assert l == full[i + 1]


def test_truncation_and_drop(tok):
    ids, labels = encode_conversation(tok, MESSAGES, 10)
    assert len(ids) == len(labels) == 10
    assert tokenize_conversations(tok, [MESSAGES], 10) == []   # no trained tokens left -> dropped
    assert len(tokenize_conversations(tok, [MESSAGES], 1000)) == 1


def test_length_grouped_batches_and_collate(tok):
    examples = [([1] * n, [-100] * (n - 1) + [5]) for n in random.Random(0).choices(range(1, 60), k=403)]
    batches = length_grouped_batches(examples, 8, rng=random.Random(0))
    assert sorted(i for b in batches for i in b) == list(range(len(examples)))
    assert batches == length_grouped_batches(examples, 8, rng=random.Random(0))   # reproducible
    x, y = collate([examples[i] for i in batches[0]], pad_id=tok.EOS)
    L = max(len(examples[i][0]) for i in batches[0])
    assert x.shape == y.shape == (len(batches[0]), L)
    for row, i in enumerate(batches[0]):
        n = len(examples[i][0])
        assert (x[row, n:] == tok.EOS).all() and (y[row, n:] == -100).all()
