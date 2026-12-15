import pytest

from tdllm.tokenizer import SPECIAL_TOKENS, BPETokenizer, load_tokenizer

from conftest import fake_corpus


@pytest.fixture(scope="module")
def tok():
    return BPETokenizer().train(fake_corpus(400), 400, verbose=False)


@pytest.mark.parametrize("text", [
    "BIOLOGY:\nPlants turn light into chemical energy, how? 123 café",
    "  leading and trailing spaces  \n\n\ttabs\r\nwindows",
    "digits 0 12 345 6789 1234567 3.14159",
    "unicode: 日本語 العربية emoji 🤖👍 naïve ß",
    "",
    "<|endoftext|> inside text<|im_start|>hi<|im_end|>",
])
def test_round_trip(tok, text):
    assert tok.decode(tok.encode(text)) == text


def test_special_tokens_single_ids(tok):
    ids = tok.encode("<|im_start|>user\nhi<|im_end|><|endoftext|>")
    assert ids[0] == tok.IM_START
    assert tok.IM_END in ids and ids[-1] == tok.EOS
    assert tok.vocab_size == 400 and set(tok.special) == set(SPECIAL_TOKENS)
    # without allow_special the markers are plain text
    assert tok.IM_START not in tok.encode("<|im_start|>", allow_special=False)


def test_compresses(tok):
    text = fake_corpus(20)
    assert len(tok.encode(text)) < 0.6 * len(text.encode("utf-8"))


def test_save_load_identical(tok, tmp_path):
    path = str(tmp_path / "tok.json")
    tok.save(path)
    text = fake_corpus(30, seed=1) + " ünïcödé 42"
    for loaded in (BPETokenizer.load(path), load_tokenizer(path), load_tokenizer(tok.to_spec())):
        assert loaded.encode(text) == tok.encode(text)
        assert loaded.special == tok.special and loaded.vocab_size == tok.vocab_size
