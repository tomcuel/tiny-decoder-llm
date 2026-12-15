import os

import pytest
import torch

from tdllm.tokenizer import BPETokenizer
from tdllm.train import checkpoint
from tdllm.use import publish
from tdllm.use.generate import complete, load, load_exported, stream

from conftest import fake_corpus, tiny_model


@pytest.fixture
def trained(tmp_path):
    tok = BPETokenizer().train(fake_corpus(300), 300, verbose=False)
    model = tiny_model(vocab_size=tok.vocab_size, context_len=64)
    path = str(tmp_path / "best.pt")
    checkpoint.save(path, model, None, None, 7, {"val/loss": [(7, 4.5)]}, {"train": {"run_name": "tiny"}}, tokenizer=tok)
    return path, model, tok


def test_stream_grows_and_respects_limits(trained):
    _, model, tok = trained
    ids = tok.encode("the cat")
    torch.manual_seed(0)
    texts = list(stream(model, tok, ids, max_new_tokens=20, temperature=1.0))
    assert texts and all(b.startswith(a) for a, b in zip(texts, texts[1:]))   # each yield extends the last
    assert len(texts) <= 20 + 1                   # at most one yield per token, plus the final text
    # greedy decoding with a stop token: stops right before it
    stop_id = model(torch.tensor([ids]))[0][0, -1].argmax().item()
    assert list(stream(model, tok, ids, 20, temperature=0, stop={stop_id})) == []
    # a prompt longer than the context is cut to fit
    assert list(stream(model, tok, tok.encode(fake_corpus(20)), 8, temperature=0))


def test_complete_is_reproducible_with_a_seed(trained):
    _, model, tok = trained
    torch.manual_seed(1)
    a = complete(model, tok, "the cat", 15)
    torch.manual_seed(1)
    assert complete(model, tok, "the cat", 15) == a


def test_published_file_matches_the_checkpoint(trained, tmp_path):
    path, model, tok = trained
    out = str(tmp_path / "pub" / "model.pt")
    facts, model_config = publish.export(path, out)
    assert facts == {"step": 7, "val_loss": 4.5, "run_name": tmp_path.name} and model_config["vocab_size"] == tok.vocab_size
    assert os.path.getsize(out) < os.path.getsize(path)
    m, t = load_exported(out)
    x = torch.tensor([tok.encode("the cat sat")])
    assert (m(x)[0] - model(x)[0]).abs().max() < 1e-2              # fp16 weights, fp32 model
    assert t.encode("the cat sat") == tok.encode("the cat sat")
    m2, _ = load(path)                                             # a local .pt loads the same way
    assert torch.equal(m2(x)[0], model(x)[0])
    assert "| 4.500 |" in publish.model_card("user/tiny", facts, model_config)


def test_space_files(tmp_path):
    pytest.importorskip("gradio")
    folder = publish.stage_space(str(tmp_path / "space"), complete="user/a", chat="user/b")
    app = open(os.path.join(folder, "app.py")).read()
    assert "build(complete='user/a', chat='user/b')" in app
    assert "sdk: gradio" in open(os.path.join(folder, "README.md")).read()
    assert os.path.exists(os.path.join(folder, "tdllm", "use", "app.py"))
    assert not os.path.exists(os.path.join(folder, "tdllm", "README.md"))


def test_app_builds_and_answers(trained):
    pytest.importorskip("gradio")
    from tdllm.use.app import build
    path = trained[0]
    page = build(complete=path, chat=path, device="cpu")
    fns = {getattr(f.fn, "__name__", ""): f.fn for f in page.fns.values()}
    torch.manual_seed(0)
    *_, text = fns["on_complete"]("the cat", 10, 0.8, 50)
    assert text.startswith("the cat")
