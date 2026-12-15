import json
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
    assert facts == {"step": 7, "val_loss": 4.5, "base": None, "run_name": tmp_path.name} and model_config["vocab_size"] == tok.vocab_size
    assert os.path.getsize(out) < os.path.getsize(path)
    m, t = load_exported(out)
    x = torch.tensor([tok.encode("the cat sat")])
    assert (m(x)[0] - model(x)[0]).abs().max() < 1e-2              # fp16 weights, fp32 model
    assert t.encode("the cat sat") == tok.encode("the cat sat")
    m2, _ = load(path)                                             # a local .pt loads the same way
    assert torch.equal(m2(x)[0], model(x)[0])
    assert "| 4.500 |" in publish.model_card("user/tiny", facts, model_config)


def test_model_folder_has_the_training_curves(trained, tmp_path, monkeypatch, capsys):
    path, model, tok = trained
    monkeypatch.chdir(tmp_path)
    run = tmp_path.name
    publish.main(["model", "--ckpt", path, "--repo", "user/tiny", "--dry-run", "no_logs"])
    assert not os.path.exists("no_logs/runs") and "Training metrics" not in open("no_logs/README.md").read()
    os.makedirs(f"runs/{run}")
    for name in ("events.out.tfevents.1.host.2.0", "notes.txt"):
        open(f"runs/{run}/{name}", "w").close()
    publish.main(["model", "--ckpt", path, "--repo", "user/tiny", "--dry-run", "out"])
    assert os.listdir(f"out/runs/{run}") == ["events.out.tfevents.1.host.2.0"]      # the logs, nothing else
    card = open("out/README.md").read()
    assert "Training metrics" in card and "license: mit" in card and "from-scratch" in card


def test_card_credits_the_base_model(trained, tmp_path):
    _, model, tok = trained
    for base, shown in [("HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M"), ("/x/fineweb_t4/best.pt", "fineweb_t4")]:
        path = str(tmp_path / "sft.pt")
        checkpoint.save(path, model, None, None, 7, {"sft/val_loss": [(7, 1.5)]}, {"sft": {"base": base}}, tokenizer=tok)
        card = publish.model_card("user/chat", *publish.export(path, str(tmp_path / "m.pt")))
        assert f"fine-tuned to chat from `{shown}`" in card
        assert ("base_model: " + base in card and "license: apache-2.0" in card) == ("SmolLM2" in base)


def test_space_files(tmp_path):
    folder = publish.stage_space(str(tmp_path / "space"), complete="user/a", chat="user/b")
    assert sorted(os.listdir(folder)) == ["README.md", "app.js", "index.html", "models.json", "worker.js"]
    assert json.load(open(os.path.join(folder, "models.json"))) == {"complete": "user/a", "chat": "user/b"}
    readme = open(os.path.join(folder, "README.md")).read()
    assert "sdk: static" in readme and "  - user/a\n  - user/b\n" in readme


def test_browser_files_need_a_hub_tokenizer(trained, tmp_path, monkeypatch, capsys):
    path, _, _ = trained                       # trained with the from-scratch BPE tokenizer
    monkeypatch.chdir(tmp_path)
    publish.main(["model", "--ckpt", path, "--repo", "user/tiny", "--dry-run", "out"])
    assert "left out, the from-scratch BPE tokenizer" in capsys.readouterr().out
    assert not os.path.exists("out/onnx") and "transformers.js" not in open("out/README.md").read()
