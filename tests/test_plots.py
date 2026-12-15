import math
import os

import numpy as np
import pytest
import torch
from conftest import fake_corpus, tiny_model, tiny_run_config

from tdllm.eval import plots
from tdllm.tokenizer import BPETokenizer
from tdllm.train.pretrain import pretrain

TEXT = "the plant cell water light energy heat"


@pytest.fixture(scope="module")
def tok():
    return BPETokenizer().train(fake_corpus(), 300, verbose=False)


@pytest.fixture(autouse=True)
def no_window():
    import matplotlib
    matplotlib.use("Agg")


def test_attention_maps_reproduce_the_model(tok):
    """weights @ values must give exactly what the fused kernel computes, GQA included."""
    m = tiny_model()
    tokens, w = plots.attention_maps(m, tok, TEXT)
    T = len(tokens)
    assert w.shape == (2, 4, T, T)
    assert torch.allclose(w.sum(-1), torch.ones(2, 4, T), atol=1e-5) and w.triu(1).abs().max() == 0

    attn, seen = m.blocks[1].attn, {}
    hook = attn.register_forward_hook(lambda mod, args, out: seen.update(x=args[0], out=out))
    m(torch.tensor([[tok.EOS] + tok.encode(TEXT)]))
    hook.remove()
    v = attn.v_proj(seen["x"]).view(1, T, 2, attn.head_dim).transpose(1, 2).repeat_interleave(2, dim=1)
    y = attn.o_proj((w[1][None] @ v).transpose(1, 2).reshape(1, T, -1))
    assert torch.allclose(y, seen["out"], atol=1e-5)
    assert not m.blocks[0].attn._forward_pre_hooks, "hooks must be removed"


def test_head_scores():
    previous = torch.zeros(1, 1, 5, 5)
    previous[0, 0, 0, 0] = 1
    previous[0, 0, torch.arange(1, 5), torch.arange(4)] = 1        # every token looks at the one before
    s = plots.head_scores(previous)
    assert s["previous token"][0, 0] == 1 and s["itself"][0, 0] == 0
    assert s["first token"][0, 0] == 0.25                          # the 2nd token's previous is the first


def test_logit_lens_last_layer_is_the_model(tok):
    m = tiny_model()
    tokens, guess, prob = plots.logit_lens(m, tok, TEXT)
    p = m(torch.tensor([[tok.EOS] + tok.encode(TEXT)]), all_logits=True)[0][0].softmax(-1).max(-1)
    assert len(guess) == 2 and prob.shape == (2, len(tokens))
    assert np.allclose(prob[-1], p.values.detach().numpy(), atol=1e-5)
    assert guess[-1] == [tok.decode([i]) for i in p.indices.tolist()]


def test_surprise_matches_the_loss(tok):
    m = tiny_model()
    ids = torch.tensor([[tok.EOS] + tok.encode(TEXT)])
    loss = m(ids[:, :-1], ids[:, 1:])[1].item()
    rows = plots.token_surprise(m, tok, TEXT)
    assert "".join(t for t, _, _ in rows) == TEXT
    assert np.mean([b for _, b, _ in rows]) * math.log(2) == pytest.approx(loss, abs=1e-4)
    assert plots.text_bits_per_byte(m, tok, TEXT) == pytest.approx(loss * len(rows) / math.log(2) / len(TEXT), abs=1e-4)
    page = plots.surprise_html([("<b>", 3.0, [("\"", 0.5)]), ("\n", 20.0, [("a", 0.1)])], "a & b")
    assert "&lt;b&gt;" in page and "<b>a &amp; b</b>" in page and "20.0 bits" in page


def test_text_bits_per_byte_counts_every_token_once(tok):
    """A text longer than the context is split into windows without losing or repeating a token."""
    class Uniform(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w, self.cfg = torch.nn.Parameter(torch.zeros(1)), tiny_model().cfg

        def forward(self, idx, all_logits=True):
            return torch.zeros(*idx.shape, tok.vocab_size), None
    text = fake_corpus(30)
    expected = len(tok.encode(text)) * math.log2(tok.vocab_size) / len(text.encode("utf-8"))
    assert plots.text_bits_per_byte(Uniform(), tok, text) == pytest.approx(expected, rel=1e-4)


def test_predictions_and_calibration():
    m = tiny_model()
    data = np.random.default_rng(0).integers(0, 300, 1000).astype(np.uint16)
    p = plots.predictions(m, data, n_windows=5)
    assert p["loss"].shape == p["confidence"].shape == p["correct"].shape == (5, 32)
    x, y = torch.from_numpy(data[:160].astype(np.int64)).view(5, 32), torch.from_numpy(data[1:161].astype(np.int64)).view(5, 32)
    assert p["loss"].mean() == pytest.approx(m(x, y)[1].item(), abs=1e-4)
    bins = plots.loss_by_position(p["loss"])
    assert [b[:2] for b in bins] == [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32)]

    conf = np.full(1000, 0.75)
    assert plots.calibration(conf, np.arange(1000) % 4 != 0)[1] == pytest.approx(0)            # right 75% of the time
    assert plots.calibration(conf, np.arange(1000) % 2 == 0)[1] == pytest.approx(0.25)         # right 50%: overconfident


def test_load_run_and_every_figure(tok, corpus_dir, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pretrain(tiny_run_config(corpus_dir, "a", max_steps=4, eval_interval=2, run_name="a"), quiet=True)
    cfg = tiny_run_config(corpus_dir, "b", max_steps=4, eval_interval=2, run_name="b")
    cfg.distill.teacher = "a/best.pt"
    pretrain(cfg, quiet=True)
    runs = {"plain": plots.load_run("a/latest.pt"), "distilled": plots.load_run("b/latest.pt")}
    assert runs["plain"]["tokens_per_step"] == 4 * 32
    ratio = runs["distilled"]["flops_per_token"] / runs["plain"]["flops_per_token"]
    assert ratio == pytest.approx(4 / 3)                     # a teacher of the same size adds one forward pass

    m = tiny_model()
    tokens, w = plots.attention_maps(m, tok, TEXT + " $x$")
    p = {"one": plots.predictions(m, np.arange(200) % 300, 4), "two": plots.predictions(m, np.arange(200) % 300, 4)}
    sft = {"history": {"sft/val_loss": [(0, 2.0), (5, 1.5), (10, 1.0)]}}
    m2 = tiny_model()
    with torch.no_grad():
        m2.blocks[1].ffn.w_up.weight.mul_(1.5)
    for name, fig in {
        "runs": lambda **k: plots.plot_runs(runs, **k),
        "sft": lambda **k: plots.plot_runs({"sft": sft}, "sft/val_loss", **k),
        "sft_ref": lambda **k: plots.plot_runs({"sft": sft}, "sft/val_loss", skip_first=False, references={"official": 0.9}, **k),
        "attention": lambda **k: plots.plot_attention(tokens, w, layer=0, **k),
        "heads": lambda **k: plots.plot_head_summary(w, **k),
        "lens": lambda **k: plots.plot_logit_lens(*plots.logit_lens(m, tok, TEXT + " $x$"), **k),
        "position": lambda **k: plots.plot_loss_by_position(p, **k),
        "calibration": lambda **k: plots.plot_calibration(p, **k),
        "tokenizers": lambda **k: plots.plot_tokenizers({"a": {"x": 1.0, "y": 2000}, "b": {"x": 2.0, "y": 1}}, **k),
        "weights": lambda **k: plots.plot_weight_change({"tuned": plots.weight_change(m, m2)}, **k),
        "tradeoff": lambda **k: plots.plot_tradeoff({"base": (1.2, 2.0), "SFT": (1.3, 1.1)}, base="base", **k),
        "tradeoff_bases": lambda **k: plots.plot_tradeoff({"a": (1.2, 2.0), "a+SFT": (1.3, 1.1), "b": (1.5, 2.5),
                                                            "b+SFT": (1.6, 1.8)}, base={"a+SFT": "a", "b+SFT": "b"}, **k),
        "frequency": lambda **k: plots.plot_loss_by_frequency(p, plots.frequency_groups(np.arange(200) % 300, 300), **k),
    }.items():
        fig(path=f"figs/{name}.png", show=False)
        assert os.path.getsize(f"figs/{name}.png") > 5000, name


def test_weight_change_finds_the_changed_matrix():
    base, tuned = tiny_model(), tiny_model()
    with torch.no_grad():
        tuned.blocks[1].attn.v_proj.weight.mul_(1.1)
    c = plots.weight_change(base, tuned)
    assert c["layers"].shape == (2, len(plots.MATRICES))
    col = [label for _, label in plots.MATRICES].index("value")
    assert c["layers"][1, col] == pytest.approx(0.1, rel=1e-4)
    assert c["layers"].sum() == pytest.approx(0.1, rel=1e-4) and c["other"]["embedding"] == 0


def test_chat_bits_per_byte_counts_only_the_replies(tok):
    class Uniform(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w, self.cfg = torch.nn.Parameter(torch.zeros(1)), tiny_model().cfg

        def forward(self, idx, all_logits=True):
            return torch.zeros(*idx.shape, tok.vocab_size), None
    chat = [[{"role": "user", "content": "the plant"}, {"role": "assistant", "content": "water light"}]]
    reply_ids = tok.encode("water light") + [tok.IM_END]
    expected = len(reply_ids) * math.log2(tok.vocab_size) / len(tok.decode(reply_ids).encode("utf-8"))
    assert plots.chat_bits_per_byte(Uniform(), tok, chat) == pytest.approx(expected, rel=1e-4)


def test_frequency_groups_and_agreement():
    data = np.array([0] * 50 + [1] * 30 + [2] * 15 + list(range(3, 23)))
    groups = plots.frequency_groups(data, 30, edges=(1, 3))
    assert [label for label, _ in groups] == ["top 1", "2–3", "4+"]
    assert groups[0][1] == {0} and groups[1][1] == {1, 2} and len(groups[2][1]) == 20
    preds = {"target": np.array([[0, 1, 5]]), "loss": np.array([[1.0, 2.0, 6.0]])}
    assert plots.loss_by_frequency(preds, groups) == [("top 1", 1.0, pytest.approx(1 / 3)), ("2–3", 2.0, pytest.approx(1 / 3)),
                                                      ("4+", 6.0, pytest.approx(1 / 3))]
    assert plots.agreement({"guess": np.array([1, 2, 3, 4])}, {"guess": np.array([1, 2, 0, 0])}) == 0.5
