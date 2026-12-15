import math

import pytest
import torch

from tdllm.model import KVCache, sample_next
from tdllm.train.sizing import flops_per_token, measure_flops, param_breakdown

from conftest import tiny_model


def test_initial_loss_is_ln_vocab():
    m = tiny_model()
    x, y = torch.randint(0, m.cfg.vocab_size, (2, 4, 32))   # targets independent of inputs (tied embeddings)
    _, loss = m(x, y)
    assert abs(loss.item() - math.log(m.cfg.vocab_size)) < 0.5


def test_causality():
    m = tiny_model()
    x = torch.randint(0, m.cfg.vocab_size, (2, 16))
    x2 = x.clone()
    x2[:, 10] = (x2[:, 10] + 1) % m.cfg.vocab_size
    with torch.no_grad():
        l1, _ = m(x, x)
        l2, _ = m(x2, x2)
    assert torch.allclose(l1[:, :10], l2[:, :10], atol=1e-5)
    assert not torch.allclose(l1[:, 10:], l2[:, 10:], atol=1e-5)


def test_kv_cache_token_by_token():
    m = tiny_model()
    x = torch.randint(0, m.cfg.vocab_size, (1, 16))
    with torch.no_grad():
        full, _ = m(x, all_logits=True)
        caches = [KVCache() for _ in m.blocks]
        steps = torch.cat([m(x[:, t : t + 1], kv_caches=caches)[0] for t in range(16)], dim=1)
    assert torch.allclose(full, steps, atol=1e-3)


def test_kv_cache_chunked_prefill():
    m = tiny_model()
    x = torch.randint(0, m.cfg.vocab_size, (1, 20))
    with torch.no_grad():
        full, _ = m(x, all_logits=True)
        caches = [KVCache() for _ in m.blocks]
        a, _ = m(x[:, :8], kv_caches=caches, all_logits=True)      # prefill
        b, _ = m(x[:, 8:15], kv_caches=caches, all_logits=True)    # chunk on top of the cache
        c, _ = m(x[:, 15:], kv_caches=caches, all_logits=True)
    assert torch.allclose(full, torch.cat([a, b, c], dim=1), atol=1e-3)


def test_forward_returns_last_logits_only():
    m = tiny_model()
    x = torch.randint(0, m.cfg.vocab_size, (2, 10))
    logits, loss = m(x)
    assert logits.shape == (2, 1, m.cfg.vocab_size) and loss is None
    logits, _ = m(x, all_logits=True)
    assert logits.shape == (2, 10, m.cfg.vocab_size)


def test_loss_ignores_minus_100():
    m = tiny_model()
    x = torch.randint(0, m.cfg.vocab_size, (1, 10))
    y = x.clone()
    y[:, :5] = -100
    logits, loss = m(x, y)
    ref = torch.nn.functional.cross_entropy(logits[0, 5:].float(), y[0, 5:])
    assert torch.allclose(loss, ref)


@pytest.mark.parametrize("prompt_len,new", [(5, 12), (20, 30)])   # the second one slides the window
def test_generate_cache_matches_no_cache(prompt_len, new):
    m = tiny_model()
    idx = torch.randint(0, m.cfg.vocab_size, (1, prompt_len))
    a = m.generate(idx, new, temperature=0.0, use_cache=True)
    b = m.generate(idx, new, temperature=0.0, use_cache=False)
    assert a.shape == (1, prompt_len + new)
    assert torch.equal(a, b)


def test_generate_stops_on_stop_id():
    m = tiny_model()
    idx = torch.randint(0, m.cfg.vocab_size, (1, 4))
    first = m.generate(idx, 1, temperature=0.0)[0, -1].item()
    out = m.generate(idx, 10, temperature=0.0, stop_ids={first})
    assert out.shape[1] == 5


def test_sample_next():
    logits = torch.tensor([[0.0, 5.0, 1.0, -2.0]])
    assert sample_next(logits, 0).item() == 1
    torch.manual_seed(0)
    assert all(sample_next(logits, 1.0, top_k=1).item() == 1 for _ in range(20))
    assert all(sample_next(logits, 1.0, top_p=0.5).item() == 1 for _ in range(20))
    ids = {sample_next(logits, 1.0, top_k=2).item() for _ in range(200)}
    assert ids <= {1, 2}


@pytest.mark.parametrize("tie", [True, False])
def test_param_breakdown_matches_num_params(tie):
    m = tiny_model(tie_embeddings=tie)
    assert sum(param_breakdown(m.cfg).values()) == m.num_params()


def test_param_breakdown_hf_sized_ffn():
    m = tiny_model(ffn_hidden=96)
    assert sum(param_breakdown(m.cfg).values()) == m.num_params()


def test_flops_formula_close_to_measured():
    m = tiny_model(d_model=128, vocab_size=512)
    m.train()
    x = torch.randint(0, 512, (2, 32))
    measured = measure_flops(m, x, x)
    # the formula also counts attention over the full context; FlopCounterMode skips SDPA on CPU
    assert 0.7 < measured / flops_per_token(m.cfg) < 1.1


def test_llama_structure():
    m = tiny_model()
    assert not any(n.endswith(".bias") for n, _ in m.named_parameters())   # no biases anywhere
    assert m.blocks[0].attn.k_proj.out_features == m.cfg.n_kv_heads * m.cfg.head_dim   # GQA
    assert m.rope_cos.shape == (m.cfg.context_len, m.cfg.head_dim)


def test_residual_init_scaled():
    m = tiny_model(n_layers=8, d_model=256)
    std = m.blocks[0].attn.o_proj.weight.std().item()
    assert abs(std - 0.02 / math.sqrt(16)) < 0.002


def test_optimizer_groups():
    m = tiny_model()
    opt = m.configure_optimizer(1e-3, 0.1)
    decay, no_decay = opt.param_groups
    assert all(p.dim() >= 2 for p in decay["params"]) and decay["weight_decay"] == 0.1
    assert all(p.dim() < 2 for p in no_decay["params"]) and no_decay["weight_decay"] == 0.0
