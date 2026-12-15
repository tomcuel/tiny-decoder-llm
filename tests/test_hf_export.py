import json
import os

import pytest
import torch

from tdllm.hf_export import hf_name, save_hf
from tdllm.hf_import import RENAMES, hf_config_to_model_config, rename_state_dict
from tdllm.model import GPT

from conftest import tiny_model


def test_names_are_the_reverse_of_hf_import():
    model = tiny_model()
    for name in model.state_dict():
        back = hf_name(name)
        for old, new in RENAMES:
            back = back.replace(old, new)
        assert back == name


@pytest.mark.parametrize("tie", [True, False])
def test_round_trip_through_hf_format(tmp_path, tie):
    """Export, then import with hf_import: the same logits, up to the fp16 rounding of the weights."""
    from safetensors.torch import load_file

    model = tiny_model(tie_embeddings=tie, n_kv_heads=1)
    files = save_hf(model, str(tmp_path))
    assert files == ["config.json", "generation_config.json", "model.safetensors"]     # no HF tokenizer
    with open(tmp_path / "config.json") as f:
        cfg = hf_config_to_model_config(json.load(f), context_len=model.cfg.context_len)
    state = load_file(str(tmp_path / "model.safetensors"))
    assert ("lm_head.weight" in state) == (not tie)
    back = GPT(cfg).eval()
    back.load_state_dict(rename_state_dict(state, tie), strict=True)

    x = torch.randint(0, model.cfg.vocab_size, (1, 20))
    ref = model.half().float()(x, all_logits=True)[0]              # the same fp16-rounded weights
    assert torch.allclose(back(x, all_logits=True)[0], ref, atol=1e-4)


def test_transformers_loads_the_export(tmp_path):
    transformers = pytest.importorskip("transformers")
    model = tiny_model()
    save_hf(model, str(tmp_path))
    hf = transformers.AutoModelForCausalLM.from_pretrained(str(tmp_path), dtype=torch.float32).eval()
    x = torch.randint(0, model.cfg.vocab_size, (1, 20))
    with torch.no_grad():
        ref = model.half().float()(x, all_logits=True)[0]
        assert torch.allclose(hf(x).logits, ref, atol=1e-4)
    assert os.path.getsize(tmp_path / "model.safetensors") < 2.2 * sum(p.numel() for p in model.parameters())
