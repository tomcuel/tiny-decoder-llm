"""Load a Hugging Face Llama checkpoint (e.g. SmolLM2) into the project's GPT class by renaming keys.

| Hugging Face (Llama)                                           | tdllm GPT                        |
|----------------------------------------------------------------|----------------------------------|
| model.embed_tokens                                             | tok_emb                          |
| model.layers.i.self_attn.{q,k,v,o}_proj                        | blocks.i.attn.{q,k,v,o}_proj     |
| model.layers.i.mlp.{gate,up,down}_proj                         | blocks.i.ffn.w_{gate,up,down}    |
| model.layers.i.input_layernorm / post_attention_layernorm      | blocks.i.attn_norm / ffn_norm    |
| model.norm                                                     | norm                             |
"""
import json

import torch

from .config import ModelConfig
from .model import GPT

RENAMES = [("model.", ""), ("embed_tokens", "tok_emb"), ("layers.", "blocks."),
           ("self_attn.", "attn."), ("mlp.gate_proj", "ffn.w_gate"), ("mlp.up_proj", "ffn.w_up"),
           ("mlp.down_proj", "ffn.w_down"), ("input_layernorm", "attn_norm"),
           ("post_attention_layernorm", "ffn_norm")]


def hf_config_to_model_config(hf, context_len=2048):
    assert hf["model_type"] == "llama", hf["model_type"]
    assert not hf.get("rope_scaling"), "rope scaling not implemented"
    assert not hf.get("attention_bias") and not hf.get("mlp_bias"), "biases not implemented"
    return ModelConfig(
        vocab_size=hf["vocab_size"], context_len=context_len,
        d_model=hf["hidden_size"], n_layers=hf["num_hidden_layers"],
        n_heads=hf["num_attention_heads"], n_kv_heads=hf["num_key_value_heads"],
        ffn_hidden=hf["intermediate_size"], rope_theta=hf.get("rope_theta", 10000.0),
        norm_eps=hf["rms_norm_eps"], tie_embeddings=hf.get("tie_word_embeddings", False),
        dropout=0.0,
    )


def rename_state_dict(hf_state, tie_embeddings):
    state = {}
    for k, v in hf_state.items():
        for old, new in RENAMES:
            k = k.replace(old, new)
        state[k] = v
    if tie_embeddings:
        state["lm_head.weight"] = state["tok_emb.weight"]
    return state


def load_hf_llama(repo, context_len=2048, device="cpu"):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    with open(hf_hub_download(repo, "config.json")) as f:
        cfg = hf_config_to_model_config(json.load(f), context_len)
    state = rename_state_dict(load_file(hf_hub_download(repo, "model.safetensors")), cfg.tie_embeddings)
    model = GPT(cfg)
    model.load_state_dict(state, strict=True)   # strict: every tensor must match a name and a shape
    return model.to(device)


@torch.no_grad()
def parity_check(repo, text="The capital of France is Paris. The capital of Japan is", device="cpu"):
    """Same input -> same logits as Hugging Face's own implementation (needs `transformers`).
    Returns (max |logit diff|, identical argmax)."""
    from transformers import AutoModelForCausalLM

    from .tokenizer import HFTokenizer

    tok = HFTokenizer(repo)
    converted = load_hf_llama(repo, device=device).eval()
    hf_model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float32).to(device).eval()
    x = torch.tensor([tok.encode(text)], device=device)

    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False      # full fp32 for an exact comparison
    try:
        ref = hf_model(x).logits
        out, _ = converted(x, all_logits=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32

    diff = (ref - out).abs().max().item()
    same = torch.equal(ref.argmax(-1), out.argmax(-1))
    print(f"max |logit difference| = {diff:.2e} | same next-token predictions: {same}")
    print("next token:", repr(tok.decode([out[0, -1].argmax().item()])))
    assert diff < 1e-2 and same, "outputs differ: check the weight mapping"
    return diff, same
