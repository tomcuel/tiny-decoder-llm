"""Save the project's GPT in Hugging Face Llama format: the reverse of hf_import.py.

| tdllm GPT                        | Hugging Face (Llama)                                           |
|----------------------------------|----------------------------------------------------------------|
| tok_emb                          | model.embed_tokens                                             |
| blocks.i.attn.{q,k,v,o}_proj     | model.layers.i.self_attn.{q,k,v,o}_proj                        |
| blocks.i.ffn.w_{gate,up,down}    | model.layers.i.mlp.{gate,up,down}_proj                         |
| blocks.i.attn_norm / ffn_norm    | model.layers.i.input_layernorm / post_attention_layernorm      |
| norm                             | model.norm                                                     |

The GPT is exactly a Llama (RMSNorm, RoPE, SwiGLU, grouped-query attention, no biases), so only the names
change. The folder then loads with `transformers` (AutoModelForCausalLM), and converts to ONNX for the browser.
"""
import json
import os
import re
import shutil

import torch

RENAMES = [(r"^tok_emb\.", "model.embed_tokens."),
           (r"^blocks\.(\d+)\.attn_norm\.", r"model.layers.\1.input_layernorm."),
           (r"^blocks\.(\d+)\.ffn_norm\.", r"model.layers.\1.post_attention_layernorm."),
           (r"^blocks\.(\d+)\.attn\.", r"model.layers.\1.self_attn."),
           (r"^blocks\.(\d+)\.ffn\.w_gate\.", r"model.layers.\1.mlp.gate_proj."),
           (r"^blocks\.(\d+)\.ffn\.w_up\.", r"model.layers.\1.mlp.up_proj."),
           (r"^blocks\.(\d+)\.ffn\.w_down\.", r"model.layers.\1.mlp.down_proj."),
           (r"^norm\.", "model.norm.")]
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]


def hf_name(name):
    for pattern, new in RENAMES:
        if re.match(pattern, name):
            return re.sub(pattern, new, name)
    return name                                   # lm_head.weight


def hf_state_dict(model, dtype=torch.float16):
    """The weights under Hugging Face names. A tied lm_head is left out: transformers rebuilds it."""
    state = {hf_name(k): v.detach().to(dtype).contiguous() for k, v in model.state_dict().items()}
    if model.cfg.tie_embeddings:
        state.pop("lm_head.weight")
    return state


def hf_config(cfg, special=None, dtype="float16"):
    """config.json of a LlamaForCausalLM. `special`: {"eos": id, "im_end": id} when the tokenizer has them."""
    eos = special.get("eos") if special else None
    stops = [t for t in (special or {}).values() if t is not None] or None
    return {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "vocab_size": cfg.vocab_size, "hidden_size": cfg.d_model, "intermediate_size": cfg.hidden_dim,
        "num_hidden_layers": cfg.n_layers, "num_attention_heads": cfg.n_heads,
        "num_key_value_heads": cfg.n_kv_heads, "head_dim": cfg.head_dim,
        "max_position_embeddings": cfg.context_len, "rope_theta": float(cfg.rope_theta), "rope_scaling": None,
        "rms_norm_eps": cfg.norm_eps, "hidden_act": "silu", "tie_word_embeddings": cfg.tie_embeddings,
        "attention_bias": False, "mlp_bias": False, "torch_dtype": dtype,
        "bos_token_id": eos, "eos_token_id": stops, "pad_token_id": eos,
    }


def save_hf(model, out, tok=None):
    """config.json, generation_config.json, model.safetensors (fp16), and the tokenizer files when the
    tokenizer comes from a Hugging Face repo (SmolLM2's). Returns the list of files written."""
    from safetensors.torch import save_file

    os.makedirs(out, exist_ok=True)
    save_file(hf_state_dict(model), os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    special = {"eos": tok.EOS, "im_end": tok.IM_END} if tok is not None else None
    config = hf_config(model.cfg, special)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(out, "generation_config.json"), "w") as f:
        json.dump({k: config[k] for k in ("bos_token_id", "eos_token_id", "pad_token_id")}, f, indent=2)
    written = ["config.json", "generation_config.json", "model.safetensors"]
    if getattr(tok, "repo", None):
        from huggingface_hub import hf_hub_download
        for name in TOKENIZER_FILES:
            shutil.copy(hf_hub_download(tok.repo, name), os.path.join(out, name))
        written += TOKENIZER_FILES
    return written
