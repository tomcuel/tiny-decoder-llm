"""Loading a trained model from anywhere, and continuing a text with it.

python -m tdllm.use.generate --model checkpoints/fineweb_t4/best.pt "The capital of France is"
python -m tdllm.use.generate --model <user>/tdllm-fineweb-t4          (no prompt: asks for one, again and again)

--model is a .pt checkpoint, a Hub repo published with `python -m tdllm.use.publish`, or a SmolLM2 repo.
"""
import argparse
import os

import torch

from ..config import ModelConfig
from ..model import GPT, KVCache, sample_next
from ..tokenizer import HFTokenizer, load_tokenizer
from ..train import checkpoint

PUBLISHED_FILE = "model.pt"   # what `use.publish` uploads: weights, model config and tokenizer, nothing else


def load_exported(path, device="cpu"):
    """A file written by `use.publish.export`. weights_only: a downloaded file can't run code when loaded."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(ModelConfig(**d["model_config"]))
    model.load_state_dict(d["model"])          # fp16 on disk, copied into the fp32 model
    return model.to(device).eval(), load_tokenizer(d["tokenizer"])


def load(source, device="cpu", context_len=2048):
    """(model, tokenizer) from a .pt checkpoint, a published Hub repo, or a Hugging Face Llama repo (SmolLM2)."""
    if source.endswith(".pt") or os.path.exists(source):
        model, tok, _ = checkpoint.load_model(source, device)
        assert tok is not None, f"{source} has no tokenizer"
        return model.eval(), tok
    from huggingface_hub import file_exists, hf_hub_download
    if file_exists(source, PUBLISHED_FILE):
        return load_exported(hf_hub_download(source, PUBLISHED_FILE), device)
    from ..hf_import import load_hf_llama
    return load_hf_llama(source, context_len=context_len, device=device).eval(), HFTokenizer(source)


@torch.no_grad()
def stream(model, tok, ids, max_new_tokens=200, temperature=0.8, top_k=None, top_p=None,
           repetition_penalty=1.0, stop=()):
    """Generates after the token ids `ids`, yielding the new text so far after each token (KV cache).

    Stops at a token in `stop`, after max_new_tokens, or at the end of the context.
    """
    model.eval()
    device = next(model.parameters()).device
    max_len = model.cfg.context_len
    max_new_tokens = min(max_new_tokens, max_len - 1)
    x = torch.tensor([ids[-(max_len - max_new_tokens):]], device=device)
    caches = [KVCache() for _ in model.blocks]
    logits, _ = model(x, kv_caches=caches)
    generated, text = [], ""

    for _ in range(max_new_tokens):
        next_logits = logits[:, -1, :].float()
        if repetition_penalty != 1.0 and generated:
            # small models easily fall into loops: lower the logits of tokens already generated
            prev = torch.tensor(sorted(set(generated)), device=device)
            vals = next_logits[0, prev]
            next_logits[0, prev] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
        next_id = sample_next(next_logits, temperature, top_k, top_p)
        t = next_id.item()
        if t in stop:
            break
        generated.append(t)
        new = tok.decode(generated)
        if not new.endswith("�"):   # hold back a multi-byte character split across tokens
            text = new
            yield text
        if caches[0].length >= max_len:
            break
        logits, _ = model(next_id, kv_caches=caches)
    final = tok.decode(generated)
    if final != text:
        yield final


def complete(model, tok, prompt, max_new_tokens=60, temperature=0.8, top_k=50, top_p=None, repetition_penalty=1.0):
    """The continuation of `prompt` (without the prompt), stopping at the end-of-document token."""
    text = ""
    for text in stream(model, tok, tok.encode(prompt), max_new_tokens, temperature, top_k, top_p,
                       repetition_penalty, stop={tok.EOS}):
        pass
    return text


def main(argv=None):
    from ..env import detect_device
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prompt", nargs="?", help="start of the text; without it, prompts are asked for")
    p.add_argument("--model", required=True, help=".pt checkpoint, published Hub repo, or SmolLM2 repo")
    p.add_argument("--max-new-tokens", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    args = p.parse_args(argv)

    model, tok = load(args.model, detect_device())
    prompts = [args.prompt] if args.prompt else iter(lambda: input("\nprompt> ").strip(), "quit")
    for prompt in prompts:
        print(prompt, end="", flush=True)
        shown = ""
        for text in stream(model, tok, tok.encode(prompt), args.max_new_tokens, args.temperature, args.top_k,
                           None, args.repetition_penalty, stop={tok.EOS}):
            print(text[len(shown):], end="", flush=True)
            shown = text
        print()


if __name__ == "__main__":
    main()
