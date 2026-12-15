"""ChatML formatting and streaming multi-turn replies (KV cache, top-p, repetition penalty).

python -m tdllm.use.chat --model checkpoints/sft_smoltalk/best.pt
python -m tdllm.use.chat --model HuggingFaceTB/SmolLM2-135M-Instruct
Type 'reset' to start over, 'quit' to stop.
"""
import argparse
import sys

from .generate import load, stream as stream_text

DEFAULT_SYSTEM = "You are a helpful, concise assistant."


def chatml(tok, messages, add_generation_prompt=True):
    ids = []
    newline = tok.encode("\n")
    for m in messages:
        ids += tok.encode(f"<|im_start|>{m['role']}\n") + tok.encode(m["content"]) + [tok.IM_END] + newline
    if add_generation_prompt:
        ids += tok.encode("<|im_start|>assistant\n")
    return ids


def stream_reply(model, tok, messages, max_new_tokens=300, temperature=0.7, top_p=0.9, repetition_penalty=1.1):
    """Yields the assistant's next turn so far after each token; stops on <|im_end|> or EOS."""
    yield from stream_text(model, tok, chatml(tok, messages), max_new_tokens, temperature, None, top_p,
                           repetition_penalty, stop={tok.IM_END, tok.EOS})


def reply(model, tok, messages, max_new_tokens=300, temperature=0.7, top_p=0.9,
          repetition_penalty=1.1, stream=True, out=sys.stdout):
    """The assistant's next turn. Printed word by word to `out` if `stream`."""
    text = shown = ""
    for text in stream_reply(model, tok, messages, max_new_tokens, temperature, top_p, repetition_penalty):
        if stream:
            print(text[len(shown):], end="", file=out, flush=True)
            shown = text
    if stream:
        print(file=out)
    return text


def main(argv=None):
    from ..env import detect_device
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help=".pt checkpoint, published Hub repo, or SmolLM2 repo")
    p.add_argument("--system", default=DEFAULT_SYSTEM)
    p.add_argument("--max-new-tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    args = p.parse_args(argv)

    model, tok = load(args.model, detect_device())
    history = [{"role": "system", "content": args.system}]
    while True:
        try:
            user = input("\nyou> ").strip()
        except EOFError:
            break
        if user.lower() in {"quit", "exit"}:
            break
        if user.lower() == "reset":
            history = history[:1]
            print("(new conversation)")
            continue
        history.append({"role": "user", "content": user})
        print("bot> ", end="")
        history.append({"role": "assistant", "content": reply(
            model, tok, history, args.max_new_tokens, args.temperature, args.top_p, args.repetition_penalty)})


if __name__ == "__main__":
    main()
