"""A web page to try the models: continue a text, or chat.

    pip install gradio      # once, not in requirements.txt
    python -m tdllm.use.app --complete tomcuel/tdllm-fineweb-t4 --chat tomcuel/tdllm-sft-smoltalk

Opens at http://127.0.0.1:7860. A model is a `.pt` checkpoint, a published Hub repo or a SmolLM2 repo.
Online, the same page runs in the browser instead (use/web/, published by `python -m tdllm.use.publish space`).
"""
import argparse

from ..config import SAMPLE_PROMPTS, SAMPLE_QUESTIONS
from .chat import DEFAULT_SYSTEM, stream_reply
from .generate import load, stream

INTRO = """# tiny-decoder-llm
A Llama-style language model trained from scratch ([code on GitHub](https://github.com/tomcuel/tiny-decoder-llm)).
Small models make mistakes and invent facts: this page shows what they learned, not a reliable assistant."""


def _text(content):
    """Gradio message content: a string, or a list of parts."""
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)


def describe(name, model, source):
    return f"**{name}**: `{source}`, {model.num_params() / 1e6:.1f}M parameters, context {model.cfg.context_len} tokens"


def build(complete=None, chat=None, device=None):
    """The Gradio page (not launched). `complete` and `chat` are model sources; at least one is needed."""
    import gradio as gr

    from ..env import detect_device

    assert complete or chat, "give a model to complete, chat, or both"
    device = device or detect_device()
    models = {k: (src, *load(src, device)) for k, src in (("complete", complete), ("chat", chat)) if src}

    def on_complete(prompt, max_new_tokens, temperature, top_k):
        _, model, tok = models["complete"]
        yield prompt
        for text in stream(model, tok, tok.encode(prompt), int(max_new_tokens), temperature, int(top_k) or None,
                           None, 1.1, stop={tok.EOS}):
            yield prompt + text

    def on_chat(message, history, system, max_new_tokens, temperature):
        _, model, tok = models["chat"]
        messages = [{"role": "system", "content": system}]
        messages += [{"role": m["role"], "content": _text(m["content"])} for m in history]
        messages.append({"role": "user", "content": message})
        yield from stream_reply(model, tok, messages, int(max_new_tokens), temperature)

    with gr.Blocks(title="tiny-decoder-llm") as page:
        gr.Markdown(INTRO)
        if "complete" in models:
            with gr.Tab("Continue a text"):
                gr.Markdown(describe("Pre-trained model", models["complete"][1], complete)
                            + ". It writes what could come next, it doesn't answer questions.")
                prompt = gr.Textbox(label="Start of a text", value=SAMPLE_PROMPTS[0], lines=3)
                with gr.Accordion("Settings", open=False), gr.Row():
                    n = gr.Slider(10, 400, value=120, step=10, label="New tokens")
                    t = gr.Slider(0.0, 1.5, value=0.8, step=0.05, label="Temperature (0 = always the likeliest token)")
                    k = gr.Slider(0, 200, value=50, step=5, label="Top-k (0 = off)")
                go = gr.Button("Continue", variant="primary")
                out = gr.Textbox(label="Text", lines=10)
                gr.Examples([[p] for p in SAMPLE_PROMPTS], [prompt])
                go.click(on_complete, [prompt, n, t, k], out)
                prompt.submit(on_complete, [prompt, n, t, k], out)
        if "chat" in models:
            with gr.Tab("Chat"):
                gr.Markdown(describe("Chat model", models["chat"][1], chat)
                            + ". Try: " + " · ".join(f"*{q}*" for q in SAMPLE_QUESTIONS))
                gr.ChatInterface(
                    on_chat,
                    additional_inputs=[gr.Textbox(DEFAULT_SYSTEM, label="System prompt", render=False),
                                       gr.Slider(10, 500, value=200, step=10, label="Max new tokens", render=False),
                                       gr.Slider(0.0, 1.5, value=0.7, step=0.05, label="Temperature", render=False)],
                    additional_inputs_accordion=gr.Accordion("Settings", open=False, render=False),
                )
    return page


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--complete", help="model for the 'Continue a text' tab")
    p.add_argument("--chat", help="model for the 'Chat' tab")
    p.add_argument("--device", help="cpu, cuda or mps (default: the best available)")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="also a temporary public gradio.live link, while this runs")
    args = p.parse_args(argv)
    if not (args.complete or args.chat):
        p.error("give a model to --complete, --chat, or both")
    build(args.complete, args.chat, args.device).launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
