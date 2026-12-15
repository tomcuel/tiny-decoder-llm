# `tdllm/use/`: using a trained model

| File | What it does | Start with |
|---|---|---|
| [`generate.py`](generate.py) | Loads a model from anywhere (`.pt` checkpoint, published Hub repo, SmolLM2) and **continues a text**, token by token with the KV cache. Also a command | `load`, `stream`, `complete` |
| [`chat.py`](chat.py) | The ChatML format, and a chat reply built on the same `stream`. Also a command | `chatml`, `reply` |
| [`app.py`](app.py) | A web page with two tabs, "Continue a text" and "Chat" (Gradio). Also a command | `build` |
| [`publish.py`](publish.py) | Puts a model on the Hugging Face Hub, and the web page on a free Space | `export`, `stage_space` |

A pre-trained model only continues text: it has never seen a question followed by an answer. A model only chats after SFT (`train/sft.py`).

```bash
python -m tdllm.use.generate --model checkpoints/fineweb_t4/best.pt "The capital of France is"
python -m tdllm.use.chat --model checkpoints/sft_smoltalk/best.pt              # reset, quit
python -m tdllm.use.app --complete checkpoints/fineweb_t4/best.pt --chat checkpoints/sft_smoltalk/best.pt
```

The chat command needs a keyboard, so on Kaggle it only works in an interactive session. The web page and the online Space: see [Trying the models](../../README.md#trying-the-models).

## `generate.py`

| Function | What it does |
|---|---|
| `load` | `(model, tokenizer)` from a `.pt` checkpoint, a repo published by `publish.py` (it has a `model.pt`), or a Hugging Face Llama repo |
| `stream` | Generates after some token ids and yields the text so far after each token. Sampling: temperature, top-k, top-p, and a repetition penalty that small models need to avoid loops |
| `complete` | The whole continuation of a prompt at once. Also used for the text samples during pre-training |

## `chat.py`

A chat model reads a conversation written in the **ChatML** format, the same one it was fine-tuned on (`data/conversations.py`):

```
<|im_start|>system
You are a helpful, concise assistant.<|im_end|>
<|im_start|>user
What is water?<|im_end|>
<|im_start|>assistant
```

| Function | What it does |
|---|---|
| `chatml` | The conversation as token ids, ending with the start of the assistant's turn so the model writes the reply |
| `stream_reply` | `stream` on that, stopping at `<\|im_end\|>`: the reply so far after each token |
| `reply` | The whole reply, printed word by word. Used by the chat command, and for the sample questions during SFT |

The default sampling is a little more careful than for continuing a text: temperature 0.7, top-p 0.9, repetition penalty 1.1.

## `app.py`

`build(complete, chat)` makes the Gradio page and `main` launches it. Each tab only appears when it has a model:

- **Continue a text**: a prompt box, the example prompts used during training, and settings for length, temperature and top-k. The text appears as it's generated.
- **Chat**: a chat window that keeps the conversation, with the system prompt, length and temperature in a closed "Settings" panel.

The models are loaded once when the page starts, so each request only generates. `--share` gives a temporary public link from any machine; for a permanent one, see `publish.py`.

## `publish.py`

- `export` keeps only what generation needs: fp16 weights, model config and tokenizer, without the optimizer state. The file is about 6× smaller than `best.pt`, and it's loaded with `weights_only=True`, so a downloaded file can't run code.
- `stage_space` writes the Space: a copy of `tdllm/`, a two-line `app.py` naming the model repos, `requirements.txt` (CPU PyTorch) and the `README.md` that holds the Space's settings.
