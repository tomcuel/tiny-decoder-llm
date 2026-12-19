# `tdllm/use/`: using a trained model

| File | What it does | Start with |
|---|---|---|
| [`generate.py`](generate.py) | Loads a model from anywhere (`.pt` checkpoint, published Hub repo, SmolLM2) and **continues a text**, token by token with the KV cache. Also a command | `load`, `stream`, `complete` |
| [`chat.py`](chat.py) | The ChatML format, and a chat reply built on the same `stream`. Also a command | `chatml`, `reply` |
| [`app.py`](app.py) | A web page with two tabs, "Continue a text" and "Chat" (Gradio), on the computer. Also a command | `build`, `main` |
| [`web/`](web/) | The same page for a browser: the models run in the visitor's browser with transformers.js, on a free static Space | `worker.js: TdllmSampler` |
| [`publish.py`](publish.py) | Puts a model on the Hugging Face Hub (for tdllm, `transformers` and the browser) with its training curves, and the page on a static Space. A command | `export`, `browser_files`, `stage_space` |

A pre-trained model only continues text: it has never seen a question followed by an answer. A model only chats after SFT (`train/sft.py`).

```bash
python -m tdllm.use.generate --model checkpoints/fineweb_t4/best.pt "The capital of France is"
python -m tdllm.use.chat --model checkpoints/sft_smoltalk/best.pt              # reset, quit
```

The chat command needs a keyboard, so on Kaggle it only works in an interactive session. The web page and publishing: see [Trying the models](../../README.md#5-trying-the-models).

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

`build(complete, chat)` makes the Gradio page, and `main` opens it on the computer (`pip install gradio` first):

```bash
python -m tdllm.use.app --complete tomcuel/tdllm-fineweb-t4 --chat tomcuel/tdllm-sft-smoltalk   # http://127.0.0.1:7860
```

Each tab only appears when it has a model:

- **Continue a text**: a prompt box, the example prompts used during training, and settings for length, temperature and top-k. The text appears as it's generated.
- **Chat**: a chat window that keeps the conversation, with the system prompt, length and temperature in a closed "Settings" panel.

The models are loaded once when the page starts, so each request only generates.

## `publish.py`

- `export` keeps only what generation needs: fp16 weights, model config and tokenizer, without the optimizer state. The file is about 6× smaller than `best.pt`, and it's loaded with `weights_only=True`, so a downloaded file can't run code.
- `copy_logs` adds the run's TensorBoard files (`runs/<run>/`). Hugging Face detects them and shows a live TensorBoard in the model's **Training metrics** tab.
- `model_card` writes the model's page: its size, its loss and, after SFT, the model it was fine-tuned from.
- `browser_files` adds the same weights in Llama format (`hf_export.py`: `config.json`, `model.safetensors`, tokenizer files), so the repo also loads with `transformers`. Then `export_onnx` writes `onnx/model.onnx` for the browser, and `check_onnx` compares it with the original on a chat example (same top token at every position, or nothing is uploaded). It needs `optimum` and SmolLM2's tokenizer; otherwise only the files above go.
- The ONNX weights are stored in fp16 and computed in fp32. A full fp16 model overflows: the chat model's activations reach about 22,700, and RMSNorm squares them past fp16's 65,504. int8 changes 30% of the chat model's top predictions.
- `stage_space` writes the static Space: the three files of `web/`, a `models.json` naming the model repos, and the `README.md` that holds the Space's settings (`sdk: static`, free).

## `web/`

The page of the Space, in plain HTML and JavaScript:

- `index.html` and `app.js`: the two tabs, as in `app.py`, with example prompts, settings and a Stop button. A tab downloads its model the first time it's opened (98 MB and 270 MB), then the browser keeps it.
- `worker.js` runs the models with transformers.js, off the page's main thread. transformers.js only does the KV cache and the loop; the sampling is this repository's (`TdllmSampler`): repetition penalty on the generated tokens only, then temperature, top-k and top-p. At temperature 0, the page writes exactly the text of `use.generate` and `use.chat`.
- It runs on the CPU (WebAssembly): about 40 tokens/s for the pre-trained model and 25–30 for the chat model on a Mac, against 4–6 on WebGPU, whose overhead per step dominates for models this small. `?device=webgpu` in the address compares them.
- Stop ends the worker and starts a new one, since a worker only reads messages between generations. The text so far is kept and the model reloads from the browser's cache in a few seconds.
