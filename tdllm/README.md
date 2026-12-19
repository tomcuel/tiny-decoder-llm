# `tdllm/`: the package

All the code of the project. The notebooks and the commands only call functions from here.

## How the parts fit together

```
            configs/*.yaml
                  │  config.py reads them
                  ▼
  data/  ──────►  train/  ◄──────  model.py, tokenizer.py
  (text →         (sizing, the     (the network, and text ↔ numbers)
  batches)        training loops,
                  checkpoints, logs)
                  │
                  ▼
  eval/  (score the model, look inside it)      use/  (continue a text, chat, web page)
```

The five files at the top level are the foundations every folder uses. Underneath everything, `env.py` chooses the device and precision and knows where files go on Kaggle.

## Reading order

Read the first three to understand what an LLM *is*, then the folders in order: data → train → eval → use.

| # | File or folder | What it holds | Start with |
|---|---|---|---|
| 1 | [`tokenizer.py`](tokenizer.py) | Text ↔ token ids. The from-scratch byte-level BPE tokenizer, and a wrapper around SmolLM2's tokenizer, with the same methods | `BPETokenizer.train`, `encode`, `decode` |
| 2 | [`model.py`](model.py) | The Transformer itself, Llama-style | `GPT.forward`, then `Block`, `Attention`, `SwiGLU`, `RMSNorm`, `apply_rope` |
| 3 | [`config.py`](config.py) | Every setting as a dataclass, read from YAML plus `--set section.key=value` | `ModelConfig`, `TrainConfig`, `load_config` |
| 4 | [`env.py`](env.py) | Device (CUDA, Apple MPS, CPU), precision (fp32, fp16, bf16), file locations, Kaggle save and restore | `setup`, `restore_state` |
| 5 | [`hf_import.py`](hf_import.py), [`hf_export.py`](hf_export.py) | Loads SmolLM2's weights into the project's `GPT` class by renaming them, and checks that both give the same output. The export does the reverse, for `transformers` and the browser | `load_hf_llama`, `parity_check`, `save_hf` |
| 6 | [`data/`](data/README.md) | Text from the internet, and conversations, turned into training batches | `corpus.get_batch` |
| 7 | [`train/`](train/README.md) | Sizing a run, the training loops (pre-training, SFT, distillation), checkpoints, and what to watch during training | `train/pretrain.py: pretrain` |
| 8 | [`eval/`](eval/README.md) | Scores (validation loss, bits per byte, HellaSwag, text quality) and the analysis figures | `eval/lm.py: LMEvaluator` |
| 9 | [`use/`](use/README.md) | Using a trained model: continue a text, chat, a web page, publishing it online | `use/generate.py: stream` |

## What happens during training

`python -m tdllm.train.pretrain --config configs/run/cpu_debug.yaml` goes through:

1. **`config.parse_args`** reads the YAML and the `--set` overrides into a `RunConfig`.
2. **`env.setup`** picks the device and precision.
3. **`data.corpus.prepare_from_config`** gets the tokenizer, then streams FineWeb-Edu into `train.bin` / `val.bin`, unless they're already there.
4. **`train.pretrain.build_model`** creates the `GPT`, and **`checkpoint.resume`** reloads `latest.pt` if the run already started.
5. Then, for every step:
   - **`loop.train_step`** does one optimizer step: forward, loss, backward, clipping. It also adds the distillation loss when a teacher is set.
   - Every `eval_interval` steps: validation loss (**`eval.lm`**), text samples (**`continue_prompts`**), then **`checkpoint.save`** writes `latest.pt`, and `best.pt` when the loss improved.
6. It stops at the last step, or at the time budget, right after a checkpoint. Running the same command again continues.

SFT (`train/sft.py`) has the same structure, with conversations instead of web text.

## Every command

Each command is a module run with `python -m`. Most take `--config` and `--set`, and `--help` lists the rest.

| Command | File |
|---|---|
| `python -m tdllm.data.corpus` | prepare the token files |
| `python -m tdllm.train.sizing` | the sizing report |
| `python -m tdllm.train.pretrain` | pre-train |
| `python -m tdllm.train.sft` | chat fine-tuning |
| `python -m tdllm.eval.evaluate` | compare checkpoints and Hugging Face models |
| `python -m tdllm.use.generate` | continue a text |
| `python -m tdllm.use.chat` | talk to a model |
| `python -m tdllm.use.app` | the web page, on the computer |
| `python -m tdllm.use.publish` | put a model with its training curves on Hugging Face, or the online page on a static Space |

Run them from the repository root: the package isn't installed, and Python finds it because it's in the current folder.
