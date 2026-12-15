# `configs/`: run settings

A **run config** describes one training run. Its `model:` line points to a **model config**, which gives the network's shape.

## Model configs (`model/`)

| File | Size | Shape |
|---|---|---|
| [`llama_tiny.yaml`](model/llama_tiny.yaml) | ~1M parameters | 128 wide, 4 layers, 128-token context. For quick checks and the tests |
| [`llama_t4.yaml`](model/llama_t4.yaml) | 49M parameters | 512 wide, 8 layers, 1,024-token context. Fits a 16 GB Kaggle GPU |

`vocab_size: 0` means "take it from the tokenizer".

## Run configs (`run/`)

| File | Trains | Where |
|---|---|---|
| [`cpu_debug.yaml`](run/cpu_debug.yaml) | `llama_tiny` on 2M tokens with the 512-token from-scratch BPE tokenizer, 50 steps | any device, under 2 minutes |
| [`fineweb_t4.yaml`](run/fineweb_t4.yaml) | `llama_t4` on 500M tokens with SmolLM2's tokenizer | Kaggle T4 |
| [`fineweb_t4_distill.yaml`](run/fineweb_t4_distill.yaml) | the same, with SmolLM2-135M as teacher | Kaggle T4 |
| [`sft_smoltalk.yaml`](run/sft_smoltalk.yaml) | SmolLM2-135M → chat assistant on 50,000 conversations | Kaggle T4 |
| [`sft_smoltalk_distill.yaml`](run/sft_smoltalk_distill.yaml) | the same, with SmolLM2-360M-Instruct as teacher | Kaggle T4 |

## Sections

A run config has up to five sections. Anything left out keeps its default from [`../tdllm/config.py`](../tdllm/config.py), which also documents every key.

| Section | Settings | Used by |
|---|---|---|
| `model` | shape of the network | pre-training |
| `data` | corpus, tokenizer, how many tokens to prepare | pre-training, and SFT's forgetting check |
| `train` | batch size, learning rate, steps, evaluation, sample prompts, run name | pre-training |
| `sft` | base model, conversations, learning rate, sample questions, run name | SFT |
| `distill` | teacher, `alpha`, `tau` | both, when `teacher` is set |

## Changing a setting without editing the file

```bash
python -m tdllm.train.pretrain --config configs/run/cpu_debug.yaml --set train.max_steps=200 --set train.run_name=longer
```

A change to the model or data needs a new `run_name`. Otherwise the run resumes from the old checkpoint, or refuses because the shapes differ.
