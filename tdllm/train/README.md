# `tdllm/train/`: training a model

| File | Role | Read it for |
|---|---|---|
| [`sizing.py`](sizing.py) | Before training: parameters, compute, memory, data, time. Also a command | what a run will cost |
| [`loop.py`](loop.py) | The step both loops share: one optimizer update | the mechanics of one step |
| [`pretrain.py`](pretrain.py) | Pre-training: learns to predict the next token of web text | the main loop |
| [`sft.py`](sft.py) | Chat fine-tuning of an already pre-trained model | the second stage |
| [`checkpoint.py`](checkpoint.py) | Saving and resuming | how a run survives a Kaggle session ending |
| [`monitor.py`](monitor.py) | During training: logs, the dashboard figure, the table of text samples | what to watch |
| [`distill.py`](distill.py) | The optional teacher | distillation, see [`DISTILLATION.md`](../../DISTILLATION.md) |

Read `sizing.py` first (what a run costs), then `loop.py` (short), then `pretrain.py`, then `sft.py` and the others.

## `sizing.py`: before training

```bash
python -m tdllm.train.sizing --config configs/run/fineweb_t4.yaml [--measure]
```

| Question | Formula | Function |
|---|---|---|
| How many parameters? | $\approx 12 \, L \, d^2 + V d$ | `param_breakdown` |
| Compute per token? | $\approx 6N$ FLOPs, plus attention $12 \, L \, d \, T$ | `flops_per_token` |
| How much data? | Chinchilla: $\approx 20N$ tokens | `chinchilla_tokens` |
| Fits in GPU memory? | $\approx 16$ bytes $\cdot N$: weights, gradients, two Adam states | `static_memory_bytes` |
| How efficient? | MFU $=$ FLOPs per token $\times$ tokens/s $\div$ peak FLOPs | `mfu` |

$L$ is the number of layers, $d$ the width, $V$ the vocabulary, $T$ the context and $N$ the number of parameters.

`sizing_report` puts it all in one report, with the training time at 30% MFU on a T4 and, with a teacher, the cost of distillation. `--measure` also runs the model:

| Function | What it does |
|---|---|
| `measure_flops` | Counts the FLOPs of a real forward and backward pass, to check the formula |
| `find_max_batch` | The largest batch that fits in memory |
| `benchmark` | Tokens per second for fp32, mixed precision, `torch.compile` and a bigger batch (`default_variants`) |
| `profile_table` | Where the time goes, operation by operation |

## `loop.py`: one training step

| Function | What it does |
|---|---|
| `get_lr` | The learning rate at a given step: rises linearly during warmup, then decreases along a cosine curve |
| `train_step` | One optimizer step. For each micro-batch: forward under mixed precision, loss divided by the number of micro-batches, backward. Then gradient clipping and the update. This is **gradient accumulation**: several small batches act as one big batch that wouldn't fit in memory |
| `make_scaler` | Loss scaling, needed for fp16 on the T4, so small gradients don't round to zero |
| `layer_groups`, `snapshot`, `update_ratios` | Measure how much each layer's weights change per step, a health check shown on the dashboard |

## `pretrain.py`

`pretrain(cfg)` follows the outline in [`../README.md`](../README.md#what-happens-during-training). The parts worth reading closely:

- **Evaluation and checkpoint**, every `eval_interval` steps:
  - validation loss, training loss on the same number of tokens, and optionally HellaSwag;
  - text samples from fixed prompts (`continue_prompts`);
  - `latest.pt` always, and `best.pt` when the validation loss improved.
- **Logging**, every `log_interval` steps: loss, learning rate, gradient norm, tokens per second, MFU (share of the GPU's peak speed actually used), and update ratios.
- **Stopping:** at the last step, or at the time budget (`train.max_hours`), always right after a checkpoint.

## `sft.py`

`sft(cfg)` fine-tunes `sft.base`, either a checkpoint of this project or a Hugging Face model, on smol-smoltalk:

- **Before training**, it measures the validation loss on test conversations, answers the sample questions, and optionally runs HellaSwag.
- **During training**, it works in epochs, with batches grouped by length (`data/conversations.py`).
- **After training**, it measures again. It also checks **forgetting**, as the loss on pre-training text before and after, and can compare with an official instruct model (`sft.compare_repo`).

`load_base` loads the base model through `use/generate.py: load`: a `.pt` checkpoint, a published repo or a Hugging Face Llama repo.

## `checkpoint.py`

| Function | What it does |
|---|---|
| `save` | Writes everything needed to continue exactly: weights, optimizer, step, metric history, config, random-number state, tokenizer, text samples. Written to a temporary file first, then renamed, so a crash never leaves half a file |
| `resume` | Loads it all back, and refuses a checkpoint whose model shape differs from the config |
| `load_model` | Just the model and its tokenizer, for evaluation or chat |
| `fixed_seed` | Runs a block with a fixed random seed, then restores the previous state. Used for text samples, so they never change the training |
| `TimeBudget` | Tells the loop when the session's time is up |

The tests check that a run interrupted and resumed ends with **exactly** the same weights as one that ran straight through.

## `monitor.py`: during training

| Function | What it does |
|---|---|
| `Logger` | Records every metric in TensorBoard and in a history that is saved inside the checkpoints, so curves survive a resume. `sample` stores the text samples the same way |
| `plot_dashboard` | One figure with six panels: loss against the baselines, bits per byte, generalization gap (val − train), gradient norm and learning rate, update / weight ratios, tokens per second |
| `show_samples` | The text samples of a checkpoint as a table: one row per evaluation, one column per prompt, so the progress reads from top to bottom |

## `distill.py`

Only used when `distill.teacher` is set. The teacher is frozen (`freeze`), it must share the student's tokenizer (`check_compatible`), and `distill_loss` mixes the usual loss with the gap between the student's and the teacher's predictions. `train_step` calls it when a teacher is given.
