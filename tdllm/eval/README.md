# `tdllm/eval/`: scoring a model, and looking inside it

| File | Measures | Used |
|---|---|---|
| [`lm.py`](lm.py) | Validation loss, bits per byte, and two simple baselines | at every evaluation during training |
| [`hellaswag.py`](hellaswag.py) | Common-sense accuracy on a standard benchmark | during training if `hellaswag_n` > 0, and in `evaluate` |
| [`text_quality.py`](text_quality.py) | Simple scores on generated text | notebook 01 |
| [`evaluate.py`](evaluate.py) | All of the above, as one table for several models | the command |
| [`plots.py`](plots.py) | What a model learned (attention, layer-by-layer predictions, calibration), what fine-tuning and distillation changed, tokenizers | notebook 05 |

## `lm.py`: is the model learning?

- **Validation loss** (`val_loss`): the average loss on text never seen in training, always on the same tokens, so two evaluations can be compared. Lower is better.
- **Bits per byte** (`bits_per_byte`): the same loss, divided by how many bytes of text each token covers. Unlike the loss, it **can be compared between tokenizers**.
- **Baselines**, to judge the loss:
  - `uniform_baseline`: guessing every token with equal probability, which is the loss at the very start;
  - `unigram_baseline`: guessing from word frequencies only, ignoring context. A model below this line is using context.
- `LMEvaluator` bundles all of these for one dataset. `describe()` prints the baselines.

## `hellaswag.py`: common sense

Each question is the start of a situation with 4 possible endings. The model scores each ending by how likely it finds its tokens, on average, and picks the highest.

Guessing scores 25%, and GPT-2 small about 29.5%. Small models stay close to these numbers, so look at the trend rather than one value.

## `text_quality.py`

On generated text: the share of real words, the variety of word pairs, and how often 4-word sequences repeat. `temperature_sweep` shows the trade-off: low temperature gives correct but repetitive text, high temperature varied but misspelled text.

## `evaluate.py`

```bash
python -m tdllm.eval.evaluate --ckpt checkpoints/fineweb_t4/best.pt --hf-repo HuggingFaceTB/SmolLM2-135M
```

Prints one row per model: parameters, validation loss, bits per byte and HellaSwag. Loss and bits per byte are only shown for models using the data's tokenizer, so that every row is scored on the same tokens.

## `plots.py`: looking inside a model

Works on any checkpoint or Hugging Face model. Each question has a function that computes and one that draws:

| Question | Compute | Show |
|---|---|---|
| Which run is better, per token and per FLOP? | `load_run` | `plot_runs` |
| Which words surprise the model? | `token_surprise` | `surprise_html`, `show_surprise` |
| What does each attention head look at? | `attention_maps`, `head_scores` | `plot_attention`, `plot_head_summary` |
| At which layer does the prediction appear? (logit lens) | `logit_lens` | `plot_logit_lens` |
| Does it use long context? | `predictions`, `loss_by_position` | `plot_loss_by_position` |
| Is it right as often as it claims? | `predictions`, `calibration` | `plot_calibration` |
| What did fine-tuning change in the weights? | `weight_change` | `plot_weight_change` |
| Did it learn to chat, and how much web text did it forget? | `chat_bits_per_byte`, `text_bits_per_byte` | `plot_tradeoff` |
| Is a distilled student closer to its teacher? | `predictions`, `agreement` | `plot_bars` |
| On which tokens does distillation help: common or rare? | `frequency_groups`, `loss_by_frequency` | `plot_loss_by_frequency` |
| Which vocabulary size compresses text best? | `text_bits_per_byte` | `plot_tokenizers` |

- **Surprise** is $-\log_2 p$ of each actual token: the number of bits the model needed for it. Shading the text by it shows which words are easy (common endings, repeated names) and which are hard (new facts, numbers).
- **Attention maps** are recomputed from the model's weights, one layer at a time. `head_scores` measures, for each head, how much attention goes to the first token (a "nothing to look at" parking spot), to the previous token, and to the token itself.
- **Logit lens** applies the final norm and output layer to each intermediate layer, to read what the model would predict if it stopped there.
- **Calibration** groups predictions by confidence: a calibrated model is right 70% of the time when it says 70%.
- **Weight change** is $\lVert W_\text{tuned} - W_\text{base} \rVert / \lVert W_\text{base} \rVert$ for every matrix of every layer: where fine-tuning acted.
- **Chat vs web text** scores the assistant replies of held-out conversations and plain web text, both in bits per byte, so models with different tokenizers share one plot. Fine-tuning should move a model down (better replies) without moving it far right (forgetting).
- **Loss by frequency** splits the predictions by how common the true next token is in the training text. Distillation is expected to help most on rare tokens, which a plain student sees too seldom.

Every plot function returns its figure and saves it when given a `path`. The training curves of one run are drawn by `train/monitor.py: plot_dashboard`.

`plot_runs` also draws the SFT curves of the main README, from the checkpoints (`references` adds dashed lines, here the official model's loss):

```python
from tdllm.eval import plots
runs = {"SmolLM2-135M + SFT": "sft_smoltalk", "fineweb_t4 + SFT": "sft_mine"}
plots.plot_runs({name: plots.load_run(f"checkpoints/{run}/latest.pt") for name, run in runs.items()}, "sft/val_loss",
                "Loss on held-out chat replies during SFT", "loss (nats per token)", skip_first=False,
                references={"SmolLM2-135M-Instruct (official)": 1.038}, path="docs/figures/sft_val_loss.png")
```
