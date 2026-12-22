# Knowledge distillation

## The idea

Distillation trains a small **student** model to imitate a larger, more capable **teacher**.

A language model is normally trained on *hard labels*: at each position, the one token that actually comes next in the text. A trained teacher can give much more: a full probability distribution over the vocabulary.

```
"The capital of France is ..."   →   Paris 0.22 · the 0.21 · called 0.09 · located 0.05 · a 0.02 · ...
```

These are SmolLM2-135M's real probabilities. The text only says that *Paris* came next; this **soft label** also says that the sentence could just as well have continued with *the* (*the largest city…*), and that *called* or *located* were plausible too, while *banana* was not. A student trained to match these distributions gets far more signal per token than one trained on the single correct answer. It therefore learns faster and ends up better at the same size. Many small open models are made this way.

**Why it works**
- **Richer targets:** A one-hot label says nothing about the alternatives; the teacher's distribution describes the whole vocabulary at every position.
- **Less noise:** The "correct" next token is often one arbitrary choice among several good ones. The teacher averages over that, so the student doesn't memorise accidents of the data.
- **Focused capacity:** A small model can't learn everything; imitating the teacher points it at what matters most.

---

## The main approaches

| Approach | The student learns from | Needs | Typical use |
|---|---|---|---|
| **Logit distillation** | The teacher's next-token distribution at every position | Same tokenizer; access to the teacher's logits | Pre-training and fine-tuning |
| **Sequence-level distillation** | Text the teacher *generates*, trained with the normal loss | Only text from the teacher, any tokenizer | Instruction/chat data, closed teachers |
| **On-policy distillation** (MiniLLM, GKD) | The teacher's scores on sequences the *student* generates | Generation inside the training loop | Chat stage: matches how the model is really used |
| **Feature distillation** | The teacher's hidden states / attention maps | Compatible architectures, small projection layers | Heavy compression |
| **Prune, then distill** (Minitron) | Start from a cut-down copy of the teacher, then distill | The teacher's weights | Cheapest route to a strong small model |

### The core loss (logit distillation)

One training step: the frozen teacher and the student read the same batch, the loss compares the student with both the teacher and the true next tokens, and only the student learns.

<p align="center">
  <img src="docs/figures/distillation_training.svg" width="75%" alt="One distillation training step: the batch goes through the frozen teacher and the student; their scores are softened by the temperature and compared with a KL divergence; the student's scores are also compared with the true next tokens by a cross-entropy; the loss mixes the two with alpha, and the backward pass updates the student only">
</p>

$$
\mathcal{L} = \alpha \, \tau^2 \, \mathrm{KL}\left( \mathrm{softmax}\left(\frac{z_t}{\tau}\right) \parallel \mathrm{softmax}\left(\frac{z_s}{\tau}\right) \right) + (1 - \alpha) \, \mathrm{CE}(z_s, y)
$$

where $z_t$ and $z_s$ are the teacher's and the student's logits, and $y$ is the true next token.

- **$\tau$ (temperature)** softens both distributions so the student also learns how the unlikely tokens are ranked. 1-2 is typical for LLMs.
- **$\alpha$** balances imitating the teacher against the true labels. 0.5 is a safe start.
- The teacher is **frozen**: eval mode, no gradients.

---

## In this project

Distillation is an option of the two training loops, not a separate pipeline: setting `distill.teacher` in a run's config adds the teacher and the KL term. Notebook 04 runs the experiments, and [`TRAINING.md`](TRAINING.md#4-distillation) follows one step through the code.

### Why this project is a good fit

- **Shared tokenizer:** the real runs use the SmolLM2 tokenizer, and every SmolLM2 model (135M, 360M, 1.7B, base and instruct) uses the same 49,152-token vocabulary. Teacher and student distributions line up token for token, which logit distillation requires. A teacher with another vocabulary is refused.
- **The teacher loads into the project's `GPT` class:** a SmolLM2 repo or a `.pt` checkpoint loads into the same model as the student, and `forward(..., all_logits=True)` returns the scores at every position. No extra library is needed.
- **The metrics are already there:** validation loss, bits per byte and HellaSwag on fixed held-out data give a fair before/after comparison.

### Where it plugs in

| Stage | Notebook and config | Teacher | Student |
|---|---|---|---|
| Toy version | 04, parts 2–3 | a 9.8M model with notebook 01's architecture | a 1.4M model, same from-scratch tokenizer |
| Pre-training | 04, part 4: `fineweb_t4_distill` | SmolLM2-135M | the 48.8M `fineweb_t4` model, from random weights |
| SFT | 04, part 5: `sft_smoltalk_distill` | SmolLM2-360M-Instruct | SmolLM2-135M; the KL covers the assistant's tokens only |

In both training loops the change is the same: run the frozen teacher on the batch, then replace the plain cross-entropy with the combined loss. In `train_step` ([`tdllm/train/loop.py`](tdllm/train/loop.py)) and `distill_loss` ([`tdllm/train/distill.py`](tdllm/train/distill.py)):

```python
with torch.no_grad():
    t_logits, _ = teacher(x, all_logits=True)            # frozen teacher
logits, ce = run(x, y)                                    # usual student forward + CE

mask = y != -100                                          # same mask as the CE (assistant tokens in SFT)
kl = F.kl_div(F.log_softmax(logits[mask].float() / tau, -1),
              F.log_softmax(t_logits[mask].float() / tau, -1),
              log_target=True, reduction="batchmean") * tau**2
loss = alpha * kl + (1 - alpha) * ce
```

### Things to keep in mind

- **Compute:** the teacher only runs forward passes, but they add up. With the 48.8M student, SmolLM2-135M doubles the FLOPs of a step; measured on a T4, a distilled step took **3.6×** as long as a plain one (11,000 tokens/s against 40,000), because it uses the GPU less efficiently. A 360M teacher would cost roughly 3–4× in FLOPs, a 1.7B one over 10×.
- **Memory:** scores over 49k tokens are large (about 1.6 GB in fp32 for 8 × 1,024 positions, and the teacher adds its own), so the distilled run uses micro-batches of 4 instead of 8, with twice the accumulation steps: the same 131,072 tokens per update.
- **Teacher size:** students learn best from teachers a few times their size. For a ~50M student, 135M–360M is the sensible range.
- **Live teacher:** the teacher runs on every batch. Storing its outputs (top-k per token) would only be practical for the SFT data, not for pre-training-scale text.

### A fair experiment

Since distillation makes each step more expensive, the runs are compared at **equal compute**, not only at equal tokens. Notebook 04, at 100M tokens:

| Run | Teacher | Tokens | Compute | Time on a T4 | Val loss |
|---|---|---|---|---|---|
| Baseline | none | 100M | 1× | 43 min | 4.213 |
| Distilled | SmolLM2-135M | 100M | 2× | 2.5 h | 4.103 |
| Baseline, equal compute | none | 199M | 2× | 1.4 h | **3.835** |

Two questions:
- Does the distilled run beat the baseline on the same text? **Yes**, by 0.11.
- Does it beat simply training longer with the same compute? **No**: the plain model trained on twice the text is 0.27 lower, in about half the time.

The second is the honest test. The toy version of notebook 04 gives the same answer, and during SFT the teacher brings a small gain (1.321 against 1.341). Distillation pays off when text is scarce, not compute.

---

## Limitations

- **The student copies the teacher's flaws:** errors, biases and hallucinations come along with the knowledge.
- **Capacity gap:** a tiny student can't absorb a huge teacher; past a point, a larger teacher stops helping.
- **Tokenizer mismatch** rules out logit distillation; use generated text instead.
- **It doesn't replace data:** it makes better use of data and compute, but can't make up for too little or poor-quality text.
- **Licences:** SmolLM2 is Apache-2.0, so distilling from it is fine. Closed commercial APIs usually forbid using their outputs to train competing models.
