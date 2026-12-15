# Knowledge distillation

## The idea

Distillation trains a small **student** model to imitate a larger, more capable **teacher**.

A language model is normally trained on *hard labels*: at each position, the one token that actually comes next in the text. A trained teacher can give much more: a full probability distribution over the vocabulary.

```
"The capital of France is ..."   →   Paris 0.72 · Lyon 0.06 · a 0.04 · the 0.03 · Marseille 0.02 · ...
```

This **soft label** shows which alternatives are plausible and how they relate (*Lyon* is a better wrong answer than *banana*). A student trained to match these distributions gets far more signal per token than one trained on the single correct answer. It therefore learns faster and ends up better at the same size. Many small open models are made this way.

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

$$
\mathcal{L} = \alpha \, \tau^2 \, \mathrm{KL}\left( \mathrm{softmax}\left(\frac{z_t}{\tau}\right) \parallel \mathrm{softmax}\left(\frac{z_s}{\tau}\right) \right) + (1 - \alpha) \, \mathrm{CE}(z_s, y)
$$

where $z_t$ and $z_s$ are the teacher's and the student's logits, and $y$ is the true next token.

- **$\tau$ (temperature)** softens both distributions so the student also learns how the unlikely tokens are ranked. 1-2 is typical for LLMs.
- **$\alpha$** balances imitating the teacher against the true labels. 0.5 is a safe start.
- The teacher is **frozen**: eval mode, no gradients.

---

## Applying it to these notebooks

The notebooks already contain everything distillation needs. It's a change to the loss, not a new architecture.

### Why this project is a good fit

- **Shared tokenizer:** Notebook 2 uses the SmolLM2 tokenizer, and every SmolLM2 model (135M, 360M, 1.7B, base and instruct) uses the same 49,152-token vocabulary. Teacher and student distributions line up token for token, which is the requirement for logit distillation.
- **The teacher loads into the project's `GPT` class:** `load_hf_llama()` already loads SmolLM2 into the `GPT` model, and `forward(..., all_logits=True)` already returns logits at every position. No extra library is needed.
- **The metrics are already there:** Val loss, bits/byte and HellaSwag on fixed held-out data give a fair before/after comparison.

### Where it plugs in

| Stage | Notebook | Teacher | Student | What changes |
|---|---|---|---|---|
| Pre-training | 2, Part A (FineWeb-Edu) | SmolLM2-135M or 360M (base) | the from-scratch model | The loss in the training step |
| Fine-tuning | 2, SFT (smol-smoltalk) | SmolLM2-360M-Instruct | the pre-trained model | The loss in the SFT step, applied only to assistant tokens |
| Toy version | 1 (small FineWeb-Edu sample) | a larger model trained in notebook 1 | a smaller one | Same idea at tiny scale, with the from-scratch BPE tokenizer; a quick way to see the effect |

In both training loops the change is the same. Run the frozen teacher on the batch, then replace the plain cross-entropy with the combined loss:

```python
with torch.no_grad():
    t_logits, _ = teacher(x, all_logits=True)            # frozen teacher
s_logits, ce = student(x, y)                              # usual student forward + CE

mask = (y != -100)                                        # same mask as CE (assistant tokens in SFT)
kl = F.kl_div(F.log_softmax(s_logits[mask].float() / tau, -1),
              F.log_softmax(t_logits[mask].float() / tau, -1),
              log_target=True, reduction="batchmean") * tau**2
loss = alpha * kl + (1 - alpha) * ce
```

### Things to keep in mind

- **Compute:** The teacher only runs forward passes, but they still add up. With a ~50M student, each step costs roughly 2× more with a 135M teacher, roughly 3-4× with 360M, and over 10× with 1.7B.
- **Memory:** Logits over 49k tokens are large (about 1.6 GB in fp32 for 8 × 1024 tokens), so a T4 needs smaller micro-batches or to compute the loss in chunks.
- **Teacher size:** Bigger isn't always better: students learn best from teachers a few times their size. For a ~50M student, 135M-360M is the sensible range.
- **Online vs stored outputs:** Storing the teacher's outputs (top-k per token) is only practical for the SFT data. For pre-training-scale data, run the teacher live.

### A fair experiment

Since distillation makes each step more expensive, compare runs at **equal compute**, not just equal tokens:

| Run | Teacher | Tokens | Compute |
|---|---|---|---|
| Baseline | none | 0.5B | 1× |
| Baseline, trained longer | none | ~1B | ~2× |
| Distilled | SmolLM2-135M | 0.5B | ~2× |

Then two questions:
- Does the distilled run beat the baseline at the same data budget?
- Does it beat simply training longer with the same GPU time?

The second is the honest test.

---

## Limitations

- **The student copies the teacher's flaws:** errors, biases and hallucinations come along with the knowledge.
- **Capacity gap:** a tiny student can't absorb a huge teacher; past a point, a larger teacher stops helping.
- **Tokenizer mismatch** rules out logit distillation; use generated text instead.
- **It doesn't replace data:** it makes better use of data and compute, but can't make up for too little or poor-quality text.
- **Licences:** SmolLM2 is Apache-2.0, so distilling from it is fine. Closed commercial APIs usually forbid using their outputs to train competing models.
