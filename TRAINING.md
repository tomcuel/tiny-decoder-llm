# How the models are trained

The path through the code of the three kinds of training in this project: **pre-training**, **chat fine-tuning (SFT)** and **distillation**. All three predict the next token with the same model and the same training step: they differ in the starting point, the data and the targets.

1. [What the model learns to predict](#1-what-the-model-learns-to-predict)
2. [Pre-training](#2-pre-training)
3. [Chat fine-tuning (SFT)](#3-chat-fine-tuning-sft)
4. [Distillation](#4-distillation)
5. [Side by side](#5-side-by-side)


## 1. What the model learns to predict
The model predicts the next token **at every position**, seeing only what comes before:

```
x (input)  : The   cat   sat   on    the
y (target) : cat   sat   on    the   mat
```

No word of the input is hidden. The mask in the attention only hides the **future**: at "sat", the model cannot see "on". The loss is the cross-entropy, $-\log$ of the probability given to the true next token, averaged over the positions. A next-token model still writes whole passages: it adds one token, reads its own output back, and starts again.

## 2. Pre-training
`pretrain()` in [`tdllm/train/pretrain.py`](tdllm/train/pretrain.py) runs everything. The numbers are those of [`fineweb_t4`](configs/run/fineweb_t4.yaml).

1. **Prepare the text, once** (`prepare_corpus` in [`corpus.py`](tdllm/data/corpus.py)). FineWeb-Edu documents become token ids, with an end-of-text token after each, written one after another into `train.bin` (500M tokens) and `val.bin` (2M, never trained on).
2. **Create the model** (`build_model`): a `GPT` with random weights, and its AdamW optimizer. If `latest.pt` exists, the run resumes from it.
3. **Repeat 3,815 times:**

   | Step | What happens | Code |
   |---|---|---|
   | Learning rate | rises for 300 steps, then slowly decreases | `get_lr` in [`loop.py`](tdllm/train/loop.py) |
   | Batch | 8 random windows of 1,024 tokens: `y` is `x` shifted by one | `get_batch` in [`corpus.py`](tdllm/data/corpus.py) |
   | Forward | tokens → vectors → 8 blocks (attention, then feed-forward) → a score for each of the 49,152 tokens | `GPT.forward` in [`model.py`](tdllm/model.py) |
   | Loss | the scores against `y` | `F.cross_entropy`, in `GPT.forward` |
   | Backward | how much each weight contributed to the error | `train_step` in [`loop.py`](tdllm/train/loop.py) |
   | Update | the gradient is clipped, then AdamW changes the weights | `train_step` |

   Batch, forward, loss and backward run **16 times before each update**, adding up their gradients: one update sees 8 × 16 × 1,024 = 131,072 tokens, which would not fit in the T4's memory at once.
4. **Every 250 steps, evaluate and save:** the loss on `val.bin`, HellaSwag and a few sample texts, then `latest.pt`, and `best.pt` when the validation loss is the lowest so far.

**Result:** the loss goes from 10.89 (a uniform guess is $\ln 49152 \approx 10.80$) to 3.54. In terms of perplexity, the model goes from hesitating between about 50,000 tokens to about 34.


## 3. Chat fine-tuning (SFT)
Still next-token prediction: what changes is the starting point (a trained model), the data (conversations) and which tokens count in the loss. `sft()` in [`tdllm/train/sft.py`](tdllm/train/sft.py) runs everything. The numbers are those of [`sft_smoltalk`](configs/run/sft_smoltalk.yaml).

1. **Load a trained model** (`load_base`): SmolLM2-135M, or `fineweb_t4` for the `sft_mine` run.
2. **Prepare the conversations** (`encode_conversation` in [`conversations.py`](tdllm/data/conversations.py)). Each one is written in the ChatML format, and only the assistant's replies get targets. Every other target is `-100`, which the cross-entropy ignores:

   ```
   <|im_start|>user
   What is the capital of France?<|im_end|>     read, not trained on (-100)
   <|im_start|>assistant                        read, not trained on (-100)
   Paris.<|im_end|>                             trained on
   ```

   `<|im_end|>` is trained too: that is how the model learns to stop.
3. **Measure the "before" scores:** chat loss on held-out conversations, loss on web text, HellaSwag.
4. **Repeat 1,540 times:**

   | Step | What happens | Code |
   |---|---|---|
   | Learning rate | same shape, with a peak 10× lower, to adjust the model without erasing what it knows | `get_lr` in [`loop.py`](tdllm/train/loop.py) |
   | Batch | 4 conversations of similar length, padded to the same size | `length_grouped_batches` and `collate` in [`conversations.py`](tdllm/data/conversations.py) |
   | Forward and loss | as in pre-training, without the `-100` targets | `GPT.forward` in [`model.py`](tdllm/model.py) |
   | Backward and update | the same function as pre-training, with 8 batches (32 conversations) per update | `train_step` in [`loop.py`](tdllm/train/loop.py) |
5. **Every 200 steps, evaluate and save:** the chat loss (`sft_val_loss`) and sample answers, then `latest.pt`, and `best.pt` when the loss improved.
6. **Measure the "after" scores:** the same three, and the official instruct model's chat loss. The rise of the web text loss is the **forgetting**.

**Result:** the chat loss goes from 1.614 to 1.281, and the web text loss from 2.680 to 2.820.


## 4. Distillation
Distillation is not a third loop: it is an **option of the two loops above**. Setting `distill.teacher` in the config adds a trained model, the **teacher**, and a second target. The student still predicts the next token, but it also learns to give every token the same probability as the teacher does.

After "The capital of France is", with made-up numbers:

| Target | Paris | a | the | banana |
|---|---|---|---|---|
| The text (hard label) | 100% | 0% | 0% | 0% |
| The teacher (soft label) | 70% | 12% | 9% | ~0% |

The text only says which token came next. The teacher also says which others were plausible.

1. **Load the teacher** (`load_teacher` in [`distill.py`](tdllm/train/distill.py)): in evaluation mode, without gradients, in half precision. It is never trained, and never saved in the student's checkpoint.
2. **Check that the two models fit together** (`check_compatible`): the same vocabulary, since their probabilities are compared token by token, and a teacher context at least as long as the student's sequences.
3. **Measure the teacher's own loss once,** as a reference for the student.
4. **Train as usual, with two additions** in `train_step` ([`loop.py`](tdllm/train/loop.py)):

   | Step | What happens | Code |
   |---|---|---|
   | Learning rate, batch | unchanged | as in pre-training or SFT |
   | Student forward | its scores, and the usual cross-entropy (CE) | `GPT.forward` in [`model.py`](tdllm/model.py) |
   | **Teacher forward** | the teacher's scores on the **same batch**, without gradients | `train_step` |
   | **Mixed loss** | the CE, and the distance between the two distributions (KL) | `distill_loss` in [`distill.py`](tdllm/train/distill.py) |
   | Backward and update | unchanged, on the student only | `train_step` |
5. **Evaluate and save as usual.** The validation loss stays the plain cross-entropy, so a distilled run and a plain one compare directly.

The mixed loss is

$$
\mathcal{L} = \alpha \, \tau^2 \, \mathrm{KL}\left( \mathrm{softmax}\left(\frac{z_t}{\tau}\right) \parallel \mathrm{softmax}\left(\frac{z_s}{\tau}\right) \right) + (1 - \alpha) \, \mathrm{CE}(z_s, y)
$$

with $z_t$ and $z_s$ the teacher's and the student's scores, and $y$ the true next token.

- **α** is the weight of the teacher: 0 is normal training, 1 only imitates the teacher. The default, 0.5, is half and half.
- **τ** (temperature) flattens both distributions when it is above 1, which gives the unlikely tokens more weight. The $\tau^2$ keeps the gradient at a comparable size.
- **In SFT, the KL covers the assistant's replies only,** with the same `-100` mask as the CE.

| | Student | Teacher | Config |
|---|---|---|---|
| Pre-training | the 49M model, from random weights | SmolLM2-135M | [`fineweb_t4_distill`](configs/run/fineweb_t4_distill.yaml) |
| SFT | SmolLM2-135M | SmolLM2-360M-Instruct | [`sft_smoltalk_distill`](configs/run/sft_smoltalk_distill.yaml) |

**Result** (100M tokens of pre-training, [notebook 04](notebooks/04_distillation.ipynb)): the loss is 4.103 with the teacher against 4.213 without. But the extra forward pass doubles the compute of a step, and the plain model given that same compute (199M tokens) reaches 3.835. The teacher helps when the text is limited, not when the compute is. Background and references: [`DISTILLATION.md`](DISTILLATION.md).


## 5. Side by side
| | Pre-training | SFT | Distillation |
|---|---|---|---|
| Starts from | random weights | a trained model | either one |
| Data | random windows of web text | whole conversations, cut at 1,024 tokens | that of the loop it is added to |
| Target | the next token | the next token | the next token, and the teacher's probabilities |
| Tokens in the loss | all | the assistant's replies (78%) | that of the loop it is added to |
| Loss | CE | CE | α · τ² · KL + (1 − α) · CE |
| Peak learning rate | 1e-3 | 1e-4 | that of the loop it is added to |
| What it teaches | language and facts | answering in the chat format, then stopping | the same, with a teacher's help |
| Entry point | `pretrain()` | `sft()` | `distill.teacher` in the config of either |
| Command | `python -m tdllm.train.pretrain --config configs/run/fineweb_t4.yaml` | `python -m tdllm.train.sft --config configs/run/sft_smoltalk.yaml` | the same commands, with a `_distill` config |

The losses of pre-training and SFT do not compare with each other: they are measured on different text.
