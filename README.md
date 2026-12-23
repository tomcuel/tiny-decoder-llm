# tiny-decoder-llm

> A from-scratch Llama-style LLM in PyTorch: BPE tokenizer, pre-training on FineWeb-Edu, chat fine-tuning (SFT), knowledge distillation from SmolLM2, HellaSwag evaluation and a look inside the trained model, with the models published on Hugging Face and an online demo that runs them in the browser

[![Online demo on Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-online%20demo-FFD21E)](https://huggingface.co/spaces/tomcuel/tiny-decoder-llm)
[![Pre-trained model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-pre--trained%20model-FFD21E)](https://huggingface.co/tomcuel/tdllm-fineweb-t4)
[![Chat model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-chat%20model-FFD21E)](https://huggingface.co/tomcuel/tdllm-sft-smoltalk)
[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/tomcuel/tiny-decoder-llm/blob/main/notebooks/02_pretrain.ipynb)

**Contents**:
1. [What was built](#1-what-was-built)
2. [The repository](#2-the-repository)
3. [Running it on Kaggle](#3-running-it-on-kaggle)
4. [Configs and commands](#4-configs-and-commands)
5. [Trying the models](#5-trying-the-models)
6. [Keeping the results](#6-keeping-the-results)
7. [Tests](#7-tests)
8. [Results](#8-results)


## 1. What was built
A small decoder-only language model built from scratch in plain PyTorch (no Lightning, Hydra or Accelerate), trained, fine-tuned and taken apart on Kaggle's free T4 GPU. Everything is a tested Python package, `tdllm`, driven by five notebooks. The path through the code of each kind of training is in [`TRAINING.md`](TRAINING.md), and the background on distillation in [`DISTILLATION.md`](DISTILLATION.md).

- **Tokenizer:** a byte-level BPE trained from scratch, which starts from the 256 bytes so that any text can be encoded, and SmolLM2's 49k-token tokenizer behind the same interface, used by the real runs.
- **Data:** FineWeb-Edu tokenized once into `uint16` files read through a memory map, and smol-smoltalk conversations in ChatML.
- **Model:** the Llama architecture of SmolLM2, a pre-norm decoder with RMSNorm, rotary positions, grouped-query attention, a SwiGLU MLP and a KV cache. SmolLM2-135M's weights load into it unchanged, with the same logits as `transformers`.
- **Pre-training:** a 49M-parameter model on 0.5B tokens of FineWeb-Edu. The run is sized before its first step (parameters, FLOPs, Chinchilla budget, memory, time), trained with AdamW, warmup and cosine decay, mixed precision and `torch.compile`, and monitored like a real run (bits per byte, gradient norm, update ratios, MFU, HellaSwag, fixed sample prompts). Checkpoints resume bit for bit across Kaggle sessions.
- **Chat fine-tuning (SFT):** SmolLM2-135M turned into an assistant on smol-smoltalk, with the loss on the assistant's replies only and a check for forgetting on web text, compared with the official instruct model.
- **Knowledge distillation:** an option of both training loops. A frozen teacher that shares the tokenizer reads the same batch, and the student learns from its whole probability distribution as well as from the true tokens. Notebook 04 tests it against a plain student, at equal tokens and at equal compute.
- **Analysis:** what the models learned (attention, logit lens, calibration), what fine-tuning changed, what distillation changed.
- **Trying the models:** on Hugging Face, the models with their training curves, and a web page to continue a text or chat.

The models are compared in **bits per byte**: the loss counted per byte of text rather than per token, so that models with different tokenizers compare:
$\text{bits per byte} = \frac{\mathcal{L}_\text{CE}}{\ln 2} \cdot \frac{N_\text{tokens}}{N_\text{bytes}}$


## 2. The repository
| Path | What it is |
|---|---|
| [`notebooks/`](notebooks/README.md) | 01 every stage on a small scale, 02 pre-training, 03 SFT and chat, 04 distillation, 05 analysis; `reference/` holds the original notebooks, including the Shakespeare versions |
| [`tdllm/`](tdllm/README.md) | the package: `config.py` (dataclasses, YAML, `--set` overrides), `env.py` (device, precision, Kaggle state, peak FLOPS), `model.py` (the model, KV cache, sampling), `tokenizer.py` (both tokenizers, one interface), `hf_import.py` (SmolLM2 → this model, parity check) |
| [`tdllm/data/`](tdllm/data/README.md) | FineWeb-Edu as token files and memory-mapped batches; conversations in ChatML, loss masking, length-grouped batches |
| [`tdllm/train/`](tdllm/train/README.md) | sizing, the shared training step, pre-training, SFT, checkpoints, distillation, logs and dashboard |
| [`tdllm/eval/`](tdllm/eval/README.md) | loss and bits per byte, HellaSwag, text quality, the evaluation table, the analysis plots |
| [`tdllm/use/`](tdllm/use/README.md) | load any model, continue a text, chat, the web page, publishing to Hugging Face |
| [`configs/`](configs/README.md) | model sizes and runs, in YAML |
| [`tests/`](tests/README.md) | pytest, on CPU |
| `docs/figures/` | the figures of the results, saved by notebook 05 |
| [`TRAINING.md`](TRAINING.md) | pre-training, SFT and distillation, step by step through the code |
| [`DISTILLATION.md`](DISTILLATION.md) | background on knowledge distillation: approaches, choices, references |


## 3. Running it on Kaggle
Each notebook's first cell clones this repository and brings back the saved files of every output attached as an input, so a notebook only needs to be opened and run. Open one with its Kaggle badge (or File → Import Notebook → GitHub), then in the right panel set **Accelerator: GPU T4 x2** (one GPU is used) and **Internet: on** (both need a phone-verified account).

Run each one as **Save Version → Save & Run All (Commit)**: it runs in the background with the browser closed, for up to 12 h, and everything under `/kaggle/working/tdllm_state/` (token files, checkpoints, TensorBoard logs, figures) becomes the version's **output**. The executed notebook, with every printed result and plot, is on the version's page, and its files are in the Output tab.

| Notebook | What it does | GPU time | Needs |
|---|---|---|---|
| [`01_from_scratch`](notebooks/01_from_scratch.ipynb) | every stage on a small scale, explained: tokenizer, data, model, sizing, training, generation, SFT | 1–1.5 h | nothing |
| [`02_pretrain`](notebooks/02_pretrain.ipynb) | the real pre-training (`fineweb_t4`), then its evaluation | 4–5 h | nothing |
| [`03_sft_chat`](notebooks/03_sft_chat.ipynb) | SmolLM2-135M parity check, SFT, comparison with the official instruct model, then the same SFT on 02's model | 1–1.5 h, + up to 1.5 h for 02's model | 02's output adds the SFT of 02's model |
| [`04_distillation`](notebooks/04_distillation.ipynb) | the loss, a toy experiment, then pre-training and SFT with a teacher | 4–5 h at 100M tokens, 2 versions at 500M | 01's and 02's outputs save the tokenization |
| [`05_analysis`](notebooks/05_analysis.ipynb) | the figures of the [results](#8-results) | under 1 h | **the outputs of 02, 03 and 04, attached as inputs** |

- **Attaching inputs:** models move between notebooks through Kaggle outputs, not GitHub (checkpoints are too big for git). In the notebook that needs them: **Edit → Add Input → Your Work → Notebooks →** the notebook that produced them, in the version that finished (its Output tab has the `best.pt`). The first cell copies it into `/kaggle/working/tdllm_state/`. Without an input, a notebook tokenizes what it needs, skips the part (03's part 6) or trains small replacements (05). Restored files are saved again in the new output, so when downloading, only take the new runs.
- **Time limits:** Kaggle stops a session at 12 h. Each long run has a time budget and stops cleanly before it, with `best.pt` and `latest.pt` saved. Attaching the notebook's own output to a new version and running it again resumes the run and skips the finished ones.


## 4. Configs and commands
- **`configs/model/*.yaml`:** sizes only (width, depth, heads, KV heads, context). The architecture is always Llama; `vocab_size: 0` takes it from the tokenizer.
- **`configs/run/*.yaml`:** a run. `model:` points to a model YAML; `data:`, `train:`, `sft:` and `distill:` override the defaults in [`tdllm/config.py`](tdllm/config.py).
- **`distill:`** turns any pre-training or SFT run into a distilled one (`--set distill.teacher=...` works on any config). A teacher with another vocabulary or a shorter context is refused, a checkpoint refuses to resume with different `distill` settings, and the teacher is never saved in the student's checkpoint. `train/loss` stays the cross-entropy on the true tokens, so the curves compare with plain runs; the KL is logged as `train/kl`.

  ```yaml
  distill:
    teacher: HuggingFaceTB/SmolLM2-135M   # a checkpoint .pt or an HF repo; "" = off (the default)
    alpha: 0.5
    tau: 1.0
    teacher_dtype: auto                   # bf16 / fp16 on CUDA, fp32 elsewhere
  ```

| Run config | Model | Data | Batch |
|---|---|---|---|
| `cpu_debug` | 128d×4L, ctx 128, ~1M parameters | 2M tokens, from-scratch BPE | 16 |
| `fineweb_t4` | 512d×8L, 8/4 heads, ctx 1024, 48.8M parameters | 0.5B tokens | 8×16 |
| `fineweb_t4_distill` | the same, taught by SmolLM2-135M | 0.5B tokens | 4×32 |
| `sft_smoltalk` | SmolLM2-135M | 50k conversations | 4×8 |
| `sft_smoltalk_distill` | SmolLM2-135M, taught by SmolLM2-360M-Instruct | 50k conversations | 4×8 |

Each module is also a command, which a notebook cell runs with `!python -m ...`. Most take `--config` plus any number of `--set section.key=value`; `--config auto` picks `fineweb_t4` on a CUDA GPU and `cpu_debug` elsewhere.

| Command | What it does |
|---|---|
| `python -m tdllm.data.corpus --config C` | corpus → `train.bin` / `val.bin` (reused if already done); with `tokenizer: bpe`, first trains the from-scratch BPE tokenizer |
| `python -m tdllm.train.sizing --config C [--measure]` | parameters, FLOPs per token, Chinchilla budget, memory; `--measure`: FLOP counter, largest batch, throughput, profiler |
| `python -m tdllm.train.pretrain --config C` | pre-training, resumed from `latest.pt` if there is one |
| `python -m tdllm.train.sft --config C` | SFT on smol-smoltalk, resumable |
| `python -m tdllm.eval.evaluate --ckpt P --hf-repo R` | the same yardstick for any checkpoints and Hugging Face models: val loss, bits per byte, HellaSwag |
| `python -m tdllm.use.generate --model M "prompt"` | continue a text |
| `python -m tdllm.use.chat --model M` | chat (`reset`, `quit`) |
| `python -m tdllm.use.app --complete M --chat M` | the web page, on the computer ([section 5](#5-trying-the-models)) |
| `python -m tdllm.use.publish model` / `space` | put a model with its training curves on Hugging Face, or the online page on a static Space ([section 5](#5-trying-the-models)) |

The quickest check is `python -m tdllm.train.pretrain --config configs/run/cpu_debug.yaml`: a ~1M-parameter model for 50 steps, in under 2 minutes even on CPU.


## 5. Trying the models
**Online:** [huggingface.co/spaces/tomcuel/tiny-decoder-llm](https://huggingface.co/spaces/tomcuel/tiny-decoder-llm), a page with two tabs, **Continue a text** for the pre-trained model and **Chat** for the model after SFT. The models run in the visitor's browser (transformers.js), so the page is free to host and nothing is sent to a server. The first use of a tab downloads its model (98 MB and 270 MB), then the browser keeps it. Left, the pre-trained model continues "Three ways to save water are"; right, the chat model answers "Give me three tips to sleep better."

<p align="center">
  <img src="docs/figures/space_chat.png" width="90%" alt="The online demo: on the left, the pre-trained model continues a text; on the right, the chat model answers a question, both running in the browser">
</p>

**The two models** are [tomcuel/tdllm-fineweb-t4](https://huggingface.co/tomcuel/tdllm-fineweb-t4) and [tomcuel/tdllm-sft-smoltalk](https://huggingface.co/tomcuel/tdllm-sft-smoltalk). Each page shows the run's training curves in a **Training metrics** tab (a live TensorBoard), and the models also load with `transformers`.

**On the computer**, the same page with Gradio, or the terminal ([section 4](#4-configs-and-commands)). Both take a published repo, a `.pt` checkpoint or a SmolLM2 repo:

```bash
python -m tdllm.use.app --complete tomcuel/tdllm-fineweb-t4 --chat tomcuel/tdllm-sft-smoltalk
```

```bash
python -m tdllm.use.chat --model tomcuel/tdllm-sft-smoltalk
```

The page opens at http://127.0.0.1:7860; `--share` also gives a temporary public `gradio.live` link, which works while the command runs.

**To publish**, replacing `<user>` with a Hugging Face username. Everything is **public** (`--private` keeps a model private, but the online page can't read it then).

1. Log in, once. First create a token: on [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), **Create new token → Write**, give it a name, **Create token**, and copy it (it starts with `hf_` and is only shown once). Then run:

   ```bash
   hf auth login
   ```

   At `Enter your token (input will not be visible)`, paste the token and press Enter: nothing appears while pasting, which is normal. At `Add token as git credential? (Y/n)`, `n` is enough, since publishing does not use git. `hf auth whoami` then prints the username to use below.
2. Install the ONNX export, once (not in `requirements.txt`, which is for Kaggle):

   ```bash
   pip install "optimum-onnx[onnxruntime]" accelerate
   ```
3. The pre-trained model:

   ```bash
   python -m tdllm.use.publish model --ckpt checkpoints/fineweb_t4/best.pt --repo <user>/tdllm-fineweb-t4
   ```
4. The chat model:

   ```bash
   python -m tdllm.use.publish model --ckpt checkpoints/sft_smoltalk/best.pt --repo <user>/tdllm-sft-smoltalk
   ```
5. The page:

   ```bash
   python -m tdllm.use.publish space --repo <user>/tiny-decoder-llm --complete <user>/tdllm-fineweb-t4 --chat <user>/tdllm-sft-smoltalk
   ```

What each command sends:

- **`model`** (a few minutes) uploads `model.pt` (fp16 weights, config and tokenizer, for this repository's code), the run's TensorBoard logs from `runs/<run>/` and a model card. It also uploads the same weights in Llama format (`config.json`, `model.safetensors`, tokenizer files) for `transformers`, and `onnx/model.onnx` for the browser. Before uploading, the ONNX model is checked against the original on a chat example: the same top token at every position. Without `optimum`, or for a model with the from-scratch BPE tokenizer, only the first files go. About 330 MB for `fineweb_t4` and 830 MB for `sft_smoltalk`.
- **`space`** uploads the page of `tdllm/use/web/` and a `models.json` naming the two repos, as a **static** Space: free, unlike a Gradio Space, which needs a PRO account.
- **`--dry-run FOLDER`** writes the files without uploading.

The ONNX model keeps its weights in fp16 (half the download) but computes in fp32: the chat model's activations reach about 22,700, so a full fp16 model overflows (fp16 stops at 65,504) and int8 changes 30% of its predictions. At temperature 0, the page writes exactly the text of `use.generate` and `use.chat`.


## 6. Keeping the results
Everything stays on Kaggle, attached to each notebook version. Once the runs are finished, download from the notebooks' Output tab and keep on the computer:

| From `tdllm_state/` | Size | Goes in the repository folder | Why |
|---|---|---|---|
| `fineweb_t4/best.pt` | ~590 MB | `checkpoints/fineweb_t4/` | the pre-trained model |
| `sft_smoltalk/best.pt` | ~1.6 GB | `checkpoints/sft_smoltalk/` | the chat model |
| `runs/<run>/` | a few MB | `runs/<run>/` | the TensorBoard curves of every run |
| `figures/` (05's output) | a few MB | `docs/figures/` | the figures of the [results](#8-results) |

Each run keeps its name: `tdllm_state/<run>/` becomes `checkpoints/<run>/`, and `tdllm_state/runs/<run>/` becomes `runs/<run>/`. These are the folders the commands look in outside Kaggle, and `.gitignore` keeps `checkpoints/`, `runs/` and `data/` out of git. Copy each run's `config.yaml` along with its checkpoint.

That's enough to use, evaluate, analyse or publish the models. The rest can go: `latest.pt` only matters to resume an unfinished run, and the token files in `data/` are rebuilt in under an hour. A checkpoint holds the weights *and* the optimizer state (about 12 bytes per parameter). To keep only what generation needs, about 6× smaller, export it without uploading anything: `python -m tdllm.use.publish model --ckpt checkpoints/fineweb_t4/best.pt --repo x/y --dry-run exported/fineweb_t4`.

**Training curves.** The PNG files in a version's output are only the plots of the executed notebook, which already contains them. TensorBoard redraws every logged metric (losses, learning rate, gradient norm, MFU, HellaSwag) from `runs/`, several runs on the same plot, at http://localhost:6006:

```bash
python -m tensorboard.main --logdir runs
```

The TensorBoard screenshot of the [results](#8-results) was taken there, with the smoothing at 0 (Settings) so that the curves show the measured values.

(`tensorboard --logdir runs` does the same when the `tensorboard` command is installed; the "TensorFlow installation not found" message is harmless.)


## 7. Tests
```bash
python -m pytest -m "not slow"
```

On CPU, in about a minute and a half. It covers the initial loss, causality, the KV cache (token by token and chunked), generation with and without the cache, the parameter formula, BPE round-trips, SFT masking, the LR schedule, bit-exact resumes of pre-training and SFT, distillation, the Kaggle state restore, token-file reuse, precision selection, the analysis plots, publishing, and an end-to-end `cpu_debug` run.

```bash
python -m pytest -m slow
```

This one needs network access: it loads the Hugging Face tokenizer and HellaSwag, and checks SmolLM2 parity against `transformers`.


## 8. Results
In short:
- **Pre-training works, at a small scale:** the 49M model reaches 1.133 bits per byte on unseen web text after 0.5B tokens and 4.2 h, without overfitting. SmolLM2-135M, with thousands of times more text, reaches 0.872. HellaSwag is still at chance level.
- **One pass of SFT teaches SmolLM2-135M to answer in the chat format:** it closes 58% of the gap to the official instruct model on chat replies, for a small loss on web text.
- **Distillation helps at equal tokens, not at equal compute:** the teacher's cost is better spent on training the student on more text.

Everything was measured on one Kaggle T4, in the executed notebooks 01 to 05, except the lines marked *on paper*, which `python -m tdllm.train.sizing` computes before training. Each figure sits next to what it shows; the figures come from notebook 05, the SFT curves from the checkpoints of 03.

### Sizing and speed
| | `from_scratch` (01) | `fineweb_t4` (02) |
|---|---|---|
| Parameters | 9.84M | 48.77M |
| Embedding / attention / feed-forward | 4.0% / 24.0% / 72.0% | 51.6% / 12.9% / 35.5% |
| Vocabulary | 1,024 (from-scratch BPE) | 49,152 (SmolLM2) |
| Bytes of text per token | 2.60 | 4.51 |
| Training tokens | 24.6M | 500M |
| Tokens per parameter (Chinchilla: ≈ 20) | 2.5 | 10.3 |
| Compute per token, *on paper* | 66.1 MFLOPs (67.2 measured) | 342.9 MFLOPs |
| Compute of the whole run, *on paper* | 1.62 × 10¹⁵ FLOPs | 1.71 × 10¹⁷ FLOPs |
| Speed (median) | 93,600 tokens/s | 34,100 tokens/s |
| Share of the T4's peak used (MFU) | 9.5% | 18.0% |
| Training time, *on paper* at 30% MFU | 0.02 h | 2.44 h |
| Training time, measured | ≈ 0.07 h | 4.2 h, evaluations included |
| Memory: weights, gradients and optimizer, *on paper* | 0.16 GB | 0.78 GB |
| Memory: measured peak | 1.39 GB | 5.75 GB |

- **The 30% MFU assumption is optimistic on a T4:** the real run reached 18%, so it took about 1.7× the time planned on paper.
- **Half of the 49M model is its embedding table**, the price of a 49k vocabulary at this width.
- **Activations dominate the memory:** the measured peak is 7 to 9× the static part.

**What makes training faster** (01's model, batch 32 unless noted):

| Setting | Tokens/s | MFU | Speed-up |
|---|---|---|---|
| fp32 | 44,842 | 4.6% | 1× |
| mixed precision (fp16) | 103,682 | 10.5% | 2.3× |
| mixed precision, batch 128 | 110,193 | 11.2% | 2.5× |
| mixed precision + `torch.compile` | 197,821 | 20.1% | 4.4× |

### Pre-training
The training of `fineweb_t4` on 0.5B tokens: loss, bits per byte, generalization gap, gradient norm, update ratios and throughput.

<p align="center">
  <img src="docs/figures/pretraining_dashboard.png" width="85%" alt="The pre-training dashboard: loss, bits per byte, generalization gap, gradient norm, update ratios, throughput">
</p>

Validation loss, perplexity and bits per byte on held-out FineWeb-Edu, HellaSwag on 1,000 questions:

| Model | Parameters | Training tokens | Val loss | Perplexity | Bits per byte | HellaSwag |
|---|---|---|---|---|---|---|
| Uniform guess | | | 10.803 | 49,152 | 3.46 | 25% |
| Token frequencies only (unigram) | | | 7.491 | 1,792 | 2.40 | |
| `fineweb_t4`, trained here | 48.8M | 0.5B | 3.539 | 34.4 | 1.133 | 25.7% |
| SmolLM2-135M | 134.5M | ~2T | 2.724 | 15.2 | 0.872 | 40.4% |
| GPT-2 small, for reference | 124M | | | | | ≈ 29.5% |

The same 49M model with three data budgets (the first two runs are 04's baselines):

| Training tokens | Val loss | Bits per byte |
|---|---|---|
| 100M | 4.213 | 1.349 |
| 199M | 3.835 | 1.228 |
| 500M | 3.539 | 1.133 |

- **No overfitting:** the gap between validation and training loss ends at +0.001. More data should still help.
- **HellaSwag stays at chance level:** with 1,000 questions the standard error is about 1.4 points, so 25.7% cannot be told apart from 25%. The loss shows the progress, this benchmark does not at this size.
- **SmolLM2's loss depends on the context length:** 2.724 with windows of 1,024 tokens (this table, the same as `fineweb_t4`), 2.680 with 2,048 (the checks made during SFT and distillation, so the tables below).

What `fineweb_t4` writes after **"The capital of France is"**, as it trains (samples logged at each evaluation, shortened):

| Step | Val loss | Continuation |
|---|---|---|
| 0 | 10.89 | *ukary plantationssofarukaryinia lightweight atticrinkDiscovery socks sleepy […]* |
| 250 | 5.33 | *that the people of the country was the one of an estimated 1.7 million people, in the age of 10,000. […]* |
| 500 | 4.56 | *located in the midst of the United Kingdom. […]* |
| 1,000 | 4.02 | *the same as the capital of France. It is an important factor for the development of a sovereign country. […]* |
| 2,000 | 3.73 | ***Paris**. The first half-century French and an important French government […]* |
| 3,815 | 3.54 | ***Paris**, and the capital of France is one of the most powerful cities in the region. […]* |

Random tokens first, then English sentences, then the right answer. The text around it stays unreliable: at this size, the model writes better than it knows.

**Generation: the effect of temperature** (01's model):

| Temperature | Real words | Distinct word pairs | Repeated 4-grams |
|---|---|---|---|
| 0.0 | 99.2% | 34.9% | 52.4% |
| 0.5 | 97.7% | 83.9% | 1.7% |
| 0.8 | 95.8% | 96.4% | 0.0% |
| 1.0 | 93.8% | 97.9% | 0.0% |
| 1.3 | 75.4% | 100.0% | 0.0% |
| real web pages | 100.0% | 93.5% | 0.4% |

Between 0.5 and 0.8 the text is closest to real pages: below, it loops; above 1, words break down.

### Chat fine-tuning (SFT)
49,305 conversations, 34.9M tokens, 1,540 steps. Chat loss is measured on the replies of 492 held-out conversations, web text loss on FineWeb-Edu, HellaSwag on 500 questions (standard error ≈ 2 points).

| Model | Chat loss | Web text loss | HellaSwag |
|---|---|---|---|
| SmolLM2-135M, before → after | 1.614 → **1.281** | 2.680 → 2.820 (+0.141) | 39.4% → 40.4% |
| `fineweb_t4`, before → after | 3.219 → **2.215** | 3.539 → 4.005 (+0.465) | 24.8% → 27.0% |
| SmolLM2-135M-Instruct (official) | 1.038 | | 39.0% (1,000 questions) |

- **SFT closes 58% of the gap** between SmolLM2-135M and its official instruct version, with one pass over the data.
- **The weaker model forgets about 3× more** web text, and stays behind SmolLM2 *before* its SFT: fine-tuning teaches the format, not the missing knowledge.
- **The HellaSwag changes are within the noise.**

<table>
<tr>
<td width="480"><img src="docs/figures/sft_val_loss.png" width="480" alt="Loss on held-out chat replies during SFT, for SmolLM2-135M and fineweb_t4, with the official instruct model as a reference"></td>
<td>

**Loss on held-out chat replies during SFT:**
- **Most of the gain comes first:** both models drop fastest in the first 200 steps, then improve slowly to the end of the single pass.
- **SmolLM2-135M:** 1.614 → 1.281, 58% of the way to the official instruct model (dashed line).
- **`fineweb_t4`:** 3.219 → 2.215, still far above SmolLM2 *before* its SFT.

</td>
</tr>
</table>

The same question before and after SFT, from notebook 03 (replies shortened):

> **Give me three tips to sleep better.**

| Model | Reply |
|---|---|
| SmolLM2-135M, before SFT | *Give me a list of the best places to sleep.Northwest Given an opportunity, I would like you to come up with three different ways that we can help our community make it through this difficult time. […]* |
| SmolLM2-135M + SFT here | *Here are three tips to help improve your sleep: 1. Create a comfortable and quiet sleep environment. […] 2. Keep the bedroom dark and cool to promote relaxation and reduce stress. […] 3. Create a relaxing pre-sleep routine. […]* |
| `fineweb_t4` + SFT here | *1. Start by waking up early and gradually increase your body's temperature to 7-8-9 degrees. 2. Set a consistent bedtime schedule […] 3. Create a routine that promotes better sleep habits […]* |

The base model continues the text instead of answering. After SFT both models answer in the right form, but the small one makes facts up: SFT teaches the format, not the knowledge.

<table>
<tr>
<td width="480"><img src="docs/figures/sft_tradeoff.png" width="480" alt="Each model before and after SFT, placed by its bits per byte on web text and on chat replies"></td>
<td>

**Learning to chat against forgetting web text:** each arrow goes from a model before SFT to the same model after, in bits per byte so that different tokenizers compare. **Down** is better at chat replies, **right** is more web text forgotten.
- **SmolLM2-135M** (blue dot): the three SFT runs of 03 and 04 go down by 0.12–0.14 and right by only 0.02–0.03.
- **The official instruct model** goes further down (0.345) for a little more forgetting (0.887), after SFT and DPO on much more data.
- **`fineweb_t4`** (green cross): down by 0.36, but right by 0.14. The weaker model pays more forgetting for its gain.

</td>
</tr>
<tr>
<td width="480"><img src="docs/figures/sft_weight_change.png" width="480" alt="How much each weight matrix of SmolLM2-135M moved during each fine-tuning, layer by layer"></td>
<td>

**Where SFT acted in SmolLM2-135M:** each cell is one weight matrix, coloured by how much it moved relative to its size.
- **This project's SFT runs** move the weights by a few percent at most, mostly in the first layer (value, attention output and the first norm). The embedding moves by 2–5%.
- **The official instruct model** moved about 10% almost everywhere, and over 30% in the first layer's value and norm.

</td>
</tr>
<tr>
<td width="480"><img src="docs/figures/sft_weight_change_mine.png" width="480" alt="How much each weight matrix of fineweb_t4 moved during its SFT"></td>
<td>

**The same for `fineweb_t4`:** about 10% almost everywhere, up to about 17% in the first layer's value and attention output, and 28% for the embedding. A weaker model has to move much further to learn the same format.

</td>
</tr>
</table>

### Distillation
Notebook 04 asks whether a small model learns better from a bigger teacher than from the text alone, in a toy version, on FineWeb-Edu and during SFT. A diagram of one training step is in [`DISTILLATION.md`](DISTILLATION.md#the-core-loss-logit-distillation).

Pre-training the 49M student on FineWeb-Edu, with SmolLM2-135M as the teacher (loss 2.724 with the student's context length, the reference for the last column):

| Student | Tokens | Steps | Compute, *on paper* | Training time | Tokens/s | Val loss | Bits per byte | Gap to the teacher closed |
|---|---|---|---|---|---|---|---|---|
| baseline | 100M | 762 | 3.42 × 10¹⁶ | ≈ 0.7 h | 40,200 | 4.213 | 1.349 | |
| distilled (α 0.5, τ 1) | 100M | 762 | 6.82 × 10¹⁶ | ≈ 2.5 h | 11,000 | 4.103 | 1.313 | 7% |
| baseline, equal compute | 199M | 1,517 | 6.82 × 10¹⁶ | ≈ 1.4 h | 40,300 | **3.835** | **1.228** | 25% |

Training times are tokens divided by the median speed, without the evaluations. The toy version, a 1.4M student with 01's architecture as a 9.8M teacher (loss 2.868):

| Student | Steps | Val loss | Gap to the teacher closed |
|---|---|---|---|
| baseline | 1,500 | 3.267 | |
| distilled, α 0.5, τ 1 | 1,500 | 3.172 | 24% |
| distilled, α 0.5, τ 2 | 1,500 | 3.174 | 23% |
| distilled, α 0.5, τ 4 | 1,500 | 3.187 | 20% |
| distilled, α 0.9, τ 2 | 1,500 | 3.157 | 28% |
| distilled, α 1.0, τ 2 | 1,500 | 3.176 | 23% |
| baseline, equal compute | 4,794 | **3.037** | 58% |

And a shorter SFT of SmolLM2-135M (15,583 conversations), with SmolLM2-360M-Instruct (chat loss 0.785) as the teacher:

| SFT | Chat loss | Web text loss |
|---|---|---|
| plain | 1.341 | 2.680 → 2.765 (+0.085) |
| distilled | 1.321 | 2.680 → 2.759 (+0.079) |
| SmolLM2-135M-Instruct (official) | 1.030 | |

- **Distillation helps at equal tokens and loses at equal compute**, in the toy experiment and on FineWeb-Edu: the same budget is better spent on more text. It makes sense when the data is limited, not the compute.
- **Its real cost is higher than on paper:** 2.0× a plain step in FLOPs, but 3.6× in time, because the distilled run reaches only 11.6% MFU against 21%.
- **α and τ matter little here:** the five settings are within 0.03 of each other, from single runs.
- **The fair comparison is computed beforehand:** `tdllm.train.sizing` counts the teacher's forward pass. For `fineweb_t4_distill`, one step costs 1.99× a plain one, so the equal-compute baseline is `fineweb_t4` with `--set train.max_steps=7593`.
- **Checks of the loss (notebook 04, part 1):** a student identical to its teacher gives a KL of 0, masked positions are ignored, and the $\tau^2$ factor keeps the gradient at a similar size whatever $\tau$ is (0.059 → 0.044 for $\tau$ from 1 to 8, against 0.059 → 0.0007 without it).
- **What the toy teacher adds:** it guesses the true next token 38.6% of the time and hesitates, on average, between about 17 plausible tokens. The text gives one right answer per position; the teacher also says how plausible the others are.

<table>
<tr>
<td width="480"><img src="docs/figures/tensorboard.png" width="480" alt="TensorBoard with the four pre-training runs: bits per byte, generalization gap, HellaSwag and validation loss"></td>
<td>

**The four pre-training runs in TensorBoard:** the same 48.8M-parameter model, from random weights on FineWeb-Edu; only the training differs.
- **`fineweb_t4`:** the main run of notebook 02, 500M tokens.
- **`fw_baseline_100M`:** the baseline, 100M tokens.
- **`fw_distilled_100M`:** the same 100M tokens, with SmolLM2-135M as the teacher.
- **`fw_baseline_eqcompute_100M`:** no teacher, and the compute of the distilled run spent on more text instead (199M tokens).

</td>
</tr>
<tr>
<td width="480"><img src="docs/figures/runs_val_loss.png" width="480" alt="Validation loss of each pre-training run, by training tokens and by training compute"></td>
<td>

**The same runs, counted two ways:**
- **By tokens read** (left): at 100M tokens, the distilled student (green) is the lowest.
- **By compute** (right): the teacher's forward passes push it far to the right, and the baseline given the same compute (yellow) ends lower, 3.835 against 4.103.
- **The main run** (blue) still improves at 500M tokens: more text would still help.

</td>
</tr>
<tr>
<td width="480"><img src="docs/figures/distill_agreement.png" width="480" alt="Loss of the plain and the distilled student, and how often each makes the teacher's top guess"></td>
<td>

**Does the distilled student think more like its teacher?** On notebook 05's held-out sample, it makes the teacher's top guess more often (49.2% of positions against 47.1%), with a lower loss (4.23 against 4.34).

</td>
</tr>
<tr>
<td width="480"><img src="docs/figures/distill_loss_by_frequency.png" width="480" alt="Loss of the two students and the teacher, by how common the next token is"></td>
<td>

**Where distillation helps:** the loss split by how common the next token is (under each group, its share of all predictions).
- **Soft labels carry information about every token at every step,** so the gain should show on rare tokens, which the plain student sees too seldom.
- **That is what happens:** almost no gap on the 10 most common tokens, about 0.3 beyond the 10,000 most common.
- **The teacher** is far below on rare tokens: most of what is left to learn is there.

</td>
</tr>
</table>

### Inside the models
Notebook 05 looks inside `fineweb_t4` next to SmolLM2-135M.

**Attention: what the heads look at.** At each layer, every token chooses how much to read from each earlier token; the shares add up to 100%, and a token never sees what comes after it. A **head** is one independent way of making that choice, and each layer runs several in parallel: 64 heads in `fineweb_t4` (8 layers × 8), 270 in SmolLM2 (30 × 9). Both read *"The cat sat on the mat because the cat was tired."*

<table>
<tr>
<td width="480"><img src="docs/figures/attention_heads_mine.png" width="480" alt="fineweb_t4: share of each head's attention going to the first token, the previous token and itself"><br><img src="docs/figures/attention_heads_smollm2.png" width="480" alt="SmolLM2-135M: share of each head's attention going to the first token, the previous token and itself"></td>
<td>

**1. An overview of every head:** one cell per head, the share of its attention going to three simple places.
- **First token:** a parking spot. The softmax forces a head to put 100% of its attention somewhere, even when nothing is useful to it, and trained models learn to dump it on the first token (an *attention sink*).
- **Previous token:** the word just before, which glues word pieces together and builds pairs such as "the cat".
- **Itself:** the head keeps its own information.

A head light in all three does something less obvious.
- **`fineweb_t4`** (top): little parking, attention spread evenly, heads not very specialized after 0.5B tokens. One clear previous-token head (layer 6 head 2, about 90%).
- **SmolLM2** (bottom): from layer 2 on, almost every head parks most of the time and switches on only when its pattern appears, which is typical of a well-trained model. Previous-token heads sit mostly in the early layers. Layer 11 hardly parks at all.

</td>
</tr>
<tr>
<td width="480"><img src="docs/figures/attention_mine.png" width="480" alt="fineweb_t4, layer 7: where each token looks, head by head"></td>
<td>

**2. Detailed maps:** one triangle per head, one row per token; the dark cells show where that token looks. `fineweb_t4`'s last layer:
- **Head 4:** a clean previous-token head, a dark diagonal just below the main one.
- **Heads 1 and 3:** almost entirely parked (dark first column).
- **Head 2:** on the second "cat", it looks back at the first "cat": it finds the earlier copy of the same word.

</td>
</tr>
<tr>
<td width="480"><img src="docs/figures/attention_smollm2.png" width="480" alt="SmolLM2-135M, layer 17: head 5 is an induction head"></td>
<td>

**3. SmolLM2's strongest repetition head,** found among all 270: layer 17, head 5. On the second "cat", it puts **86%** of its attention on **"sat"**, the word that followed the first "cat". On every other row, it is parked.

This is an **induction head**: "the last time *cat* appeared, *sat* came next, so *sat* is a good guess now". Two heads work together:
1. An early previous-token head writes "the word before was *cat*" into the position of "sat".
2. This head, on the second "cat", looks for a position whose previous word was "cat", finds "sat", and copies it.

</td>
</tr>
</table>

Induction heads are the main way a model reuses what is already in its context (names, code variables, repeated phrases), and are thought to underlie in-context learning. SmolLM2 has a sharp one; `fineweb_t4` has the pieces (a previous-token head, a head that finds the earlier "cat") but no head this clean on this sentence. Two limits:
- **One sentence of 13 tokens:** the overview numbers are rough, and a head may do something else on other text.
- **Reading is not using:** high attention means a head reads from a token, not that the information matters for the prediction. Showing that takes switching the head off and measuring the loss.

<table>
<tr>
<td width="480"><img src="docs/figures/logit_lens_mine.png" width="480" alt="fineweb_t4: the most likely next token if the model stopped after each layer"><br><img src="docs/figures/logit_lens_smollm2.png" width="480" alt="SmolLM2-135M: the most likely next token if the model stopped after each layer"></td>
<td>

**Logit lens: at which layer does the answer appear?** Each block adds to the same running vector; applying the output layer after *every* block shows what the model would answer if it stopped there. The text is *"The capital of France is Paris. The capital of Italy is"*; read each column from the bottom (first layer) to the top (final answer).
- **`fineweb_t4`** (top): the early layers guess *the* and *not*. In the last column the final layer answers **Paris**: it copies the city from the context, and does not know Italy's capital.
- **SmolLM2** (bottom): the last column goes from a space to *city*, then *Florence*, then **Rome** in the last layer. The model first knows a city is coming, then an Italian one, then the right one.

The early guesses are approximate: the output layer was only trained to read the last layer.

</td>
</tr>
<tr>
<td width="480"><img src="docs/figures/loss_by_position_mine.png" width="480" alt="fineweb_t4: mean loss by position in the context"><br><img src="docs/figures/loss_by_position_smollm2.png" width="480" alt="SmolLM2-135M: mean loss by position in the context"></td>
<td>

**Does the model use long context?** The mean loss of a token by how many tokens came before it, on the same held-out text and tokenizer. The first tokens are hard to predict; later ones get easier if the model uses what came before.
- **Both models** gain the most within the first 64 tokens.
- **`fineweb_t4`** (top) flattens after about 256 tokens: 5.66 with one token of context, 3.53 at 256, 3.48 at 1,024.
- **SmolLM2** (bottom) keeps improving up to the end of its 512-token window here, down to 2.70.

</td>
</tr>
<tr>
<td width="480"><img src="docs/figures/calibration.png" width="480" alt="Calibration of the top guess, and how often each confidence occurs"></td>
<td>

**Calibration: does the model know when it knows?**
- **Left:** of all the predictions where the top guess got about 70%, is it right 70% of the time? Both models sit on the diagonal, within one point on average: their probabilities can be taken at face value.
- **Right:** how often each confidence occurs. SmolLM2 is above 90% sure for 11% of its predictions, against 7% for `fineweb_t4`. A better model is not better calibrated here, it is sure more often while staying calibrated.

</td>
</tr>
<tr>
<td width="480"><img src="docs/figures/tokenizers.png" width="480" alt="Bytes per token, parameters and bits per byte of four small models with different vocabularies"></td>
<td>

**Tokenizers:** one small model per vocabulary, same width, same text, judged in bits per byte of the same held-out text.
- **A bigger vocabulary packs more text per token** (2.01 → 4.62 bytes), **but its embedding table grows** (0.85M → 7.08M parameters).
- **SmolLM2's 49k tokens win** (1.98 bits per byte against 2.12–2.24), with 8× the parameters.
- **Among the from-scratch BPE vocabularies,** the smallest does best at this tiny size, but these are short single runs: a few hundredths is noise.

</td>
</tr>
</table>
