# `tests/`

```bash
python -m pytest -m "not slow"     # about a minute, no internet needed
python -m pytest -m slow           # downloads SmolLM2 and HellaSwag
```

Everything runs on the CPU, with small models and fake text, so the tests are fast and need no download.

| File | Checks |
|---|---|
| [`conftest.py`](conftest.py) | Not tests: the shared helpers. Fake web text (`fake_corpus`), fake conversations, tiny models and configs. `corpus_dir` replaces the downloads with the fake text |
| [`test_tokenizer.py`](test_tokenizer.py) | The from-scratch BPE tokenizer: text comes back unchanged after encode and decode, special tokens, saving and loading |
| [`test_model.py`](test_model.py) | The model: starting loss $\approx \ln V$ for a vocabulary of $V$ tokens, no token sees the future, the KV cache gives the same result as recomputing, parameter and FLOP formulas |
| [`test_data.py`](test_data.py) | Token files: split into train and val, reuse, and a different tokenizer is never mixed in |
| [`test_chat_data.py`](test_chat_data.py) | SFT data: only the replies are trained on, truncation, batching |
| [`test_config_env.py`](test_config_env.py) | Configs load, `--set` works, precision choice per GPU, Kaggle save and restore, learning-rate schedule |
| [`test_checkpoint.py`](test_checkpoint.py) | Interrupt and resume gives exactly the same weights, and text samples don't change training |
| [`test_sft_chat.py`](test_sft_chat.py) | SFT resumes exactly, and the chat format and replies |
| [`test_distill.py`](test_distill.py) | The distillation loss and its limits, a mismatched teacher is refused, distilled runs resume exactly |
| [`test_plots.py`](test_plots.py) | The analysis figures: recomputed attention matches the model, surprise adds up to the loss, every figure draws |
| [`test_use.py`](test_use.py) | Generation stops where it should and is reproducible, a published file gives the same model, the training curves go with it, the model card, the Space's files |
| [`test_hf_export.py`](test_hf_export.py) | The export to Llama format is the reverse of the import: same logits after a round trip, and `transformers` loads it |
| [`test_e2e.py`](test_e2e.py) | Whole runs through the commands, as typed in a terminal |
| [`test_slow.py`](test_slow.py) | With internet: SmolLM2 loaded into the `GPT` class gives the same output as Hugging Face's, HellaSwag loads |

A good way to understand a function is to read its test: it shows the inputs and what must come out.
