# `notebooks/`

All the notebooks run on Kaggle.

| Notebook | What it does |
|---|---|
| [`01_from_scratch.ipynb`](01_from_scratch.ipynb) | Every stage on a small scale, with explanations: tokenizer, data, model, sizing, training, generation, SFT |
| [`02_pretrain.ipynb`](02_pretrain.ipynb) | Launches the real pre-training (`fineweb_t4`), then evaluates it |
| [`03_sft_chat.ipynb`](03_sft_chat.ipynb) | Loads SmolLM2-135M, fine-tunes it into a chat assistant, compares it with the official one, applies the same SFT to 02's model when its output is attached, and ends with a chat |
| [`04_distillation.ipynb`](04_distillation.ipynb) | Does a student learn better from a teacher? A small test, then the real runs |
| [`05_analysis.ipynb`](05_analysis.ipynb) | Looks inside the trained models of 02, 03 and 04: run comparison, attention, layer-by-layer predictions, calibration, what SFT changed, what distillation changed, tokenizers; saves the main figures in `tdllm_state/figures/` for the main README |
| [`reference/`](reference) | The original notebooks, kept unchanged, including the Shakespeare versions |

The first cell of each notebook clones the repository from GitHub and brings back the saved files of every output attached as an input (`restore_state`): the previous version of the same notebook, or other notebooks' outputs, as 05 needs.

To run one: **Save & Run All (Commit)**, then attach that version's output as an input to continue (details in the main [README](../README.md#kaggle)).
