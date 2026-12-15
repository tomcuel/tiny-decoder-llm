"""Logger (TensorBoard + in-memory history), the training dashboard plot and the table of text samples."""
import html
import os
from collections import defaultdict

from ..env import runs_dir

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pip install tensorboard
    SummaryWriter = None


class Logger:
    """history: metric -> [(step, value)], saved inside checkpoints so curves survive a resume.
    samples: [(step, {prompt: generated text})], saved in the checkpoint's "extra"."""

    def __init__(self, run_name, log_dir=None, history=None, samples=None):
        self.samples = list(samples or [])
        self.history = defaultdict(list)
        for k, v in (history or {}).items():
            self.history[k] = [tuple(sv) for sv in v]
        self.log_dir = log_dir or os.path.join(runs_dir(), run_name)
        self.tb = SummaryWriter(self.log_dir) if SummaryWriter else None

    def log(self, metrics, step):
        metrics = {k: float(v) for k, v in metrics.items() if v is not None}
        for k, v in metrics.items():
            self.history[k].append((step, v))
            if self.tb:
                self.tb.add_scalar(k, v, step)

    def sample(self, texts, step, quiet=False):
        """texts: {prompt: generated text}."""
        self.samples.append((step, dict(texts)))
        for prompt, text in texts.items():
            if self.tb:
                self.tb.add_text(f"samples/{prompt}", text, step)
            if not quiet:
                print(f"    [{prompt}] {' '.join(text.split())}")

    def close(self):
        if self.tb:
            self.tb.close()


def plot_dashboard(history, title="", unigram_loss=None, grad_clip=1.0, show=True, path=None):
    """2x3 figure: loss (+ unigram baseline), bits/byte, generalization gap,
    grad norm + LR, per-layer update ratios (log scale, 1e-3 guide), tokens/s."""
    import matplotlib.pyplot as plt

    h = history

    def series(key):
        return [s for s, _ in h.get(key, [])], [v for _, v in h.get(key, [])]

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(title)

    ax[0, 0].plot(*series("train/loss"), alpha=0.4, label="train (batch)")
    ax[0, 0].plot(*series("train/eval_loss"), label="train (eval)")
    ax[0, 0].plot(*series("val/loss"), label="val")
    if unigram_loss is not None:
        ax[0, 0].axhline(unigram_loss, ls="--", c="gray", label="unigram baseline")
    if h.get("val/teacher_loss"):
        ax[0, 0].axhline(h["val/teacher_loss"][0][1], ls=":", c="green", label="teacher (distillation)")
    ax[0, 0].set_title("loss"); ax[0, 0].legend()

    ax[0, 1].plot(*series("val/bits_per_byte"))
    ax[0, 1].set_title("val bits per byte")

    ax[0, 2].plot(*series("val/generalization_gap"))
    ax[0, 2].axhline(0, c="gray", lw=0.5)
    ax[0, 2].set_title("generalization gap (val − train)")

    ax[1, 0].plot(*series("grad_norm"))
    ax[1, 0].axhline(grad_clip, ls="--", c="red", label="clip")
    ax2 = ax[1, 0].twinx(); ax2.plot(*series("lr"), c="orange", alpha=0.6)
    ax[1, 0].set_title("grad norm (blue) / lr (orange)"); ax[1, 0].legend()

    for k in sorted(h):
        if k.startswith("update_ratio/") and k != "update_ratio/mean":
            ax[1, 1].plot(*series(k), label=k.split("/")[1], alpha=0.8)
    ax[1, 1].axhline(1e-3, ls="--", c="gray")
    ax[1, 1].set_yscale("log"); ax[1, 1].set_title("update / weight ratio"); ax[1, 1].legend(fontsize=7)

    ax[1, 2].plot(*series("perf/tokens_per_s"))
    ax[1, 2].set_title("tokens / s")

    for a in ax.flat:
        a.grid(alpha=0.3); a.set_xlabel("step")
    plt.tight_layout()
    if path:
        fig.savefig(path, dpi=100)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def samples_html(samples, max_rows=8):
    """One row per evaluation, one column per prompt. Long runs: evenly spaced rows, always the first and the last."""
    n = min(len(samples), max_rows)
    rows = [samples[round(i * (len(samples) - 1) / max(1, n - 1))] for i in range(n)]
    prompts = list(dict.fromkeys(p for _, texts in rows for p in texts))
    cell = 'style="text-align:left;vertical-align:top;padding:8px;border-bottom:1px solid #e6e6e6"'
    head = "".join(f"<th {cell}>{html.escape(p)}</th>" for p in prompts)
    body = "".join(f"<tr><th {cell}>{step}</th>" + "".join(
        f"<td {cell}>{html.escape(' '.join(texts.get(p, '').split()))}</td>" for p in prompts) + "</tr>" for step, texts in rows)
    return (f'<table style="background:#ffffff;color:#191919;font-size:13px;border-collapse:collapse;table-layout:auto">'
            f"<tr><th {cell}>step</th>{head}</tr>{body}</table>")


def show_samples(ck, max_rows=8):
    """Displays in a notebook the texts generated during training. ck: a loaded checkpoint (latest.pt has them all)."""
    from IPython.display import HTML, display
    display(HTML(samples_html(ck["extra"].get("samples", []), max_rows)))
