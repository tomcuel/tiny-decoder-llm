"""Analysis of trained models, for any checkpoint or HF model (see notebooks/05_analysis.ipynb).

| Question                                         | Compute              | Show               |
|--------------------------------------------------|----------------------|--------------------|
| Which run is better, per token and per FLOP?     | load_run             | plot_runs          |
| Which words surprise the model?                  | token_surprise       | surprise_html      |
| What does each attention head look at?           | attention_maps       | plot_attention, plot_head_summary |
| At which layer does the prediction appear?       | logit_lens           | plot_logit_lens    |
| Does it use long context?                        | predictions          | plot_loss_by_position |
| Is it right as often as it claims?               | predictions          | plot_calibration   |
| What did fine-tuning change in the weights?      | weight_change        | plot_weight_change |
| Did it learn to chat, and forget web text?       | chat_bits_per_byte, text_bits_per_byte | plot_tradeoff |
| Is a distilled student closer to its teacher?    | predictions, agreement | plot_bars        |
| Which tokens does distillation help: rare ones?  | frequency_groups, loss_by_frequency | plot_loss_by_frequency |
| Which vocabulary size compresses text best?      | text_bits_per_byte   | plot_tokenizers    |

Every plot function returns its figure, and saves it when given a `path`.
The training curves of a single run are in train/monitor.py: plot_dashboard.
"""
import html
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from ..config import DistillConfig, ModelConfig
from ..model import apply_rope
from ..train.sizing import flops_per_token

# colour-blind-safe categorical order (one colour per run or model), and a one-hue ramp for magnitudes
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUES = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


# ---------------------------------------------------------
# Figure helpers
# ---------------------------------------------------------
def _figure(rows=1, cols=1, size=(7, 4), **kw):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(rows, cols, figsize=size, layout="constrained", **kw)
    return fig, ax


def _style(ax, title="", xlabel="", ylabel="", grid="both"):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=MUTED); ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom"); spine.set_color("#bdbdbd")
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)


def _done(fig, path=None, show=True):
    """In a notebook with show=True the figure appears once (it is closed, so not drawn twice)."""
    import matplotlib.pyplot as plt
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fig.savefig(path, dpi=130, facecolor="white")
    if show:
        plt.show()
    plt.close(fig)
    return fig


def _blues():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("tdllm_blues", BLUES)


def _label(text, width=12):
    """A token as a one-line label: spaces and newlines made visible, `$` escaped for matplotlib."""
    text = text.replace("\n", "⏎").replace("\t", "⇥").replace("�", "?")
    text = ("·" + text[1:]) if text.startswith(" ") else text
    text = "".join(c if c == " " or (c.isprintable() and not c.isspace()) else "␣" for c in text)   # e.g. non-breaking space
    text = text if len(text) <= width else text[: width - 1] + "…"
    return text.replace("$", r"\$")


# ---------------------------------------------------------
# 1. Comparing runs
# ---------------------------------------------------------
def load_run(path):
    """History of a checkpoint + what one training step costs, so runs can be compared per token or per FLOP.

    `flops_per_token` includes the frozen teacher when the run was distilled."""
    from ..train import checkpoint, distill
    ck = checkpoint.load(path)
    mcfg, cfg = ModelConfig(**ck["model_config"]), ck["config"]
    run = {"history": ck["history"], "step": ck["step"], "model_config": mcfg}
    if not any(k.startswith("sft/") for k in ck["history"]):
        tc, dc = cfg["train"], DistillConfig(**cfg["distill"])
        teacher = distill.teacher_model_config(dc) if dc.teacher else None
        run["tokens_per_step"] = tc["batch_size"] * tc["grad_accum"] * mcfg.context_len
        run["flops_per_token"] = flops_per_token(mcfg, teacher)
    return run


def plot_runs(runs, metric="val/loss", title=None, ylabel=None, skip_first=True, references=None, path=None, show=True):
    """runs: {name: load_run(...)}. Pre-training runs: one panel per token seen, one per FLOP spent.

    Two runs can rank differently in the two panels: a teacher or a bigger model costs more per token.
    SFT runs (metric "sft/val_loss") get a single panel, by step.
    references: {label: value}, drawn as dashed horizontal lines (e.g. another model's final loss)."""
    by_step = any("tokens_per_step" not in r for r in runs.values())
    if by_step:
        units = [("training step", lambda r: 1)]
    else:
        flops = max(r["step"] * r["tokens_per_step"] * r["flops_per_token"] for r in runs.values())
        unit, size = next((u for u in [("exaFLOPs", 1e18), ("petaFLOPs", 1e15)] if flops >= u[1]), ("teraFLOPs", 1e12))
        units = [("training tokens (millions)", lambda r: r["tokens_per_step"] / 1e6),
                 (f"training compute ({unit})", lambda r: r["tokens_per_step"] * r["flops_per_token"] / size)]
    fig, axes = _figure(1, len(units), size=(6.2 * len(units), 4), sharey=True, squeeze=False)
    for ax, (xlabel, scale) in zip(axes[0], units):
        for i, (name, r) in enumerate(runs.items()):
            points = r["history"].get(metric, [])
            if skip_first and len(points) > 2:        # the untrained model would flatten every curve
                points = [p for p in points if p[0] > 0]
            ax.plot([s * scale(r) for s, _ in points], [v for _, v in points], color=COLORS[i % len(COLORS)],
                    marker=MARKERS[i % len(MARKERS)], ms=5, mec="white", mew=0.8, lw=2, label=name)
        for label, value in (references or {}).items():
            ax.axhline(value, color=MUTED, ls="--", lw=1.2)
            ax.annotate(label, (0.99, value), xycoords=("axes fraction", "data"), xytext=(0, 4),
                        textcoords="offset points", ha="right", fontsize=9, color=MUTED)
        _style(ax, "by " + xlabel.split(" (")[0], xlabel, (ylabel or metric) if ax is axes[0][0] else "")
    if len(runs) > 1:
        axes[0][0].legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(title or f"{metric} of each run", x=0.01, ha="left", color=INK)
    return _done(fig, path, show)


# ---------------------------------------------------------
# 2. Surprise: the loss of every token of a text
# ---------------------------------------------------------
@torch.no_grad()
def _logits(model, ids):
    """All-position logits, fp32 on the model's device. ids: list or (B, T) tensor."""
    ids = torch.as_tensor(ids, device=next(model.parameters()).device)
    model.eval()
    return model(ids[None] if ids.dim() == 1 else ids, all_logits=True)[0].float()


def _encode(model, tok, text, start=True):
    """Token ids, starting with the end-of-document token (what precedes every document in training)."""
    ids = ([tok.EOS] if start else []) + tok.encode(text)
    return ids[: model.cfg.context_len]


def token_surprise(model, tok, text, top=3):
    """[(token, bits, [(candidate, probability), ...])] for each token given the ones before it.

    bits = -log2 P(token): 1 bit = expected with probability 1/2, 10 bits = 1/1000."""
    ids = _encode(model, tok, text)
    logp = _logits(model, ids)[0, :-1].log_softmax(-1)
    bits = -logp.gather(1, torch.tensor(ids[1:], device=logp.device)[:, None])[:, 0] / math.log(2)
    best_p, best_i = logp.exp().topk(top, dim=-1)
    return [(tok.decode([t]), b, [(tok.decode([i]), p) for i, p in zip(row_i, row_p)])
            for t, b, row_i, row_p in zip(ids[1:], bits.tolist(), best_i.tolist(), best_p.tolist())]


def surprise_html(rows, title="", max_bits=12):
    """Text shaded by surprise (darker = less expected); hover a token for the model's own guesses."""
    spans = []
    for token, bits, guesses in rows:
        level = min(len(BLUES) - 1, int(bits / max_bits * len(BLUES)))
        ink = "#ffffff" if level >= 5 else INK
        tip = f"{bits:.1f} bits | expected: " + ", ".join(f"{g!r} {p:.0%}" for g, p in guesses)
        shown = html.escape(token).replace("\n", "⏎<br>")
        spans.append(f'<span title="{html.escape(tip, quote=True)}" style="background:{BLUES[level]};color:{ink};'
                     f'padding:1px 0;border-radius:2px;white-space:pre-wrap">{shown}</span>')
    n_bytes = sum(len(t.encode("utf-8")) for t, _, _ in rows)
    total = sum(b for _, b, _ in rows)
    legend = "".join(f'<span style="background:{c};display:inline-block;width:18px;height:10px"></span>' for c in BLUES)
    return (f'<div style="background:#ffffff;color:{INK};padding:12px;font-family:sans-serif;line-height:1.9">'
            f'<div><b>{html.escape(title)}</b> {total / max(1, len(rows)):.1f} bits per token, '
            f'{total / max(1, n_bytes):.2f} bits per byte</div>'
            f'<div style="font-size:12px;color:{MUTED}">expected {legend} surprising ({max_bits}+ bits)</div>'
            f'<div style="font-size:15px;margin-top:6px">{"".join(spans)}</div></div>')


def show_surprise(model, tok, text, title=""):
    """Displays surprise_html in a notebook."""
    from IPython.display import HTML, display
    display(HTML(surprise_html(token_surprise(model, tok, text), title)))


# ---------------------------------------------------------
# 3. Attention maps
# ---------------------------------------------------------
@torch.no_grad()
def attention_maps(model, tok, text):
    """(tokens, weights) with weights (layers, heads, T, T): row = the token looking, column = the token seen.

    The model uses a fused attention kernel that never exposes its weights, so they are recomputed
    here from the input of every attention layer."""
    ids = _encode(model, tok, text)
    maps = []

    def record(attn, args):
        x, cos, sin = args[:3]
        B, T, _ = x.shape
        q = attn.q_proj(x).view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
        k = attn.k_proj(x).view(B, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        k = k.repeat_interleave(attn.n_heads // attn.n_kv_heads, dim=1)
        scores = (q @ k.transpose(-2, -1)).float() / math.sqrt(attn.head_dim)
        future = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
        maps.append(scores.masked_fill(future, float("-inf")).softmax(-1)[0].cpu())

    hooks = [b.attn.register_forward_pre_hook(record) for b in model.blocks]
    try:
        _logits(model, ids)
    finally:
        for h in hooks:
            h.remove()
    return [tok.decode([i]) for i in ids], torch.stack(maps)


def head_scores(weights):
    """What each head does, averaged over the text. (layers, heads) arrays, each between 0 and 1:
    attention to the first token (a "nothing to look at" parking spot), to the previous token, to itself."""
    w = weights[:, :, 1:]                                         # the first token can only see itself
    T = weights.size(-1)
    rows = torch.arange(T - 1)
    return {"first token": w[..., 0].mean(-1).numpy(),
            "previous token": w[:, :, rows, rows].mean(-1).numpy(),
            "itself": w[:, :, rows, rows + 1].mean(-1).numpy()}


def plot_attention(tokens, weights, layer, heads=None, title=None, path=None, show=True):
    """One map per head of a layer. Colour scale from 0 to 1, the same in every panel."""
    heads = list(range(weights.size(1))) if heads is None else list(heads)
    cols = min(3, len(heads)); rows = math.ceil(len(heads) / cols)
    side = max(2.6, 0.19 * len(tokens))
    fig, axes = _figure(rows, cols, size=(side * cols + 1, side * rows + 0.5), squeeze=False, sharex=True, sharey=True)
    labels = [_label(t) for t in tokens]
    for ax in axes.flat[len(heads):]:
        ax.set_visible(False)
    for ax, h in zip(axes.flat, heads):
        im = ax.imshow(weights[layer, h].numpy(), cmap=_blues(), vmin=0, vmax=1)
        _style(ax, f"head {h}", grid=None)
        ax.spines["bottom"].set_visible(False)
        ax.set_xticks(range(len(tokens)), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(tokens)), labels, fontsize=7)
    for ax in axes.flat[max(0, len(heads) - cols):len(heads)]:
        ax.tick_params(labelbottom=True)
    fig.colorbar(im, ax=axes, shrink=0.6, label="attention weight").outline.set_visible(False)
    fig.suptitle(title or f"Layer {layer}: each row shows where that token looks", x=0.01, ha="left", color=INK)
    return _done(fig, path, show)


def plot_head_summary(weights, title="Share of attention going to…", path=None, show=True):
    """Layers x heads overview: finds the heads worth opening with plot_attention."""
    scores = head_scores(weights)
    L, H = weights.shape[:2]
    fig, axes = _figure(1, len(scores), size=(max(2.6, 0.33 * H) * len(scores) + 1, max(2.8, 0.2 * L + 1)), sharey=True)
    for ax, (name, s) in zip(axes, scores.items()):
        im = ax.imshow(s, cmap=_blues(), vmin=0, vmax=1, aspect="auto")
        _style(ax, name, "head", "layer" if ax is axes[0] else "", grid=None)
        ax.set_xticks(range(H)); ax.set_yticks(range(0, L, max(1, L // 10)))
    fig.colorbar(im, ax=axes, label="share of attention").outline.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    return _done(fig, path, show)


# ---------------------------------------------------------
# 4. Logit lens
# ---------------------------------------------------------
@torch.no_grad()
def logit_lens(model, tok, text):
    """What the model would predict if it stopped after each layer (final norm + output matrix applied there).

    Returns tokens, guess [layer][position] (strings) and prob (layers, T); row l = after block l."""
    ids = _encode(model, tok, text)
    states = []
    hooks = [b.register_forward_hook(lambda m, args, out: states.append(out)) for b in model.blocks]
    try:
        _logits(model, ids)
    finally:
        for h in hooks:
            h.remove()
    probs = torch.stack([model.lm_head(model.norm(s))[0].float().softmax(-1) for s in states])
    prob, best = probs.max(-1)
    return [tok.decode([i]) for i in ids], [[tok.decode([i]) for i in row] for row in best.tolist()], prob.cpu().numpy()


def plot_logit_lens(tokens, guess, prob, last=12, max_rows=12, title=None, path=None, show=True):
    """Cells: the most likely next token after each layer, shaded by its probability. Final layer on top."""
    L = len(guess)
    late = range(max(0, L - max_rows // 2), L)               # every late layer (that is where answers appear), a few early ones
    early = np.linspace(0, late[0], max_rows - len(late), endpoint=False) if late[0] else []
    rows = sorted({int(i) for i in early} | set(late), reverse=True)
    cols = range(max(0, len(tokens) - last), len(tokens))
    fig, ax = _figure(size=(0.95 * len(cols) + 1.6, 0.36 * len(rows) + 1.6))
    p = prob[np.ix_(rows, list(cols))]
    im = ax.imshow(p, cmap=_blues(), vmin=0, vmax=1, aspect="auto")
    for i, l in enumerate(rows):
        for j, t in enumerate(cols):
            ax.text(j, i, _label(guess[l][t], 10), ha="center", va="center", fontsize=8,
                    color="white" if p[i, j] > 0.55 else INK)
    _style(ax, title or "Most likely next token if the model stopped after each layer", "the model has just read…",
           "layer", grid=None)
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks(range(len(cols)), [_label(tokens[t]) for t in cols], rotation=35, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    fig.colorbar(im, ax=ax, label="probability").outline.set_visible(False)
    return _done(fig, path, show)


# ---------------------------------------------------------
# 5-6. Loss by position, calibration
# ---------------------------------------------------------
@torch.no_grad()
def predictions(model, data, n_windows=64, context_len=None, batch_size=4):
    """Every prediction on fixed consecutive windows of token ids (e.g. val.bin).

    (n_windows, T) arrays: loss (nats), confidence (probability of the top guess), correct (top guess right),
    guess (the top guess) and target (the true next token)."""
    T = min(context_len or model.cfg.context_len, model.cfg.context_len, len(data) - 1)
    n_windows = min(n_windows, (len(data) - 1) // T)
    device = next(model.parameters()).device
    out = {"loss": [], "confidence": [], "correct": [], "guess": [], "target": []}
    for start in range(0, n_windows, batch_size):
        rows = range(start, min(start + batch_size, n_windows))
        xy = torch.from_numpy(np.stack([np.asarray(data[r * T : r * T + T + 1], dtype=np.int64) for r in rows])).to(device)
        x, y = xy[:, :-1], xy[:, 1:]
        logits = _logits(model, x)
        conf, best = logits.softmax(-1).max(-1)
        out["loss"].append(F.cross_entropy(logits.transpose(1, 2), y, reduction="none").cpu())
        out["confidence"].append(conf.cpu())
        out["correct"].append((best == y).cpu())
        out["guess"].append(best.cpu())
        out["target"].append(y.cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def loss_by_position(loss):
    """Mean loss in position ranges that double in size (1, 2, 3-4, 5-8, ...): [(first, last, mean)]."""
    T, edges = loss.shape[1], [0, 1]
    while edges[-1] < T:
        edges.append(min(T, edges[-1] * 2))
    return [(a + 1, b, float(loss[:, a:b].mean())) for a, b in zip(edges, edges[1:])]


def plot_loss_by_position(preds, title="Loss by position in the context", path=None, show=True):
    """preds: {name: predictions(...)}. Still falling on the right = the model uses long context."""
    fig, ax = _figure(size=(7, 4))
    ticks = []
    for i, (name, p) in enumerate(preds.items()):
        bins = loss_by_position(p["loss"])
        ticks = max(ticks, [b for _, b, _ in bins], key=len)
        ax.plot([b for _, b, _ in bins], [v for *_, v in bins], color=COLORS[i % len(COLORS)],
                marker=MARKERS[i % len(MARKERS)], ms=6, mec="white", mew=1, lw=2, label=name)
    ax.set_xscale("log", base=2)
    _style(ax, title, "tokens of context available (up to)", "mean loss (nats per token)")
    ax.set_xticks(ticks, [str(t) for t in ticks]); ax.minorticks_off()
    if len(preds) > 1:
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    return _done(fig, path, show)


def calibration(confidence, correct, n_bins=10):
    """(rows, error): rows = [(mean confidence, accuracy, share of predictions)] per confidence bin;
    error = expected calibration error, the average gap |confidence - accuracy|."""
    confidence, correct = np.ravel(confidence).astype(np.float64), np.ravel(correct).astype(np.float64)
    which = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    rows = [(confidence[which == b].mean(), correct[which == b].mean(), (which == b).mean())
            for b in range(n_bins) if (which == b).any()]
    return rows, float(sum(abs(c - a) * n for c, a, n in rows))


def plot_calibration(preds, title="Calibration of the top guess", min_share=0.002, path=None, show=True):
    """Left: accuracy against confidence (on the diagonal = honest, below = overconfident).
    Right: how often each confidence occurs. Bins holding under `min_share` of the predictions are too noisy to draw."""
    fig, (ax, ax2) = _figure(1, 2, size=(11, 4.2))
    ax.plot([0, 1], [0, 1], color="#bdbdbd", lw=1)
    ax.text(0.97, 0.05, "grey diagonal = perfectly calibrated\nbelow it = overconfident", ha="right", fontsize=9, color=MUTED)
    for i, (name, p) in enumerate(preds.items()):
        rows, error = calibration(p["confidence"], p["correct"])
        c, m = COLORS[i % len(COLORS)], MARKERS[i % len(MARKERS)]
        kept = [r for r in rows if r[2] >= min_share]
        style = dict(color=c, marker=m, ms=7, mec="white", mew=1, lw=2)
        ax.plot([r[0] for r in kept], [r[1] for r in kept], label=f"{name}: average gap {error:.1%}", **style)
        ax2.plot([r[0] for r in rows], [r[2] for r in rows], label=name, **style)
    _style(ax, title, "confidence: probability given to the top guess", "how often that guess is right")
    _style(ax2, "How often each confidence occurs", "confidence", "share of predictions")
    from matplotlib.ticker import PercentFormatter
    for a in (ax, ax2):
        a.xaxis.set_major_formatter(PercentFormatter(1, 0)); a.yaxis.set_major_formatter(PercentFormatter(1, 0))
        a.set_xlim(0, 1)
    ax.set_ylim(0, 1); ax2.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    return _done(fig, path, show)


# ---------------------------------------------------------
# 7. Fine-tuning: what changed?
# ---------------------------------------------------------
MATRICES = [("attn.q_proj", "query"), ("attn.k_proj", "key"), ("attn.v_proj", "value"), ("attn.o_proj", "attn out"),
            ("ffn.w_gate", "gate"), ("ffn.w_up", "up"), ("ffn.w_down", "down"),
            ("attn_norm", "norm 1"), ("ffn_norm", "norm 2")]


@torch.no_grad()
def weight_change(base, tuned):
    """How far fine-tuning moved each weight matrix: ‖W_tuned − W_base‖ / ‖W_base‖.

    Returns {"layers": (n_layers, len(MATRICES)) array, "other": {embedding, final norm, output}}."""
    a, b = base.state_dict(), tuned.state_dict()
    rel = lambda k: ((b[k].float() - a[k].float()).norm() / a[k].float().norm().clamp_min(1e-12)).item()
    layers = np.array([[rel(f"blocks.{i}.{m}.weight") for m, _ in MATRICES] for i in range(base.cfg.n_layers)])
    other = {"embedding": rel("tok_emb.weight"), "final norm": rel("norm.weight")}
    if not base.cfg.tie_embeddings:
        other["output"] = rel("lm_head.weight")
    return {"layers": layers, "other": other}


def plot_weight_change(changes, title="How much fine-tuning moved each weight matrix", path=None, show=True):
    """changes: {name: weight_change(...)} -> one heatmap per model, layers from bottom (first) to top (last)."""
    names = list(changes)
    top = max(c["layers"].max() for c in changes.values())
    n_layers = next(iter(changes.values()))["layers"].shape[0]
    fig, axes = _figure(1, len(names), size=(4.2 * len(names) + 1.2, 0.16 * n_layers + 2.6), squeeze=False)
    for ax, name in zip(axes[0], names):
        c = changes[name]
        im = ax.imshow(c["layers"], cmap=_blues(), vmin=0, vmax=top, aspect="auto", origin="lower")
        _style(ax, name, "", "layer", grid=None)
        from matplotlib.ticker import MaxNLocator
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xticks(range(len(MATRICES)), [label for _, label in MATRICES], rotation=45, ha="right")
        other = ", ".join(f"{k} {v:.1%}" for k, v in c["other"].items())
        ax.set_xlabel(other, color=MUTED, fontsize=8)
    from matplotlib.ticker import PercentFormatter
    bar = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, format=PercentFormatter(1, 0))
    bar.set_label("relative change of the matrix", color=MUTED); bar.outline.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    return _done(fig, path, show)


@torch.no_grad()
def chat_bits_per_byte(model, tok, conversations, max_len=None):
    """Bits per byte of the assistant replies (and their end token), given the conversation before them.

    Comparable between tokenizers. conversations: lists of {"role", "content"} messages."""
    from ..data.conversations import encode_conversation
    max_len = min(max_len or model.cfg.context_len, model.cfg.context_len)
    bits, n_bytes = 0.0, 0
    for messages in conversations:
        ids, labels = encode_conversation(tok, messages, max_len)
        trained = [i for i, label in enumerate(labels) if label != -100]
        if not trained:
            continue
        logp = _logits(model, ids)[0].log_softmax(-1)
        targets = [labels[i] for i in trained]
        bits -= logp[torch.tensor(trained, device=logp.device), torch.tensor(targets, device=logp.device)].sum().item()
        n_bytes += len(tok.decode(targets).encode("utf-8"))
    return bits / math.log(2) / max(1, n_bytes)


def plot_tradeoff(points, base=None, title="Learning to chat vs forgetting web text", path=None, show=True):
    """points: {name: (web text bits per byte, chat replies bits per byte)}; lower is better on both axes.

    An arrow goes from `base` to every other model: down = better at chatting, right = forgot web text.
    `base` can also be {model: its own base}, for models fine-tuned from different starting points
    (models missing from it get no arrow)."""
    fig, ax = _figure(size=(7, 4.6))
    xs, ys = [x for x, _ in points.values()], [y for _, y in points.values()]
    pad_x, pad_y = (max(xs) - min(xs)) * 0.25 + 0.01, (max(ys) - min(ys)) * 0.15 + 0.01
    for i, (name, (x, y)) in enumerate(points.items()):
        start = base.get(name) if isinstance(base, dict) else base
        if start and start != name and start in points:
            bx, by = points[start]
            ax.annotate("", (x, y), (bx, by), arrowprops=dict(arrowstyle="-|>", color="#bdbdbd", lw=1.2,
                                                                shrinkA=7, shrinkB=7))
        ax.plot(x, y, marker=MARKERS[i % len(MARKERS)], ms=10, color=COLORS[i % len(COLORS)], mec="white", mew=1.2, ls="")
        ax.annotate(f"{name}\n{x:.3f} / {y:.3f}", (x, y), xytext=(8, 4), textcoords="offset points", fontsize=9, color=INK)
    ax.set_xlim(min(xs) - pad_x, max(xs) + pad_x * 2.5); ax.set_ylim(min(ys) - pad_y, max(ys) + pad_y)
    _style(ax, title, "web text: bits per byte (right = forgot more)", "chat replies: bits per byte (down = better)")
    return _done(fig, path, show)


# ---------------------------------------------------------
# 8. Distillation: closer to the teacher?
# ---------------------------------------------------------
def frequency_groups(data, vocab_size, edges=(10, 30, 100, 300, 1000, 3000, 10000)):
    """Group token ids by how common they are in `data` (token ids): [(label, set of ids)], most common first."""
    counts = np.bincount(np.asarray(data, dtype=np.int64), minlength=vocab_size)
    order = np.argsort(-counts, kind="stable")
    order = order[counts[order] > 0]
    bounds = [0, *[e for e in edges if e < len(order)], len(order)]
    names = []
    for a, b in zip(bounds, bounds[1:]):
        names.append((f"top {b:,}" if a == 0 else f"{a + 1:,}–{b:,}" if b < len(order) else f"{a + 1:,}+",
                      set(order[a:b].tolist())))
    return names


def loss_by_frequency(preds, groups):
    """Mean loss on the targets of each frequency group: [(label, mean loss, share of predictions)]."""
    target, loss = np.ravel(preds["target"]), np.ravel(preds["loss"])
    rows = []
    for label, ids in groups:
        mask = np.isin(target, list(ids))
        if mask.any():
            rows.append((label, float(loss[mask].mean()), float(mask.mean())))
    return rows


def plot_loss_by_frequency(preds, groups, title="Loss by how common the next token is", path=None, show=True):
    """preds: {name: predictions(...)} on the same windows and tokenizer. Left = common tokens, right = rare ones."""
    fig, ax = _figure(size=(7.5, 4.2))
    labels = []
    for i, (name, p) in enumerate(preds.items()):
        rows = loss_by_frequency(p, groups)
        labels = max(labels, [f"{r[0]}\n({r[2]:.0%})" for r in rows], key=len)
        ax.plot(range(len(rows)), [r[1] for r in rows], color=COLORS[i % len(COLORS)], marker=MARKERS[i % len(MARKERS)],
                ms=7, mec="white", mew=1, lw=2, label=name)
    ax.set_xticks(range(len(labels)), labels)
    _style(ax, title, "next token's rank by frequency (share of all predictions)", "mean loss (nats per token)")
    if len(preds) > 1:
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    return _done(fig, path, show)


def agreement(preds, reference):
    """Share of positions where two models (same windows) make the same top guess."""
    return float((np.asarray(preds["guess"]) == np.asarray(reference["guess"])).mean())


# ---------------------------------------------------------
# 9. Comparing tokenizers
# ---------------------------------------------------------
def text_bits_per_byte(model, tok, text):
    """Bits the model needs per byte of `text`: comparable between tokenizers, unlike the loss per token.

    The text is cut into windows of context_len tokens, like the validation loss."""
    ids = [tok.EOS] + tok.encode(text)
    T, total = model.cfg.context_len, 0.0
    for start in range(0, len(ids) - 1, T):
        window = ids[start : start + T + 1]
        logp = _logits(model, window[:-1])[0].log_softmax(-1)
        total -= logp.gather(1, torch.tensor(window[1:], device=logp.device)[:, None]).sum().item()
    return total / math.log(2) / len(text.encode("utf-8"))


def plot_tokenizers(rows, title="The same text, the same model width, different vocabularies", path=None, show=True):
    """rows: {name: {measure: value}}, one row per vocabulary (see plot_bars)."""
    return plot_bars(rows, title, path, show)


def plot_bars(rows, title="", path=None, show=True):
    """rows: {name: {measure: value}} -> one small bar chart per measure (they have different units)."""
    names, measures = list(rows), list(next(iter(rows.values())))
    fig, axes = _figure(1, len(measures), size=(3.4 * len(measures) + 1, 0.42 * len(names) + 1.5), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], measures):
        values = [rows[n][m] for n in names]
        ax.barh(range(len(names)), values, height=0.5, color=COLORS[0])
        for i, v in enumerate(values):
            ax.annotate(f"{v:,.2f}" if v < 100 else f"{v:,.0f}", (v, i), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK)
        _style(ax, m, grid=None)
        ax.set_xlim(0, max(values) * 1.22); ax.set_xticks([])
        ax.set_yticks(range(len(names)), names); ax.tick_params(axis="y", labelcolor=INK)
        ax.spines["bottom"].set_visible(False)
    axes[0][0].invert_yaxis()
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    return _done(fig, path, show)
