"""Put a trained model on the Hugging Face Hub, and a free web page (a static Space) that runs it in the browser.

    hf auth login     # once, with a "write" token from https://huggingface.co/settings/tokens
    pip install "optimum-onnx[onnxruntime]" accelerate    # once, for the browser version of the models

    python -m tdllm.use.publish model --ckpt checkpoints/fineweb_t4/best.pt --repo <user>/tdllm-fineweb-t4
    python -m tdllm.use.publish model --ckpt checkpoints/sft_smoltalk/best.pt --repo <user>/tdllm-sft-smoltalk
    python -m tdllm.use.publish space --repo <user>/tiny-decoder-llm \\
        --complete <user>/tdllm-fineweb-t4 --chat <user>/tdllm-sft-smoltalk

A model repo gets:
    model.pt                    fp16 weights, model config and tokenizer, for tdllm (use.generate, use.chat)
    runs/<run>/                 the TensorBoard logs: the model page shows them in a "Training metrics" tab
    config.json, model.safetensors, tokenizer files      the same weights in Llama format, for `transformers`
    onnx/model.onnx             the same again for transformers.js: fp16 weights, fp32 computation
    README.md                   the model card

The last two need optimum and SmolLM2's tokenizer (the from-scratch BPE tokenizer has no tokenizer.json);
without them only tdllm's files are uploaded. Before uploading, the ONNX model is checked against tdllm on a
chat example: the same top token at every position.

The Space is the page of `use/web/` (index.html, app.js, worker.js) with `sdk: static`, which Hugging Face hosts
for free: the models run in the visitor's browser and nothing is computed on a server. It is then at
https://huggingface.co/spaces/<user>/tiny-decoder-llm. (`use/app.py` is the same page with Gradio, run locally:
a Gradio Space needs a PRO account.)

Everything is public unless --private is given (a static Space can't read a private model).
`--dry-run FOLDER` writes the files to a local folder and uploads nothing.
"""
import argparse
import glob
import json
import os
import shutil
import tempfile

import torch

from ..env import runs_dir
from ..train import checkpoint
from .generate import PUBLISHED_FILE, load_exported

GITHUB = "https://github.com/tomcuel/tiny-decoder-llm"
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
PAGE_FILES = ["index.html", "app.js", "worker.js"]
ONNX_INSTALL = 'pip install "optimum-onnx[onnxruntime]" accelerate'


# ---------------------------------------------------------------------------------------------
# For tdllm: model.pt, the logs, the model card
# ---------------------------------------------------------------------------------------------
def export(ckpt_path, out_path):
    """Keeps what inference needs: fp16 weights, model config, tokenizer, and a few facts for the model card.

    No optimizer or RNG state, so the file is about 6× smaller than a training checkpoint.
    """
    ck = checkpoint.load(ckpt_path)
    model = {k: v.half() if v.is_floating_point() else v for k, v in ck["model"].items()}
    history = ck.get("history") or {}
    val = (history.get("val/loss") or history.get("sft/val_loss") or [[None, None]])[-1][1]
    base = ck["config"]["sft"]["base"] if "sft/val_loss" in history else None      # fine-tuned from another model
    if base and base.endswith(".pt"):
        base = os.path.basename(os.path.dirname(base))          # a checkpoint of this project: its run name
    facts = {"step": ck.get("step"), "val_loss": val, "base": base,
             "run_name": os.path.basename(os.path.dirname(os.path.abspath(ckpt_path)))}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save({"model": model, "model_config": ck["model_config"], "tokenizer": ck["tokenizer"], "facts": facts},
               out_path)
    return facts, ck["model_config"]


def copy_logs(run_name, folder):
    """Copies the run's TensorBoard files to folder/runs/<run>/, where the Hub finds them. Returns how many."""
    files = glob.glob(os.path.join(runs_dir(), run_name, "events.out.tfevents.*"))
    if files:
        out = os.path.join(folder, "runs", run_name)
        os.makedirs(out, exist_ok=True)
        for f in files:
            shutil.copy2(f, out)
    return len(files)


def model_card(repo, facts, model_config, logs=False, browser=False):
    val = f"{facts['val_loss']:.3f}" if facts.get("val_loss") is not None else "–"
    base = facts.get("base")
    on_hub = base and "/" in base                # fine-tuned from a Hub model: credited, under its own license
    smollm = on_hub and base.startswith("HuggingFaceTB/SmolLM2")
    header = (("license: apache-2.0\n" if smollm else "") + f"base_model: {base}\n") if on_hub else "license: mit\n"
    tags = "tiny-decoder-llm, llama" + ("" if on_hub else ", from-scratch") + (", onnx, transformers.js" if browser else "")
    origin = f", fine-tuned to chat from `{base}`" if base else ""
    curves = "\nThe training curves are in the **Training metrics** tab (TensorBoard).\n" if logs else ""
    other = f"""
The same weights also load with `transformers`, and run in a browser with transformers.js (`onnx/model.onnx`):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
model, tok = AutoModelForCausalLM.from_pretrained("{repo}"), AutoTokenizer.from_pretrained("{repo}")
```
""" if browser else ""
    return f"""---
{header}library_name: pytorch
tags: [{tags}]
---
# {repo.split("/")[-1]}

A Llama-style decoder trained with [tiny-decoder-llm]({GITHUB}) (run `{facts.get("run_name")}`, step {facts.get("step")}){origin}.
{curves}
| d_model | layers | heads (KV) | context | vocabulary | val loss |
|---|---|---|---|---|---|
| {model_config["d_model"]} | {model_config["n_layers"]} | {model_config["n_heads"]} ({model_config["n_kv_heads"]}) | {model_config["context_len"]} | {model_config["vocab_size"]} | {val} |

`{PUBLISHED_FILE}` holds the fp16 weights, the model config and the tokenizer. With the repository's code:

```bash
python -m tdllm.use.generate --model {repo} "The capital of France is"
python -m tdllm.use.chat --model {repo}          # for a model fine-tuned to chat
```
{other}"""


# ---------------------------------------------------------------------------------------------
# For transformers and the browser: Llama format, then ONNX
# ---------------------------------------------------------------------------------------------
def browser_files(model_pt, folder):
    """Adds the Llama-format and ONNX files next to model.pt. Returns None, or why they were left out."""
    from ..hf_export import save_hf

    model, tok = load_exported(model_pt)
    if not getattr(tok, "repo", None):
        return "the from-scratch BPE tokenizer has no tokenizer.json, which transformers and transformers.js read"
    try:
        import optimum.exporters.onnx  # noqa: F401
    except ImportError:
        return f"optimum is not installed ({ONNX_INSTALL})"
    save_hf(model, folder, tok)
    export_onnx(folder)
    agree, kl = check_onnx(model, tok, folder)
    print(f"ONNX check: same top token as tdllm at {agree:.1%} of the positions, KL {kl:.5f}")
    assert agree > 0.99, "the ONNX model doesn't predict like tdllm's: nothing uploaded"
    return None


def export_onnx(folder):
    """onnx/model.onnx with a KV cache (what transformers.js expects), its large weights stored in fp16.

    Not a full fp16 model: SmolLM2's residual stream reaches ~22,700, and RMSNorm's x² then goes past fp16's
    65,504 on a GPU (empty replies). Nor int8: it changes 30% of the chat model's top predictions.
    Each fp32 weight W becomes an fp16 initializer and a node Cast(W_fp16) -> W, which ONNX Runtime folds when
    the model loads: half the download, and the computation stays fp32.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from optimum.exporters.onnx import main_export

    onnx_dir = os.path.join(folder, "onnx")
    main_export(folder, output=onnx_dir, task="text-generation-with-past", opset=18, device="cpu")
    for name in os.listdir(onnx_dir):             # optimum copies the config and tokenizer there too
        if name != "model.onnx":
            os.remove(os.path.join(onnx_dir, name))

    path = os.path.join(onnx_dir, "model.onnx")
    model = onnx.load(path)
    graph, casts = model.graph, []
    for init in list(graph.initializer):
        if init.data_type != TensorProto.FLOAT or np.prod(init.dims) < 1024:
            continue
        half = numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name + "_fp16")
        graph.initializer.remove(init)
        graph.initializer.append(half)
        casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT,
                                      name=init.name + "_to_fp32"))
    for node in reversed(casts):
        graph.node.insert(0, node)
    onnx.save(model, path)


@torch.no_grad()
def check_onnx(model, tok, folder):
    """(share of positions with the same top token, mean KL) of onnx/model.onnx against tdllm, on a chat example."""
    import numpy as np
    import onnxruntime as ort

    from .chat import DEFAULT_SYSTEM, chatml

    ids = chatml(tok, [{"role": "system", "content": DEFAULT_SYSTEM},
                       {"role": "user", "content": "Why is the sky blue? Explain it in one sentence."}])
    ids += tok.encode("The sky is blue because sunlight is scattered by the molecules of the air.")
    ref = model.float()(torch.tensor([ids]), all_logits=True)[0][0]

    cfg = model.cfg
    sess = ort.InferenceSession(os.path.join(folder, "onnx", "model.onnx"), providers=["CPUExecutionProvider"])
    empty = np.zeros((1, cfg.n_kv_heads, 0, cfg.head_dim), dtype=np.float32)
    feed = {"input_ids": np.array([ids]), "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
            "position_ids": np.arange(len(ids))[None]}
    for i in range(cfg.n_layers):
        feed[f"past_key_values.{i}.key"] = feed[f"past_key_values.{i}.value"] = empty
    names = {i.name for i in sess.get_inputs()}
    out = torch.from_numpy(sess.run(["logits"], {k: v for k, v in feed.items() if k in names})[0][0])

    p = ref.softmax(-1)
    agree = (out.argmax(-1) == ref.argmax(-1)).float().mean().item()
    kl = max((p * (p.log() - out.log_softmax(-1))).sum(-1).mean().item(), 0.0)
    return agree, kl


# ---------------------------------------------------------------------------------------------
# The Space: the static page
# ---------------------------------------------------------------------------------------------
def stage_space(folder, complete=None, chat=None, title="tiny-decoder-llm"):
    """Writes the Space's files: the page of use/web/, models.json (which repo each tab loads), README.md."""
    os.makedirs(folder, exist_ok=True)
    for name in PAGE_FILES:
        shutil.copy(os.path.join(PAGE, name), folder)
    with open(os.path.join(folder, "models.json"), "w") as f:
        json.dump({"complete": complete, "chat": chat}, f, indent=2)
    models = "".join(f"  - {m}\n" for m in (complete, chat) if m)
    with open(os.path.join(folder, "README.md"), "w") as f:
        f.write(f"---\ntitle: {title}\nemoji: 🦙\ncolorFrom: blue\ncolorTo: indigo\nsdk: static\n"
                f"app_file: index.html\npinned: false\nlicense: mit\nmodels:\n{models}---\n\n"
                f"Try the models of [tiny-decoder-llm]({GITHUB}): continue a text, or chat. They run in the "
                f"browser with transformers.js; nothing is sent to a server.\n")
    return folder


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    m = sub.add_parser("model", help="upload a checkpoint as a model repo")
    m.add_argument("--ckpt", required=True)
    m.add_argument("--repo", required=True, help="<user>/<name>")
    m.add_argument("--no-browser", action="store_true", help="only tdllm's files, no Llama format or ONNX")
    s = sub.add_parser("space", help="create or update the static Space")
    s.add_argument("--repo", required=True, help="<user>/<name>")
    s.add_argument("--complete", help="model repo for the 'Continue a text' tab")
    s.add_argument("--chat", help="model repo for the 'Chat' tab")
    for q in (m, s):
        q.add_argument("--private", action="store_true")
        q.add_argument("--dry-run", metavar="FOLDER", help="write the files here, upload nothing")
    args = p.parse_args(argv)
    if args.what == "space" and not (args.complete or args.chat):
        p.error("give a model repo to --complete, --chat, or both")

    folder = args.dry_run or tempfile.mkdtemp()
    if args.what == "model":
        model_pt = os.path.join(folder, PUBLISHED_FILE)
        facts, model_config = export(args.ckpt, model_pt)
        n_logs = copy_logs(facts["run_name"], folder)
        print(f"TensorBoard logs: {n_logs} file(s) from {os.path.join(runs_dir(), facts['run_name'])}")
        why_not = "--no-browser" if args.no_browser else browser_files(model_pt, folder)
        print("Llama format and ONNX: " + ("yes" if why_not is None else f"left out, {why_not}"))
        with open(os.path.join(folder, "README.md"), "w") as f:
            f.write(model_card(args.repo, facts, model_config, logs=n_logs > 0, browser=why_not is None))
    else:
        stage_space(folder, args.complete, args.chat)
    if args.dry_run:
        print(f"files written to {folder}, nothing uploaded")
        return

    from huggingface_hub import HfApi
    api, kind = HfApi(), "model" if args.what == "model" else "space"
    api.create_repo(args.repo, repo_type=kind, private=args.private, exist_ok=True,
                    **({"space_sdk": "static"} if kind == "space" else {}))
    api.upload_folder(folder_path=folder, repo_id=args.repo, repo_type=kind,
                      commit_message=f"upload from tiny-decoder-llm ({args.what})")
    shutil.rmtree(folder)
    print(f"https://huggingface.co/{'spaces/' if kind == 'space' else ''}{args.repo}")


if __name__ == "__main__":
    main()
