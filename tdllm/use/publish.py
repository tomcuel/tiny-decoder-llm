"""Put a trained model on the Hugging Face Hub, and a Space (the web page of `use/app.py`) that runs it.

    hf auth login     # once, with a "write" token from https://huggingface.co/settings/tokens

    python -m tdllm.use.publish model --ckpt checkpoints/fineweb_t4/best.pt --repo <user>/tdllm-fineweb-t4
    python -m tdllm.use.publish model --ckpt checkpoints/sft_smoltalk/best.pt --repo <user>/tdllm-sft-smoltalk
    python -m tdllm.use.publish space --repo <user>/tiny-decoder-llm \\
        --complete <user>/tdllm-fineweb-t4 --chat <user>/tdllm-sft-smoltalk

The Space is then at https://huggingface.co/spaces/<user>/tiny-decoder-llm (it takes a few minutes to build).
Everything is public unless --private is given; a Space can only load a private model with a token secret.
`--dry-run` writes the files to a local folder and uploads nothing.
"""
import argparse
import os
import shutil
import tempfile

import torch

from ..train import checkpoint
from .generate import PUBLISHED_FILE

PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the tdllm folder
GITHUB = "https://github.com/tomcuel/tiny-decoder-llm"


def export(ckpt_path, out_path):
    """Keeps what inference needs: fp16 weights, model config, tokenizer, and a few facts for the model card.

    No optimizer or RNG state, so the file is about 6× smaller than a training checkpoint.
    """
    ck = checkpoint.load(ckpt_path)
    model = {k: v.half() if v.is_floating_point() else v for k, v in ck["model"].items()}
    history = ck.get("history") or {}
    val = (history.get("val/loss") or history.get("sft/val_loss") or [[None, None]])[-1][1]
    facts = {"step": ck.get("step"), "val_loss": val, "run_name": os.path.basename(os.path.dirname(os.path.abspath(ckpt_path)))}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save({"model": model, "model_config": ck["model_config"], "tokenizer": ck["tokenizer"], "facts": facts},
               out_path)
    return facts, ck["model_config"]


def model_card(repo, facts, model_config):
    val = f"{facts['val_loss']:.3f}" if facts.get("val_loss") is not None else "–"
    return f"""---
license: mit
library_name: pytorch
tags: [tiny-decoder-llm, llama, from-scratch]
---
# {repo.split("/")[-1]}

A Llama-style decoder trained with [tiny-decoder-llm]({GITHUB}) (run `{facts.get("run_name")}`, step {facts.get("step")}).

| d_model | layers | heads (KV) | context | vocabulary | val loss |
|---|---|---|---|---|---|
| {model_config["d_model"]} | {model_config["n_layers"]} | {model_config["n_heads"]} ({model_config["n_kv_heads"]}) | {model_config["context_len"]} | {model_config["vocab_size"]} | {val} |

`{PUBLISHED_FILE}` holds the fp16 weights, the model config and the tokenizer. With the repository's code:

```bash
python -m tdllm.use.generate --model {repo} "The capital of France is"
python -m tdllm.use.chat --model {repo}          # for a model fine-tuned to chat
```
"""


def stage_space(folder, complete=None, chat=None, title="tiny-decoder-llm"):
    """Writes the Space's files: app.py, requirements.txt, README.md (its settings), and a copy of tdllm/."""
    import gradio
    os.makedirs(folder, exist_ok=True)
    shutil.copytree(PACKAGE, os.path.join(folder, "tdllm"), dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.md"))
    with open(os.path.join(folder, "app.py"), "w") as f:
        f.write(f"from tdllm.use.app import build\n\nbuild(complete={complete!r}, chat={chat!r}).launch()\n")
    with open(os.path.join(folder, "requirements.txt"), "w") as f:   # gradio comes with the Space
        f.write("--extra-index-url https://download.pytorch.org/whl/cpu\ntorch\nnumpy\npyyaml\ntokenizers\n"
                "huggingface_hub\nsafetensors\n")
    with open(os.path.join(folder, "README.md"), "w") as f:
        f.write(f"---\ntitle: {title}\nemoji: 🦙\ncolorFrom: blue\ncolorTo: indigo\nsdk: gradio\n"
                f"sdk_version: {gradio.__version__}\napp_file: app.py\npinned: false\nlicense: mit\n---\n\n"
                f"Try the models of [tiny-decoder-llm]({GITHUB}): continue a text, or chat.\n")
    return folder


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    m = sub.add_parser("model", help="upload a checkpoint as a model repo")
    m.add_argument("--ckpt", required=True)
    m.add_argument("--repo", required=True, help="<user>/<name>")
    s = sub.add_parser("space", help="create or update the Space running the web page")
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
        facts, model_config = export(args.ckpt, os.path.join(folder, PUBLISHED_FILE))
        with open(os.path.join(folder, "README.md"), "w") as f:
            f.write(model_card(args.repo, facts, model_config))
    else:
        stage_space(folder, args.complete, args.chat)
    if args.dry_run:
        print(f"files written to {folder}, nothing uploaded")
        return

    from huggingface_hub import HfApi
    api, kind = HfApi(), "model" if args.what == "model" else "space"
    api.create_repo(args.repo, repo_type=kind, private=args.private, exist_ok=True,
                    **({"space_sdk": "gradio"} if kind == "space" else {}))
    api.upload_folder(folder_path=folder, repo_id=args.repo, repo_type=kind,
                      commit_message=f"upload from tiny-decoder-llm ({args.what})")
    shutil.rmtree(folder)
    print(f"https://huggingface.co/{'spaces/' if kind == 'space' else ''}{args.repo}")


if __name__ == "__main__":
    main()
