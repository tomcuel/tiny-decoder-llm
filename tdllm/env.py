"""Device / precision detection and Kaggle / local paths."""
import contextlib
import os
import shutil
import sys
import traceback
from dataclasses import dataclass

import torch

# Approximate dense peak FLOPS (bf16/fp16 tensor cores) for common GPUs, used for MFU
PEAK_FLOPS = {"H100": 989e12, "A100": 312e12, "L4": 121e12, "A10": 125e12,
              "V100": 125e12, "T4": 65e12, "4090": 165e12, "3090": 71e12}

# Kaggle: /kaggle/working is saved as the notebook version's output; a previous version's output,
# added to the notebook as an input, is mounted read-only under /kaggle/input.
KAGGLE_WORKING = "/kaggle/working"
KAGGLE_INPUT = "/kaggle/input"
STATE_DIRNAME = "tdllm_state"       # checkpoints, TensorBoard logs, token files


def detect_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def select_dtype(device, capability=None):
    """bf16 needs compute capability >= 8 (A100, L4, RTX 30xx+).

    Do not use torch.cuda.is_bf16_supported(): it returns True on a T4 (7.5), where bf16 is only
    emulated (slow, and skipped by torch.compile). Use fp16 + GradScaler there instead.
    """
    if device != "cuda":
        return torch.float32
    if capability is None:
        capability = torch.cuda.get_device_capability()
    return torch.bfloat16 if capability[0] >= 8 else torch.float16


def autocast_ctx(device, dtype):
    if device == "cuda" and dtype != torch.float32:
        return torch.autocast(device_type="cuda", dtype=dtype)
    return contextlib.nullcontext()


def gpu_name(device):
    return torch.cuda.get_device_name() if device == "cuda" else device


def peak_flops(name):
    return next((v for k, v in PEAK_FLOPS.items() if k in name), None)


@dataclass
class Env:
    device: str
    dtype: torch.dtype
    gpu_name: str
    peak_flops: float | None

    @property
    def autocast(self):
        # a fresh context each time: autocast objects are not re-entrant across nested uses
        return autocast_ctx(self.device, self.dtype)

    @property
    def is_cuda(self):
        return self.device == "cuda"


def setup(device=None):
    device = device or detect_device()
    dtype = select_dtype(device)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    name = gpu_name(device)
    return Env(device=device, dtype=dtype, gpu_name=name, peak_flops=peak_flops(name))


# ---------------------------------------------------------
# Kaggle persistence
# ---------------------------------------------------------
def in_kaggle():
    return "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def kaggle_interactive():
    """True in an interactive Kaggle session, False in a "Save & Run All" commit (no input())."""
    return os.environ.get("KAGGLE_KERNEL_RUN_TYPE") == "Interactive"


def state_root():
    """Persistent root on Kaggle (/kaggle/working/tdllm_state, saved as the version's output), else None."""
    return os.path.join(KAGGLE_WORKING, STATE_DIRNAME) if in_kaggle() else None


def _newest_mtime(root):
    return max((os.path.getmtime(os.path.join(d, f)) for d, _, fs in os.walk(root) for f in fs), default=0.0)


def find_previous_states(input_root=None, max_depth=4):
    """Every tdllm_state folder under /kaggle/input (outputs added as inputs), newest first."""
    input_root = input_root or KAGGLE_INPUT
    found = []
    for d, subdirs, _ in os.walk(input_root):
        if os.path.basename(d) == STATE_DIRNAME:
            found.append(d)
            subdirs.clear()
        elif d[len(input_root):].count(os.sep) >= max_depth:
            subdirs.clear()
    return sorted(found, key=_newest_mtime, reverse=True)


def find_previous_state(input_root=None, max_depth=4):
    """The newest tdllm_state folder under /kaggle/input, or None."""
    return next(iter(find_previous_states(input_root, max_depth)), None)


def copy_missing(src, dst):
    """Copy the files of src into dst, keeping the ones dst already has. Returns the number copied."""
    n = 0
    for d, _, files in os.walk(src):
        out = os.path.join(dst, os.path.relpath(d, src))
        os.makedirs(out, exist_ok=True)
        for f in files:
            if not os.path.exists(os.path.join(out, f)):
                shutil.copy2(os.path.join(d, f), os.path.join(out, f))
                n += 1
    return n


def restore_state(input_root=None, verbose=True):
    """On Kaggle, bring back the checkpoints, logs and token files of every output attached as an input.

    Several outputs can be attached (e.g. notebook 02's and 03's for the analysis notebook). They are
    copied newest first, and a file already present is kept, so for each file the newest copy wins.
    Idempotent: files already in /kaggle/working/tdllm_state (from this session) are kept.
    Returns the state root, or None outside Kaggle.
    """
    root = state_root()
    if root is None:
        return None
    os.makedirs(root, exist_ok=True)
    previous = find_previous_states(input_root)
    if not previous and verbose:
        print(f"no previous {STATE_DIRNAME} under {input_root or KAGGLE_INPUT}: starting fresh")
    for prev in previous:
        n = copy_missing(prev, root)
        if verbose:
            print(f"restored {n} files from {prev} -> {root}")
    return root


def default_ckpt_dir(run_name):
    root = state_root()
    return os.path.join(root, run_name) if root else f"checkpoints/{run_name}"


def resolve_ckpt(path):
    """Configs name checkpoints as checkpoints/<run_name>/best.pt: on Kaggle that run is in the state folder."""
    root, prefix = state_root(), "checkpoints/"
    if root and path.startswith(prefix) and not os.path.exists(path):
        return os.path.join(root, path[len(prefix):])
    return path


def runs_dir():
    """TensorBoard root: in the Kaggle state folder so the curves are saved with the checkpoints."""
    root = state_root()
    return os.path.join(root, "runs") if root else "runs"


def run_and_exit(main):
    """Run a command's main, then end the process at once, with its exit code.

    For the commands that can stream FineWeb-Edu (data.corpus, train.pretrain, eval.evaluate): Hugging Face's
    streaming can block Python's shutdown forever, so the command would print its results and never end. In a
    notebook cell that waits for it, that cost a whole Kaggle session once.
    """
    code = 0
    try:
        main()
    except SystemExit as e:   # argparse errors, --help, sys.exit(...)
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        if e.code is not None and not isinstance(e.code, int):
            print(e.code, file=sys.stderr)
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
