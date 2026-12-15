"""Configuration: dataclasses, YAML load/merge, CLI overrides."""
import argparse
import os
from dataclasses import asdict, dataclass, field, fields

import yaml


# ---------------------------------------------------------
# Model
# ---------------------------------------------------------
@dataclass
class ModelConfig:
    vocab_size: int = 1024     # 0 = take it from the tokenizer
    context_len: int = 256
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int = 2        # grouped-query attention (= n_heads -> standard MHA, = 1 -> MQA, 0 -> n_heads)
    ffn_mult: float = 8 / 3    # SwiGLU hidden size ≈ 8/3 · d_model (same params as a 4× ReLU FFN)
    ffn_hidden: int = 0        # set explicitly to match a pretrained checkpoint (0 = use ffn_mult)
    dropout: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True
    # Llama architecture only: RMSNorm, RoPE, SwiGLU, grouped-query attention, no biases

    def __post_init__(self):
        if self.n_kv_heads == 0:
            self.n_kv_heads = self.n_heads
        assert self.n_heads % self.n_kv_heads == 0, (self.n_heads, self.n_kv_heads)

    @property
    def head_dim(self):
        return self.d_model // self.n_heads

    @property
    def hidden_dim(self):
        """FFN hidden size: ffn_hidden if set, else ffn_mult · d_model rounded up to a multiple of 64."""
        return self.ffn_hidden or 64 * ((int(self.ffn_mult * self.d_model) + 63) // 64)


# ---------------------------------------------------------
# Data / training / SFT
# ---------------------------------------------------------
@dataclass
class DataConfig:
    name: str = "fineweb-edu"
    tokenizer: str = "hf"              # hf (SmolLM2's 49k) | bpe (from scratch, trained on a sample: small runs)
    hf_repo: str = "HuggingFaceTB/SmolLM2-135M"
    bpe_vocab_size: int = 1024
    train_tokens: int = 1_000_000      # 0 = the whole corpus (10B tokens)
    val_tokens: int = 50_000
    local_dir: str = ""                # "" = data/<name>-<tokenizer> (on Kaggle: inside /kaggle/working/tdllm_state)


# Fixed prompts sampled at every evaluation, to read the progress: a fact, an explanation, a story, a list
SAMPLE_PROMPTS = ("The capital of France is", "Photosynthesis is the process by which",
                  "Once upon a time, there was", "Three ways to save water are")
SAMPLE_QUESTIONS = ("What is the capital of France?", "Explain in one sentence why the sky is blue.",
                    "Give me three tips to sleep better.")


@dataclass
class TrainConfig:
    batch_size: int = 32
    grad_accum: int = 1                # effective batch = batch_size * grad_accum * context_len tokens
    max_steps: int = 0                 # 0 = derive from train_tokens
    train_tokens: int = 0              # 0 = every token in train.bin once
    max_lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 250
    log_interval: int = 25
    hellaswag_n: int = 0
    eval_tokens: int = 0               # 0 = 500k on GPU, 50k on CPU
    sample_prompts: list = field(default_factory=lambda: list(SAMPLE_PROMPTS))   # continued at every eval
    compile: bool = False
    max_hours: float = 0.0             # 0 = no time budget
    ckpt_dir: str = ""                 # "" = Kaggle state folder or ./checkpoints (see env.default_ckpt_dir)
    run_name: str = "pretrain"
    seed: int = 1337


@dataclass
class SFTConfig:
    base: str = "HuggingFaceTB/SmolLM2-135M"   # scratch checkpoint path (.pt) | HF repo
    batch_size: int = 4
    grad_accum: int = 8                        # target ≈ 32 conversations / optimizer step
    epochs: int = 1
    max_lr: float = 1e-4                       # ~10× lower than pre-training: adjust, don't overwrite
    warmup_steps: int = 100
    grad_clip: float = 1.0
    eval_every: int = 200
    log_interval: int = 20
    max_len: int = 1024
    n_examples: int = 50_000
    n_test: int = 500
    sample_questions: list = field(default_factory=lambda: list(SAMPLE_QUESTIONS))   # answered at every eval
    compare_repo: str = ""                     # e.g. HuggingFaceTB/SmolLM2-135M-Instruct
    hellaswag_n: int = 0
    max_hours: float = 0.0
    ckpt_dir: str = ""
    run_name: str = "sft"
    seed: int = 0


@dataclass
class DistillConfig:
    """Logit distillation from a frozen teacher (pre-training or SFT). teacher "" = off."""
    teacher: str = ""                          # checkpoint path (.pt) | HF repo; same tokenizer as the student
    alpha: float = 0.5                         # weight on KL(teacher ‖ student); 1 − alpha on the true-token CE
    tau: float = 1.0                           # temperature applied to both distributions
    teacher_dtype: str = "auto"                # auto (bf16 / fp16 on CUDA, fp32 elsewhere) | fp32


@dataclass
class RunConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    distill: DistillConfig = field(default_factory=DistillConfig)

    def to_dict(self):
        return asdict(self)


SECTIONS = {"model": ModelConfig, "data": DataConfig, "train": TrainConfig, "sft": SFTConfig,
            "distill": DistillConfig}


# ---------------------------------------------------------
# YAML + CLI overrides
# ---------------------------------------------------------
def _read_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _resolve(path, base_dir):
    if os.path.isabs(path) or os.path.exists(path):
        return path
    return os.path.normpath(os.path.join(base_dir, path))


def _check_keys(section, d):
    types = {f.name: f.type for f in fields(SECTIONS[section])}
    unknown = set(d) - set(types)
    if unknown:
        raise KeyError(f"unknown {section} keys: {sorted(unknown)}")
    # YAML 1.1 reads `1e-3` (no dot) as a string: coerce to the field's type
    for k, v in d.items():
        if isinstance(v, str) and types[k] in (int, float):
            d[k] = types[k](float(v)) if types[k] is int and not v.replace("_", "").isdigit() else types[k](v)
        elif types[k] is float and isinstance(v, int) and not isinstance(v, bool):
            d[k] = float(v)
        elif types[k] is list and isinstance(v, str):        # a single prompt
            d[k] = [v] if v else []


def parse_value(text):
    """`--set k=v` values are parsed as YAML: 512 -> int, 1e-3 -> float, true -> bool, foo -> str, empty -> ""."""
    if text == "":
        return ""
    value = yaml.safe_load(text)
    return text if value is None and text not in ("null", "~", "") else value


def load_config(path=None, overrides=()):
    """Defaults <- run YAML (whose `model:` may be a path to a model YAML) <- `section.key=value` overrides."""
    raw = {name: {} for name in SECTIONS}
    if path:
        run = _read_yaml(path)
        unknown = set(run) - set(SECTIONS)
        if unknown:
            raise KeyError(f"unknown config sections: {sorted(unknown)}")
        for name, section in run.items():
            if name == "model" and isinstance(section, str):            # model: ../model/llama_t4.yaml
                section = _read_yaml(_resolve(section, os.path.dirname(path)))
            raw[name].update(section or {})

    for item in overrides:
        key, _, value = item.partition("=")
        section, _, name = key.strip().partition(".")
        if section not in SECTIONS or not name:
            raise KeyError(f"override must look like section.key=value, got {item!r}")
        raw[section][name] = parse_value(value)

    for name, d in raw.items():
        _check_keys(name, d)
    return RunConfig(
        model=ModelConfig(**raw["model"]),
        data=DataConfig(**raw["data"]),
        train=TrainConfig(**raw["train"]),
        sft=SFTConfig(**raw["sft"]),
        distill=DistillConfig(**raw["distill"]),
    )


def save_config(cfg, path):
    with open(path, "w") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)


def add_config_args(parser):
    parser.add_argument("--config", default=None,
                        help="run YAML (configs/run/*.yaml), or 'auto' to pick one from the GPU")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config field, e.g. --set model.d_model=512 (repeatable)")
    return parser


def config_from_args(args):
    path = args.config
    if path == "auto":
        path = auto_config_path()
        print(f"auto config -> {path}")
    return load_config(path, args.overrides)


def parse_args(description, argv=None, extra=None):
    """Shared CLI: --config / --set, plus script-specific arguments added by `extra(parser)`."""
    parser = add_config_args(argparse.ArgumentParser(description=description))
    if extra:
        extra(parser)
    args = parser.parse_args(argv)
    return config_from_args(args), args


# ---------------------------------------------------------
# --config auto
# ---------------------------------------------------------
def auto_config_path(device=None):
    """The FineWeb run on a CUDA GPU (sized for Kaggle's 16 GB T4), the smoke test elsewhere."""
    if device is None:
        from .env import detect_device
        device = detect_device()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "configs", "run", "fineweb_t4.yaml" if device == "cuda" else "cpu_debug.yaml")
