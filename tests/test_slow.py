"""Network tests (Hugging Face Hub). Run with: pytest -m slow"""
import pytest
import torch

pytestmark = pytest.mark.slow


def test_hf_tokenizer():
    from tdllm.tokenizer import HFTokenizer, load_tokenizer
    tok = HFTokenizer()
    text = "Photosynthesis converts light energy into chemical energy."
    assert tok.decode(tok.encode(text)) == text
    assert tok.vocab_size == 49152 and tok.EOS == tok.id("<|endoftext|>")
    assert tok.encode("<|im_start|>user\n")[0] == tok.IM_START
    assert tok.encode_batch([text, text]) == [tok.encode(text)] * 2
    assert load_tokenizer(tok.to_spec()).encode(text) == tok.encode(text)


def test_hellaswag_load():
    from tdllm.eval.hellaswag import load_hellaswag
    data = load_hellaswag(20)
    assert len(data) == 20 and len(data[0]["endings"]) == 4 and data[0]["label"] in range(4)
    assert data == load_hellaswag(20)   # shuffled with a fixed seed


def test_smollm2_parity():
    pytest.importorskip("transformers")
    from tdllm.hf_import import parity_check
    diff, same = parity_check("HuggingFaceTB/SmolLM2-135M")
    assert diff < 1e-2 and same


def test_hellaswag_scoring_smollm2():
    from tdllm.eval.hellaswag import hellaswag_acc, load_hellaswag
    from tdllm.hf_import import load_hf_llama
    from tdllm.tokenizer import HFTokenizer
    model, tok = load_hf_llama("HuggingFaceTB/SmolLM2-135M", context_len=512), HFTokenizer()
    acc = hellaswag_acc(model, tok, load_hellaswag(40))
    assert acc > 0.3   # SmolLM2-135M scores ≈ 40%


def test_smollm2_teacher_one_distilled_step():
    """SmolLM2-135M teaches a tiny student with the same tokenizer; 360M-Instruct shares that tokenizer."""
    from tdllm.config import DistillConfig, ModelConfig
    from tdllm.env import setup
    from tdllm.model import GPT
    from tdllm.tokenizer import HFTokenizer
    from tdllm.train.distill import check_compatible, load_teacher
    from tdllm.train.loop import make_scaler, train_step

    env = setup("cpu")
    teacher, t_tok = load_teacher(DistillConfig(teacher="HuggingFaceTB/SmolLM2-135M"), env, 64)
    tok = HFTokenizer("HuggingFaceTB/SmolLM2-135M")
    student = GPT(ModelConfig(vocab_size=tok.vocab_size, context_len=64, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2))
    check_compatible(t_tok, tok, teacher.cfg, student.cfg, 64)
    check_compatible(HFTokenizer("HuggingFaceTB/SmolLM2-360M-Instruct"), tok, teacher.cfg, student.cfg, 64)
    x = torch.tensor([tok.encode("The capital of France is Paris. The capital of Japan is Tokyo. " * 3)[:65]])
    out = train_step(student, student, student.configure_optimizer(1e-3, 0.0), make_scaler(env.dtype),
                     [(x[:, :-1], x[:, 1:])], env.autocast, 1.0, teacher, tau=1.0, alpha=0.5)
    assert out["kl"] > 0 and abs(out["ce"] - 10.8) < 1.0       # random student: CE ≈ ln(49152)
