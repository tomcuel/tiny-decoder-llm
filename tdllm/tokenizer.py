"""Tokenizers with a common interface: the from-scratch byte-level BPE, or a Hugging Face `tokenizers` model.

Both expose: encode(text), encode_batch(texts), decode(ids), id(token), vocab_size, special
(token -> id), EOS, IM_START, IM_END, and to_spec() / load_tokenizer(spec) for checkpoints.
"""
import json
import re
from collections import Counter

# GPT-style pre-tokenizer: contractions | words | numbers (≤3 digits) | punctuation | whitespace
PRETOKENIZE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+| ?_+|\s+(?!\S)|\s+"""
)

# end of document, and the ChatML turn markers used by SFT
SPECIAL_TOKENS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
EOS_TOKEN, IM_START_TOKEN, IM_END_TOKEN = SPECIAL_TOKENS
DEFAULT_HF_REPO = "HuggingFaceTB/SmolLM2-135M"


class _Common:
    def id(self, token):
        i = self.special.get(token)
        assert i is not None, f"{token} not in vocabulary"
        return i

    @property
    def EOS(self):
        return self.id(EOS_TOKEN)

    @property
    def IM_START(self):
        return self.id(IM_START_TOKEN)

    @property
    def IM_END(self):
        return self.id(IM_END_TOKEN)

    def encode_batch(self, texts):
        return [self.encode(t) for t in texts]


class BPETokenizer(_Common):
    def __init__(self):
        self.merges = {}                                    # (id_a, id_b) -> new_id
        self.vocab = {i: bytes([i]) for i in range(256)}    # id -> bytes
        self.special = {}                                   # "<|...|>" -> id
        self._cache = {}

    @property
    def vocab_size(self):
        return len(self.vocab) + len(self.special)

    @property
    def name(self):
        return f"bpe{self.vocab_size}"

    @staticmethod
    def _merge(ids, pair, new_id):
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    # ---------------- training ----------------
    def train(self, text, vocab_size, special_tokens=SPECIAL_TOKENS, verbose=True):
        n_merges = vocab_size - 256 - len(special_tokens)
        assert n_merges >= 0

        # Count each distinct chunk once, weighted by frequency (huge speed-up)
        chunk_counts = Counter(PRETOKENIZE.findall(text))
        words = [list(c.encode("utf-8")) for c in chunk_counts]
        freqs = list(chunk_counts.values())

        for k in range(n_merges):
            pair_counts = Counter()
            for w, f in zip(words, freqs):
                for p in zip(w, w[1:]):
                    pair_counts[p] += f
            if not pair_counts:
                break

            best = max(pair_counts, key=pair_counts.get)
            new_id = 256 + k
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            words = [self._merge(w, best, new_id) if best[0] in w else w for w in words]

            if verbose and (k + 1) % 100 == 0:
                print(f"merge {k + 1}/{n_merges}: {self.vocab[new_id]!r} (count {pair_counts[best]})")

        for tok in special_tokens:
            self.special[tok] = len(self.vocab) + len(self.special)
        self._cache = {}
        return self

    # ---------------- encode / decode ----------------
    def _encode_chunk(self, chunk_bytes):
        ids = list(chunk_bytes)
        while len(ids) >= 2:
            # apply the earliest-learned merge available in this chunk
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = self._merge(ids, pair, self.merges[pair])
        return ids

    def encode(self, text, allow_special=True):
        if allow_special and self.special:
            pattern = "(" + "|".join(re.escape(s) for s in self.special) + ")"
            parts = re.split(pattern, text)
        else:
            parts = [text]

        ids = []
        for part in parts:
            if allow_special and part in self.special:
                ids.append(self.special[part])
                continue
            for chunk in PRETOKENIZE.findall(part):
                if chunk not in self._cache:
                    self._cache[chunk] = self._encode_chunk(chunk.encode("utf-8"))
                ids.extend(self._cache[chunk])
        return ids

    def decode(self, ids):
        inv_special = {v: k for k, v in self.special.items()}
        out = b"".join(inv_special[i].encode("utf-8") if i in inv_special else self.vocab[i] for i in ids)
        return out.decode("utf-8", errors="replace")

    # ---------------- save / load ----------------
    def to_dict(self):
        return {"merges": [[a, b, n] for (a, b), n in self.merges.items()], "special": self.special}

    @classmethod
    def from_dict(cls, d):
        tok = cls()
        for a, b, n in sorted(d["merges"], key=lambda m: m[2]):
            tok.merges[(a, b)] = n
            tok.vocab[n] = tok.vocab[a] + tok.vocab[b]
        tok.special = dict(d["special"])
        return tok

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def to_spec(self):
        return {"type": "bpe", "data": self.to_dict()}


class HFTokenizer(_Common):
    """Wraps a Rust `tokenizers.Tokenizer` from a Hugging Face repo (default: SmolLM2's 49k BPE)."""

    def __init__(self, repo=DEFAULT_HF_REPO):
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self.repo = repo
        self.t = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
        self.vocab_size = self.t.get_vocab_size()
        self.special = {t.content: i for i, t in self.t.get_added_tokens_decoder().items()}

    @property
    def name(self):
        return self.repo

    def encode(self, text):
        return self.t.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts):
        return [e.ids for e in self.t.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids):
        return self.t.decode(ids, skip_special_tokens=False)

    def id(self, token):
        i = self.t.token_to_id(token)
        assert i is not None, f"{token} not in vocabulary"
        return i

    def to_spec(self):
        return {"type": "hf", "repo": self.repo}


def load_tokenizer(spec):
    """Inverse of `tok.to_spec()`; also accepts an HF repo name or a path to a BPE .json file."""
    if isinstance(spec, str):
        return BPETokenizer.load(spec) if spec.endswith(".json") else HFTokenizer(spec)
    if spec["type"] == "bpe":
        return BPETokenizer.from_dict(spec["data"])
    return HFTokenizer(spec["repo"])
