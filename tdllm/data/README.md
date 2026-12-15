# `tdllm/data/`: from text to training batches

Two kinds of data, one file each:

| File | Used by | Data |
|---|---|---|
| [`corpus.py`](corpus.py) | pre-training | FineWeb-Edu: educational web pages, read as one long stream of text |
| [`conversations.py`](conversations.py) | SFT | smol-smoltalk: conversations between a user and an assistant |

## `corpus.py`

The corpus is tokenized **once**, into files on disk, then training reads random windows from them.

```
FineWeb-Edu (streamed)  →  tokenizer  →  val.bin + train.bin  →  get_batch  →  (x, y) for the model
```

| Function | What it does |
|---|---|
| `iter_documents` | Streams the documents one by one: the 10-billion-token dataset is never downloaded in full |
| `corpus_sample` | The first million characters, to train the from-scratch BPE tokenizer on |
| `get_tokenizer` | SmolLM2's tokenizer, or the from-scratch BPE tokenizer: loaded if already trained, trained otherwise |
| `data_dir` | Where the files go: `data/<corpus>-<tokenizer>/`, or inside `tdllm_state` on Kaggle |
| `prepare_corpus` | Tokenizes until it has enough tokens. The first `val_tokens` go to `val.bin`, the rest to `train.bin`, with an end-of-document token between documents. Reuses existing files when they're big enough |
| `prepare_from_config` | The two above, from a config. **The usual entry point** |
| `load_split` | Opens `train.bin` or `val.bin` without loading it into memory (`np.memmap`) |
| `get_batch` | `batch_size` random windows. `y` is `x` shifted by one token: at every position, the target is the next token |

Tokens are stored as `uint16`, 2 bytes each, which works because every vocabulary here has under 65,536 tokens. `meta.json` records how many tokens were written and with which tokenizer, so files made with another tokenizer are never reused.

## `conversations.py`

Conversations are written in the **ChatML** format:

```
<|im_start|>user
What do plants make?<|im_end|>
<|im_start|>assistant
Oxygen and sugar.<|im_end|>
```

| Function | What it does |
|---|---|
| `encode_conversation` | Token ids, plus labels. **Labels are -100 everywhere except on the assistant's reply and its `<\|im_end\|>`**: the model is only trained to write the replies, and when to stop |
| `tokenize_conversations` | Does that for a list, and drops conversations whose reply was cut off entirely |
| `load_smoltalk` | Downloads smol-smoltalk and returns training and test conversations |
| `length_grouped_batches` | Puts conversations of similar length together, so batches need little padding |
| `collate` | Pads a batch to the same length. Padding gets label -100, so it's never trained on |

The `-100` value is what `F.cross_entropy` ignores, in `model.py`.
