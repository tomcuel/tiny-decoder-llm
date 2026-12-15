"""Cheap, interpretable metrics on sampled text.

- real-word rate: share of generated words that exist in the training corpus
- distinct-2: unique word pairs ÷ all word pairs (low = repetitive loops)
- repeated 4-grams: share of 4-word sequences already seen earlier in the same sample
"""
import re

import torch


def words_of(text):
    return re.findall(r"[a-z']+", text.lower())


def corpus_vocabulary(text):
    return set(words_of(text))


def text_quality(s, corpus_words):
    words = words_of(s)
    if len(words) < 5:
        return {"real_word_rate": 0.0, "distinct_2": 0.0, "repeated_4gram": 0.0}
    bigrams = list(zip(words, words[1:]))
    fourgrams = list(zip(words, words[1:], words[2:], words[3:]))
    seen, repeats = set(), 0
    for g in fourgrams:
        repeats += g in seen
        seen.add(g)
    return {
        "real_word_rate": sum(w in corpus_words for w in words) / len(words),
        "distinct_2": len(set(bigrams)) / len(bigrams),
        "repeated_4gram": repeats / max(1, len(fourgrams)),
    }


def temperature_sweep(model, tok, prompt, corpus_words, temperatures=(0.0, 0.5, 0.8, 1.0, 1.3),
                      max_new_tokens=200, samples=3, device="cpu", verbose=True):
    """Low temperature → correct but repetitive; high → diverse but misspelled."""
    ids = torch.tensor([tok.encode(prompt)], device=device)
    rows = {}
    if verbose:
        print(f"{'temperature':>11} | {'real words':>10} | {'distinct-2':>10} | {'repeat 4g':>9}")
    for temperature in temperatures:
        scores = []
        for _ in range(samples if temperature > 0 else 1):
            out = model.generate(ids, max_new_tokens, temperature=temperature)
            scores.append(text_quality(tok.decode(out[0, ids.size(1):].tolist()), corpus_words))
        avg = {k: sum(s[k] for s in scores) / len(scores) for k in scores[0]}
        rows[temperature] = avg
        if verbose:
            print(f"{temperature:>11} | {avg['real_word_rate']:>10.1%} | {avg['distinct_2']:>10.1%} "
                  f"| {avg['repeated_4gram']:>9.1%}")
    return rows
