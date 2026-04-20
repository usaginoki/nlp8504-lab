# Why Tokenizers Use Weird Symbols Like `Ġ` for Word Boundaries

## The core problem: spaces are ambiguous

A tokenizer sees raw text `"cat sat"` and has to produce subword units. But consider what a naive tokenizer might produce:

```
"cat sat"  →  ["cat", "sat"]
"catsat"   →  ["cat", "sat"]    ← same tokens!
```

Without some marker, the tokenizer cannot distinguish "cat sat" (two words) from "catsat" (one smushed word). That is bad because:

1. **Detokenization fails.** Given `["cat", "sat"]`, should you join them with a space or not? No way to know.
2. **Word boundaries are invisible to the model.** It cannot learn rules that care about word starts (capitalization, article→noun patterns, etc.).

## Two fixes are used in practice

### Option A (SentencePiece, original LLaMA): use `▁` (U+2581)

```
"cat sat"  →  ["▁cat", "▁sat"]
"catsat"   →  ["▁cat", "sat"]    ← different!
```

The `▁` says "there was whitespace before me." Detokenization is reversible: `"▁cat▁sat"` becomes `" cat sat"` after replacing `▁` with space.

### Option B (GPT-2, BabyLLaMA): use `Ġ`

GPT-2's solution was to byte-encode spaces into a printable character. A literal space (byte `0x20`) gets mapped to `Ġ` (the visible glyph for "space") so it can be part of a regular token:

```
"cat sat"  →  ["cat", "Ġsat"]
"catsat"   →  ["cat", "sat"]    ← different!
```

Here `Ġsat` is one token that represents "a space followed by sat." This is specifically a **byte-level BPE** trick: all 256 byte values get renamed to printable unicode characters so BPE can operate on them as if they were normal letters. Space (`0x20`) → `Ġ`, newline (`0x0A`) → `Ċ`, tab (`0x09`) → `ĉ`, etc.

## Why BabyLLaMA uses `Ġ` despite being a LLaMA model

Normally LLaMA models use the SentencePiece `▁` marker. But `babyllama-100m-2024` was trained with a **GPT-2-style tokenizer** (byte-level BPE), presumably because the BabyLM training pipeline standardized on that. So it inherits the `Ġ` convention.

Confirming this in our project:

- `tokenizer.__class__.__name__ == "GPT2Tokenizer"`
- 11,298 of 16,000 vocab entries start with `Ġ`
- The remaining 4,702 tokens are either word-internal fragments (`ating`, `ed`, `s`) or punctuation

## Why we care about `Ġ` specifically

The `Ġ` prefix is the entire basis of our `V_B` / `V_I` partition from Task 3:

- **V_B** (tokens starting with `Ġ`) = "this token begins a new word"
- **V_I** (tokens without `Ġ`) = "this token continues an existing word"

Without this marker we would have no way to define "is this token a word boundary?" — which is exactly what the Oh & Schuler correction needs to compute `P(V_B | context)`. The whole Task 3 machinery is built on that distinction.

## The connection to Task 3

The `Ġ` is why we needed the Task 3 correction at all. If the tokenizer used explicit end-of-word markers instead (eow-marking), the probability of a word would simply be `∏ p(subword_i)` — no correction needed, because "end of word" would be a concrete token the model predicts.

But bow-marking tokenizers encode word boundaries implicitly through *the absence of* a non-`Ġ` continuation — which means standard subword-product overcounts. The entire Oh & Schuler (2024) paper exists because `Ġ`-style tokenization is dominant in modern LMs.

## Summary: the `Ġ` is doing three jobs at once

1. **Preserving whitespace information** through tokenization so detokenization is reversible.
2. **Giving the model a learnable signal** about where words start (useful for capitalization, morphology, etc.).
3. **Providing a programmatic way** (for us) to identify word boundaries in the vocabulary — which underpins the Task 3 probability-fix correction.

It looks weird, but it is a pragmatic solution to a real engineering problem.
