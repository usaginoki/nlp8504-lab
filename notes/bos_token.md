# The BOS Token

## What BOS is

**BOS** stands for "beginning of sequence" — a special token prepended to every input to mark "this is the start, there is no context before here." For BabyLLaMA:

- Token string: `<s>`
- Token id: `1`
- Not in `V_B`, not in `V_I` — it is its own category of special token

## Why it exists

Autoregressive language models have a basic structural problem: they predict token `t` from tokens `0..t-1`. But what about predicting token `0` itself? There is no preceding context.

The solution is to prepend a dummy token — BOS — that serves as a consistent "null context." Now every real token `t ≥ 1` has at least one preceding token (`BOS`), and the model can always compute `p(token_t | preceding)`.

During training, the model sees sequences like:

```
<BOS>  The  cat  sat  .  <EOS>
```

And learns:

- `p("The" | <BOS>)` — a reasonable distribution over sentence-initial words
- `p("cat" | <BOS>, "The")` — next word given one word of context
- ... and so on

`<BOS>` acts as a learned "typical sentence start" prior. The model's hidden state after seeing just `<BOS>` encodes something like "I am at the start of a text; what do texts usually start with?"

## Two gotchas we hit in this project

### Gotcha 1: BabyLLaMA does not auto-prepend BOS

Most tokenizers have `add_bos_token=True` by default. But:

```python
tokenizer = AutoTokenizer.from_pretrained("babylm/babyllama-100m-2024")
tokenizer("Hello world")["input_ids"]
# [11173, 1229]  ← just "Hello" and "Ġworld"
# NO BOS at the front!

tokenizer.add_bos_token  # False
```

The tokenizer gives us the real tokens only. If we fed this directly to the model, the model would see a sentence starting without its expected `<BOS>` prior — and produce garbage probabilities for the first few tokens because it has never seen that during training.

**Our fix** (in `compute_all_metrics`): manually prepend BOS before feeding to the model.

```python
encodings = tokenizer(sentence)["input_ids"]
input_ids = torch.tensor([[tokenizer.bos_token_id] + encodings], device=device)
```

This is why you see `[[tokenizer.bos_token_id] + encodings]` in our code — we are correcting for the tokenizer's choice not to auto-prepend.

### Gotcha 2: First real token does not start with `Ġ`

After prepending BOS, the sequence looks like:

```
<BOS>  Hello  Ġworld
```

Notice `Hello` does not have a `Ġ` prefix — because there is no space before the first word of a sentence. This breaks the assumption behind our `V_B`/`V_I` split from Task 3, which says "word-starting tokens are exactly those in `V_B`."

At the first position, the "word-starting" token is actually from `V_I` (no `Ġ`). That is why the Oh & Schuler formula needs a special **`bos_fix`** instead of the usual `bow_fix` for the first word of a passage — which we implemented in the final version of Task 3.

## The indexing implication

Because we prepend BOS, every position-index in the model's view is shifted by one relative to the "real" tokens:

```
input_ids:   [BOS, t_1, t_2, t_3, ...]
position:     0    1    2    3   ...

logits[0]  → predicts position 1 (first real token)
logits[1]  → predicts position 2
logits[t]  → predicts position t+1
```

So `bow_fixes[i]` in our code (which iterates over real tokens) corresponds to the prediction made at position `i` in the original input — i.e., from context ending right before token `i+1`. This is where all the "off-by-one" careful bookkeeping in our aggregation comes from. The BOS shift is the reason our indexing needs `+1` offsets in several places.

## BOS vs EOS vs PAD

Quick comparison of the three special tokens:

| Token | ID | Role in our pipeline |
|---|---|---|
| `<s>` (BOS) | 1 | Prepended to mark start of sequence. Gives the model a fixed initial context. Required — we add it manually. |
| `</s>` (EOS) | 2 | Appended to mark end. We do *not* append it because we only compute surprisal for real tokens and don't need an "end of passage" prediction. |
| `<pad>` | varies | Fills to a fixed length in batched processing. Not used — we process one passage at a time. |

## Which model needs BOS? (Clarification)

A subtle but important point: BOS is needed by **BabyLLaMA** (the language model producing features), not by the OLS regression that computes `delta_llf`.

The pipeline has two distinct models:

1. **BabyLLaMA (language model)** — input = tokenized text with BOS prepended; output = per-token probabilities, hidden states. BOS is essential here for proper conditioning.

2. **OLS linear regression** — input = numeric features per word (surprisal, word_length, etc.); output = predicted reading time. Computes Gaussian log-likelihood of observed RTs. Has no concept of tokens or BOS.

The "log-likelihood" in `delta_llf` is the **regression's** log-likelihood of reading times under its Gaussian fit — not a token-level LM likelihood. So BOS lives entirely in the LM half of the pipeline; the evaluation half only sees numeric features.

## Summary

- **BOS is a learned "typical start" prior** — without it, the first few token probabilities are garbage.
- **BabyLLaMA's tokenizer does not auto-prepend BOS** — we add it manually in `compute_all_metrics`.
- **The first real token after BOS is from `V_I` (no `Ġ`)**, which is why Task 3 needed a separate `bos_fix` for the first word.
- **Everything is position-indexed relative to BOS**, hence the `+1` offsets throughout our aggregation code.
- **BOS is needed only by BabyLLaMA**, not by the regression that computes `delta_llf`.
