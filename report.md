# Reading Time Prediction Using Language Model Signals

## NLP8504 Mini-Project Report — Option 2

### 1. Introduction

This project investigates how internal signals from the BabyLLaMA-100M language model (Llama architecture, trained on 100M words) predict human reading times on the OneStop eye-tracking corpus. We implement four tasks of increasing complexity: computing surprisal (Task 1), exploring entropy-based alternatives (Task 2), correcting a mathematical flaw in word probability computation (Task 3), and proposing a novel hidden-state-based metric (Task 4).

All metrics are evaluated using 5-fold cross-validated delta log-likelihood, which measures how much each metric improves reading time prediction beyond baseline features (word length, word frequency, and their lag-1 counterparts). Higher values indicate stronger predictive contribution.

### 2. Task 1: Surprisal-Based Reading Time Modeling

**Method.** For each word in each stimulus passage, we compute surprisal as the negative log-probability assigned by BabyLLaMA:

$$\text{surprisal}(w_t) = -\log p(w_t | w_{<t})$$

Since BabyLLaMA operates on subword tokens, word-level surprisal is the sum of subword surprisals, justified by the chain rule of probability:

$$-\log p(w_t | w_{<t}) = \sum_{i=1}^{|s^w|} -\log p(s_i | w_{<t}, s_{<i})$$

We prepend the BOS token before each passage and run a single forward pass. The subword-to-word alignment uses the GPT-2-style `Ġ` prefix to detect word boundaries, with a character-offset fallback for edge cases.

**Results.** BabyLLaMA surprisal achieves delta_llf = 0.0229, compared to the pre-computed GPT-2 baseline of 0.0410. The lower performance is expected: BabyLLaMA has 100M parameters versus GPT-2's 1.5B, and was trained on a developmentally-constrained 100M-word corpus.

### 3. Task 2: Beyond Surprisal — Entropy Metrics

**Method.** While surprisal measures *reactive* surprise at a specific word, contextual entropy measures *anticipatory* uncertainty about what word comes next. We compute two variants at each subword position:

- **Shannon entropy:** $H = -\sum_{w \in V} p(w|w_{<t}) \log p(w|w_{<t})$
- **Renyi entropy** ($\alpha = 0.5$): $H_{0.5} = \frac{1}{1-0.5} \log \sum_{w \in V} p(w|w_{<t})^{0.5} = 2 \log \sum_{w \in V} \sqrt{p(w|w_{<t})}$

where $V$ is the subword vocabulary. Word-level entropy is the sum of subword entropies, justified by the chain rule of entropy: $H(W_t | W_{<t}) = \sum_i H(S_i | W_{<t}, S_{<i})$.

**Results.**

| Metric | Delta LLF |
|--------|-----------|
| Shannon Entropy | 0.0062 |
| Renyi Entropy (a=0.5) | 0.0030 |

Both entropy metrics contribute positively but are weaker predictors than surprisal. This suggests that for BabyLLaMA, reactive surprise at the actual word is more informative about reading time than anticipatory uncertainty about the upcoming word. This contrasts with findings in Pimentel et al. (2023), who reported substantial entropy effects using larger models — the discrepancy may reflect BabyLLaMA's less calibrated next-token distributions.

### 4. Task 3: Correcting Surprisal Computation

**Problem.** Standard subword-to-word probability aggregation is mathematically flawed for tokenizers that use beginning-of-word (BOW) markers like `Ġ`. The leading whitespace implicitly encodes word boundaries but provides no explicit end-of-word signal. Under the naive computation, $P(Ġcat | \text{The})$ lumps together probability mass for "cat", "catalog", "catnip", etc.; as a consequence, word probabilities sum to greater than one, violating the axiom $P(\Omega) = 1$, and surprisal values are misallocated between consecutive words (Oh and Schuler, 2024).

**Method.** Following Equation 5 of Oh and Schuler (2024), we apply a correction factor that accounts for trailing-whitespace probability mass:

$$p'(w_t|w_{<t}) = p(w_t|w_{<t}) \cdot \frac{\sum_{w \in V_B} p(w|w_{\le t})}{\sum_{w \in V_B} p(w|w_{<t})}$$

where $V_B$ is the set of vocabulary tokens starting with `Ġ` (plus the EOS token). In practice, this is an additive correction to per-subword surprisals before aggregation: subtract $\text{bow\_fix} = -\log P(V_B | \text{before word})$ at the first subword of each word, and add $\text{eow\_fix} = -\log P(V_B | \text{after word})$ at the last subword. Because the full softmax distribution is already computed for entropy, both are obtained as simple masked sums at negligible additional cost.

**First-word correction.** The formula above assumes each word starts with a $V_B$ token. This holds for interior words (each begins with a `Ġ`-prefixed subword) but fails for the first word of a passage: the first token after BOS never has a `Ġ` prefix — it's a $V_I$ token (no word-boundary marker). Following Pimentel and Meister (2024), we handle this case with a separate correction:

$$\text{bos\_fix} = -\log P(V_I \cup \{\text{EOS}\} \mid \text{BOS})$$

For the first word of each passage, we subtract $\text{bos\_fix}$ in place of $\text{bow\_fix}$. For BabyLLaMA this term has substantial magnitude (≈1.2 nats on average, since $P(V_I | \text{BOS}) \approx 0.29$), making the first-word treatment materially different from the interior-word treatment.

**Results.**

| Metric | Delta LLF |
|--------|-----------|
| Uncorrected surprisal | 0.0229 |
| Corrected surprisal (proper, with bos_fix) | 0.0226 |

The proper correction *slightly reduces* predictive power (−0.0003 delta_llf), not improves it. This counterintuitive result reflects that the correction is about **mathematical correctness**, not necessarily empirical prediction gains. We confirmed the direction by comparing against a naive implementation that skipped first-word correction entirely: that approximation reported delta_llf = 0.0231, higher than either the uncorrected or properly-corrected version.

The reason the approximation appeared to help: first words of a passage have elevated reading times (readers orient, have no prior context). Skipping their correction left their surprisal values inflated, which *accidentally* correlated with the high first-word RTs. The proper `bos_fix` subtracts ~1.2 nats from first-word surprisal, removing this spurious alignment. Oh and Schuler (2024) emphasize that their correction is intended to produce valid probability distributions rather than improve benchmarks, and note that study conclusions generally do not change after applying it. Our empirical result is consistent with that framing.

### 5. Task 4: Hidden State Update Magnitude

**Motivation.** Surprisal and entropy operate in probability space. We hypothesize that the model's hidden representations capture a complementary signal: the magnitude of representational reorganization required to integrate each new word. Words demanding greater representational change correspond to higher cognitive processing load (integration cost).

**Method.** For each word, we extract the final-layer hidden state at the last subword position and compute the L2 norm of the difference with the previous word's final hidden state:

$$\text{hidden\_delta}(w_t) = \|h_t^L - h_{t-1}^L\|_2$$

where $h_t^L$ is the hidden state at the last subword of word $t$ in the final transformer layer (layer 16, dimension 512). The first word receives a delta of 0.

This metric satisfies all Task 4 constraints: it is derived entirely from the LM (no reading time data, no syntactic annotation), and constitutes a single independent variable.

**Related work.** Oh and Schuler (2022) measured distances between attention distributions across timesteps. Our metric captures a fundamentally different signal: the total representational change including MLP processing, not just retrieval pattern changes. It is conceptually related to Futrell et al.'s (2020) information locality, but operates in the richer hidden-state space rather than probability space.

**Results.** Hidden state delta achieves delta_llf = 0.0069, outperforming both entropy metrics. While weaker than surprisal, this demonstrates that representational integration cost carries reading-time signal that is independent of word length and frequency.

### 6. Context Limitation Experiment

**Motivation.** Kuribayashi et al. (2022) showed that constraining LMs' context access improves their alignment with human reading behavior: humans have limited working memory, so LMs with unlimited context may overfit to long-range dependencies that humans cannot exploit. Their paper reported that for GPT-2 variants, n-gram surprisal (context limited to n-1 preceding words) consistently outperformed full-context surprisal on English and Japanese eye-tracking data, with the 2-gram setting often best.

**Method.** For each word $w_t$ and context limit $N$, we construct a truncated input consisting of `BOS + words[max(0, t-N+1):t+1]` and run a fresh forward pass. We extract surprisal, Shannon entropy, Renyi entropy, and the hidden state at the last subword of word $t$. Hidden state deltas are computed between the last-subword hidden states of consecutive words, each from its own limited-context pass. We tested $N \in \{2, 5, 10, 20\}$ against the full-context baseline.

**Results.**

| Metric           | Full    | Ctx=20    | Ctx=10    | Ctx=5     | Ctx=2    |
|------------------|---------|-----------|-----------|-----------|----------|
| Surprisal        | **0.0229** | 0.0200    | 0.0169    | 0.0152    | 0.0065   |
| Shannon entropy  | 0.0062  | **0.0095** | 0.0082    | 0.0057    | 0.0013   |
| Renyi entropy    | 0.0030  | **0.0039** | 0.0032    | 0.0023    | 0.0008   |
| Hidden delta     | 0.0069  | **0.0114** | 0.0095    | 0.0069    | 0.0023   |

Best context size per metric is **bolded**.

**Findings.** The results show a striking asymmetry:

1. **Surprisal prefers full context.** Limiting context monotonically degrades surprisal's predictive power, contradicting Kuribayashi et al.'s (2022) finding for GPT-2. We hypothesize this reflects BabyLLaMA's small size (100M parameters, 100M training tokens): the model already has weaker long-range dependencies than GPT-2-xl (1.5B parameters, 40GB training text), leaving less "overshoot" to be removed by context limitation. In other words, BabyLLaMA may already be closer to the human cognitive regime than GPT-2 is.

2. **Entropy and hidden-state delta prefer limited context (N=20).** Both Shannon and Renyi entropy improve by ~53% and ~30% respectively at N=20 vs. full context. Hidden state delta nearly doubles (0.0069 → 0.0114). A plausible interpretation: with restricted context, the next-token distribution is less sharpened by distant dependencies, producing more varied and locally-meaningful uncertainty signals. For hidden-state delta, each word's representation is encoded in a cleaner, more local window, making consecutive-word differences more tightly track local integration cost.

3. **N=2 is too restrictive for all metrics.** The bigram-like setting degrades everything below their full-context values. The advantageous regime appears to be "moderately limited" (N=20), not minimally limited — consistent with Kuribayashi et al.'s finding that optimal context length varies by model and metric.

### 7. Summary of Results

| Metric | Task | Best Delta LLF | Setting |
|--------|------|----------------|---------|
| GPT-2 Surprisal (reference) | — | 0.0410 | Full context |
| BabyLLaMA Surprisal | 1 | 0.0229 | Full context |
| BabyLLaMA Surprisal (corrected) | 3 | 0.0226 | Full context |
| Hidden State Update Magnitude | 4 | **0.0114** | **Ctx=20 (context-limited)** |
| Shannon Entropy | 2 | **0.0095** | **Ctx=20 (context-limited)** |
| Renyi Entropy (a=0.5) | 2 | **0.0039** | **Ctx=20 (context-limited)** |

All metrics contribute positively to reading time prediction. The context limitation experiment shows that for entropy-based and hidden-state-based metrics, restricting the model's context window improves predictive power by 40-65%, while surprisal continues to benefit from full context. The Oh–Schuler correction slightly reduces delta_llf — a result we interpret as the correction removing a spurious first-word alignment rather than a true predictive signal. The gap between GPT-2 and BabyLLaMA surprisal likely reflects the 15× parameter difference and GPT-2's much larger training corpus.

### 8. Implementation Details

- **Model:** `babylm/babyllama-100m-2024` (Llama architecture, 16 layers, hidden dim 512, GPT2Tokenizer with vocab size 16,000)
- **Data:** OneStop reading time corpus (37,259 word-level observations across 341 passages)
- **Target:** RT_N1 (total reading time, normal reading, first pass)
- **Evaluation:** Official 5-fold cross-validation splits (by document ID), delta log-likelihood averaged across folds
- **Baseline features:** word_length, wordfreq_frequency, prev_word_length, prev_wordfreq_frequency
- **Efficiency:** For the main tasks (1-4), all metrics are extracted from a single forward pass per stimulus (surprisal, entropy, BOW fix, and hidden states all from one `model()` call with `output_hidden_states=True`). For the context limitation experiment, one forward pass is required per (word, context-limit) pair — approximately 34,000 forward passes per context limit.

### References

- Kuribayashi, T., Oseki, Y., Brassard, A., and Inui, K. (2022). Context Limitations Make Neural Language Models More Human-Like. *EMNLP 2022*. [arXiv:2205.11463]
- Oh, B.-D. and Schuler, W. (2024). Leading Whitespaces of Language Models' Subword Vocabulary Pose a Confound for Calculating Word Probabilities. *EMNLP 2024*.
- Pimentel, T. and Meister, C. (2024). How to Compute the Probability of a Word. *EMNLP 2024*.
- Pimentel, T., Meister, C., Wilcox, E.G., Levy, R., and Cotterell, R. (2023). On the Effect of Anticipation on Reading Times. *TACL*, 11.
- Oh, B.-D. and Schuler, W. (2022). Entropy- and Distance-Based Predictors From GPT-2 Attention Patterns. *ACL Workshop on Cognitive Modeling*.
- Futrell, R., Gibson, E., and Levy, R.P. (2020). Lossy-Context Surprisal: An Information-Theoretic Model of Memory Effects in Sentence Processing. *Cognitive Science*, 44(3).
- Levy, R. (2008). Expectation-Based Syntactic Comprehension. *Cognition*, 106(3).
