# NLP8504 Mini-Project: Literature Review & Research Ideas

## Document Overview

The NLP8504 course project offers two options, each with four tasks. The creative/open tasks requiring original ideas are:

| | Option 1: BabyLM | Option 2: Reading Time |
|---|---|---|
| **Focus** | Improving BabyLLaMA-100M grammaticality via fine-tuning | Finding LM-internal signals that predict human reading time |
| **Model** | BabyLLaMA-100M (Llama arch, 100M words) | BabyLLaMA-100M |
| **Benchmark** | BLiMP grammaticality judgment | Delta log-likelihood on OneStop reading time data |
| **Creative task** | Task 2: Design fine-tuning data (<1M tokens from LLMs) | Task 4: Propose novel LM-derived metric replacing surprisal |
| **Evaluation** | Accuracy on BLiMP minimal pairs | 5-fold cross-validated delta log-likelihood |

---

## Part I: Option 1 — BabyLM Fine-Tuning Data Strategies

### 1. Literature Review

#### 1.1 BabyLM Challenge Papers

**"Findings of the BabyLM Challenge: Sample-Efficient Pretraining on Developmentally Plausible Corpora"**
Warstadt et al., 2023, CoNLL-BabyLM
The inaugural BabyLM Challenge evaluated models trained on 10M or 100M words of developmentally plausible corpora. The winning submission (LTG-BERT by Samuel et al.) outperformed models trained on trillions of words by synthesizing recent Transformer optimizations. Curriculum learning was the most popular approach (13 teams) but was largely unsuccessful. The BabyLlama submission using knowledge distillation from an ensemble of teachers was a notable success.

**"Findings of the Second BabyLM Challenge: Sample-Efficient Pretraining on Developmentally Plausible Corpora"**
Warstadt et al., 2024, CoNLL-BabyLM
From 31 submissions, the winner was GPT-BERT (Charpentier & Samuel), a hybrid causal-masked language model achieving 75.7% text average. Key findings: (1) training objective innovations (combining CLM+MLM) were the strongest predictor of success; (2) dataset construction was significant; (3) curriculum learning again underperformed on average; (4) linguistic bias actually led to *lower* scores; (5) training FLOPs positively correlated with performance. Synthetic data via GPT-4 (variation sets, TinyStories-style stories) showed mixed but occasionally positive results.

**"GPT or BERT: Why Not Both?"**
Charpentier & Samuel, 2024, CoNLL-BabyLM (Winner)
Proposed merging masked and causal language modeling by shifting MLM predictions one position right, aligning with next-token prediction. Trained with a 15:1 ratio of causal to masked examples. A 31M model on 100M words achieved competitive results across BLiMP, SuperGLUE, and other benchmarks. Demonstrates that training objective matters more than data alone.

**"AntLM: Bridging Causal and Masked Language Models"**
2024, CoNLL-BabyLM
Another hybrid CLM/MLM approach that alternated between causal and masked training objectives. AntLM_LTG-BERT improved macro-average by 2.2% over baselines, and AntLM_BabyLlama improved by 1%.

**"BabyLM Challenge: Exploring the Effect of Variation Sets on Language Model Training Efficiency"**
Haga et al., 2024, CoNLL-BabyLM (Outstanding Paper Award)
Used GPT-4o-mini to generate synthetic variation sets — consecutive rephrasings of the same utterance with slight structural changes, mimicking a pattern ubiquitous in child-directed speech. Tested 0-100% VS proportions mixed with child-directed speech data to train GPT-2. BLiMP and GLUE scores benefited from VS presence (best at 20-40%), while EWOK scores did not. Critically, the adjacent batch presentation method showed BLiMP improving with more VSs.

**"ChapGTP, ILLC's Attempt at Raising a BabyLM: Improving Data Efficiency by Automatic Task Formation"**
Jumelet et al., 2023, CoNLL-BabyLM
Introduced Automatic Task Formation (ATF), generating meaningful textual formulations from training data to create auxiliary tasks. Trained a masked LM for 200 epochs. ATF improved GLUE performance (especially paraphrase detection) but had limited impact on BLiMP grammaticality scores.

**"Using Curriculum Masking Based on Child Language Development to Train a Large Language Model with Limited Training Data"**
Salhan et al., 2024, CoNLL-BabyLM
Instead of ordering data by sentence difficulty, ordered masking at the *word level* — selectively masking different parts of speech during training to simulate a child who initially understands only certain word categories. This novel take on curriculum learning showed more promise than traditional data-ordering approaches.

**WhatIf Word Substitution Augmentation**
Alex Lyman, 2024, BabyLM Challenge
Trained Word2Vec on the BabyLM corpus and replaced non-function words with nearest semantic neighbors. The process is iterable (using 2nd-nearest, 3rd-nearest neighbors). WhatIf caused clear performance gains on BLiMP and BLiMP-Supplement specifically, meaning the method most helps grammar ability. However, qualitative text generation quality suffers with heavy augmentation.

#### 1.2 Knowledge Distillation via Synthetic Data

**"Baby Llama: Knowledge Distillation from an Ensemble of Teachers Trained on a Small Dataset with No Performance Penalty"**
Timiryasov & Tastet, 2023, CoNLL-BabyLM
Distilled a 58M-parameter LLaMA student from an ensemble of a 705M GPT-2 and 360M LLaMA teacher, both trained on the 10M-word BabyLM dataset. The student *exceeded* both teachers' performance, suggesting distillation provides regularization benefits in low-data regimes.

**"BabyLlama-2: Ensemble-Distilled Models Consistently Outperform Teachers With Limited Data"**
Tastet & Timiryasov, 2024, CoNLL-BabyLM
Scaled to a 345M student model distilled from two same-size (345M) teachers. On BLiMP: distilled model scored 73.2% vs. teachers at 71.9% and 72.1%. Outperformed baselines trained on 10x more data (100M words). Diminishing returns with more than 2 teachers.

**"TinyStories: How Small Can Language Models Be and Still Speak Coherent English?"**
Eldan & Li (Microsoft), 2023, ICLR 2024
Generated a synthetic dataset of short stories using vocabulary a 3-4 year old would understand, via GPT-3.5 and GPT-4 with combinatorial prompting. Showed that models as small as 1M parameters trained on this data produce fluent, grammatical multi-paragraph stories. Data quality/curation can substitute for model scale.

**"Textbooks Are All You Need" (Phi-1)**
Gunasekar, Li et al. (Microsoft), 2023
Trained a 1.3B model on 7B tokens of "textbook quality" code data (6B filtered from web + 1B synthetic from GPT-3.5). Data quality dramatically outperforms scaling data quantity. Extended to Phi-1.5 and Phi-2 for general language.

**"BERTtime Stories: Investigating the Role of Synthetic Story Data in Language Pre-training"**
Theodoropoulos et al., 2024, CoNLL-BabyLM
Extended TinyStories by generating child-vocabulary stories with GPT-4 for training GPT-Neo. While GPT-Neo could generate coherent stories, when synthetic data was mixed with BabyLM data to train LTG-BERT encoders, it "overall had a negative influence on linguistic understanding." A cautionary result about naive synthetic data injection.

**"LIMA: Less Is More for Alignment"**
Zhou, Liu et al. (Meta), 2023, NeurIPS
Fine-tuned a 65B LLaMA on only 1,000 carefully curated examples. Quality vastly trumps quantity: the model matched or was preferred over GPT-4 in 43% of human evaluations. Almost all knowledge is learned during pretraining; only minimal high-quality fine-tuning data is needed to unlock it.

#### 1.3 Grammaticality-Focused Training & Developmental Linguistics

**"BLiMP: The Benchmark of Linguistic Minimal Pairs for English"**
Warstadt et al., 2020, TACL
The foundational benchmark with 67 datasets of 1,000 minimal pairs each, covering 12 categories (agreement, argument structure, binding, control/raising, etc.). Human agreement: 96.4%. Models identify morphological contrasts reliably but struggle with semantic restrictions and extraction islands.

**"Can Language Models Induce Grammatical Knowledge from Indirect Evidence?"**
2024, EMNLP
Introduced WIDET (Wug InDirect Evidence Test), injecting synthetic instances with novel "wug" words into pretraining data. Found that language models do NOT induce grammatical knowledge from indirect evidence even after repeated exposure, unlike humans. Implication: **LMs need more direct, explicit evidence of grammatical rules.**

**"Readability does not equal Learnability: Rethinking the Role of Simplicity in Training Small Language Models"**
2025, COLM
Challenges the assumption that simpler text is inherently better for training small LMs. N-gram diversity (statistical simplicity) is a stronger predictor of learnability than readability. Diverse sentence structures matter more than vocabulary simplicity.

**"Tolerance Principle and Small Language Model Learning"**
2025, arXiv
Tested Yang's Tolerance Principle (a rule generalizes when exceptions < N/ln(N)) on BabyBERTa trained with artificial grammars. Bridges cognitive science with ML by showing small LMs may follow similar generalization thresholds as children.

**"BabyBERTa: Learning More Grammar With Small-Scale Child-Directed Language"**
Huebner, Sulem, Fisher & Roth, 2021, CoNLL
Trained a scaled-down RoBERTa on 5M words from CHILDES (child-directed speech ages 1-6). BabyBERTa acquired grammatical knowledge comparable to full RoBERTa-base with 15x fewer parameters and 6,000x fewer words.

**"Is Child-Directed Speech Effective Training Data for Language Models?"**
Feng, Goodman & Frank, 2024, EMNLP
Trained GPT-2 and RoBERTa on 29M words of CDS and a synthetic dataset (TinyDialogues). Surprising finding: child language input is NOT uniquely valuable. Local properties of data affect results but global properties do not. The child's advantage comes from a more efficient learning algorithm, not better data.

**"Towards Data-Efficient Language Models: A Child-Inspired Approach to Language Learning"**
Ghanizadeh & Dousti, 2025, CoNLL-BabyLM
Trained SmolLM (125M params) on 8.5M words of filtered child-directed transcripts + 1.5M words of TV dialogue. Implemented curriculum learning by complexity scoring. Achieved BLiMP 72.2 with curriculum learning.

#### 1.4 Data-Efficient Fine-Tuning

**"Efficient Knowledge Distillation: Empowering Small Language Models with Teacher Model Insights"**
Ballout et al., 2024, NLDB
Used a ~3B teacher to identify the most influential tokens via saliency maps, then provided these tokens as rationales to a student model. Improved over standard fine-tuning and state-of-the-art KD.

**"Data Mixing Laws: Optimizing Data Mixtures by Predicting Language Modeling Performance"**
2024/2025, ICLR
Discovered quantitative "data mixing laws" that predict model performance on unseen data mixtures. For continual pretraining, 10-20% domain upsampling is optimal.

### 2. Identified Gaps in the Literature

1. **No work on targeted grammatical fine-tuning of already-pretrained small LMs.** Most BabyLM work focuses on pretraining from scratch; nobody has systematically studied what kind of continued training data from large LLMs can improve a specific pretrained model's grammaticality post-hoc.

2. **Synthetic minimal pairs have only been used for evaluation, never for training.** BLiMP-style minimal pairs are generated for benchmarking, but no one has used LLM-generated minimal-pair-like contrasts as training data.

3. **The WIDET paper shows LMs need direct evidence, but nobody has tried generating it.** The finding that LMs cannot learn from indirect evidence suggests generating explicit, direct examples of grammatical rules could be highly effective.

4. **Variation sets helped BLiMP but only within CDS contexts.** Applying variation sets to more diverse textual domains for fine-tuning hasn't been explored.

5. **No work combines the Tolerance Principle with data generation.** If grammatical rules generalize when examples exceed a threshold (N/ln(N)), one could design data generation to ensure each target rule has exactly sufficient examples.

### 3. Novel Ideas for Option 1 (Task 2)

#### Idea 1: "Grammar Drills" — Targeted Paradigmatic Sentence Sets

**Concept:** Generate sets of sentences that systematically vary one grammatical dimension at a time, covering each BLiMP phenomenon category (without using BLiMP sentences). For each of the 12 BLiMP categories (agreement, argument structure, binding, etc.), generate 50+ short sentences exemplifying each grammatical pattern.

**Theoretical motivation:** The WIDET paper (EMNLP 2024) showed LMs cannot learn grammatical rules from indirect evidence — they need direct, explicit examples. This approach provides exactly that.

**Implementation:** Prompt a parent LLM: "Generate 50 natural-sounding English sentences that each contain a subject-verb agreement pattern with a prepositional phrase intervening between subject and verb. Vary vocabulary and sentence structure. Example: 'The books on the shelf are dusty.'" Repeat for each grammatical phenomenon.

**Budget estimate:** ~12 categories x 50 sentences x ~15 tokens = ~9,000 tokens per category, ~108K tokens total. Well within the <1M token budget.

**Feasibility:** High. Modern LLMs can generate grammatically targeted sentences reliably. No BLiMP data needed — just the linguistic categories, which are standard in syntax textbooks.

#### Idea 2: "Grammatical Variation Cascades" — Multi-Level Structural Rephrasings

**Concept:** Take a seed set of ~2,000 diverse sentences and ask a parent LLM to generate 5-10 rephrasings of each that preserve meaning but systematically vary: (a) voice (active/passive), (b) clause embedding depth, (c) argument structure (dative alternation), (d) relativization, (e) pronominalization, (f) topicalization.

**Theoretical motivation:** Extends the variation set approach (Haga et al., 2024, Outstanding Paper Award) beyond simple CDS-style rephrasings. Repeated exposure to the same semantic content in diverse syntactic frames teaches the model that many grammatical structures are interchangeable.

**Budget estimate:** ~2,000 seeds x 8 rephrasings x ~20 tokens = ~320K tokens. Under budget.

**Feasibility:** High. LLMs excel at paraphrasing. The key innovation is systematically controlling *which* syntactic dimensions vary.

#### Idea 3: "Tolerance-Calibrated Rule Exemplars"

**Concept:** Use Yang's Tolerance Principle (N/ln(N)) to engineer training data. For each grammatical rule, calculate the minimum number of exemplars needed for generalization, then generate exactly that number (plus buffer) across diverse vocabulary.

**Theoretical motivation:** The 2025 arXiv paper showed small LMs follow Tolerance Principle thresholds. This is the first attempt to use this cognitive science principle to *engineer* training data for LMs.

**Implementation:** For a category with 20 unique lexical items, generate at least 20/ln(20) ~ 7 regular exemplars. Include a controlled small number of exceptions below the tolerance threshold. Allocate the <1M token budget proportionally to each rule's difficulty and exception-richness.

**Budget estimate:** ~67 grammatical phenomena (from BLiMP) x ~50 exemplars x ~15 tokens = ~50K tokens. Very budget-efficient.

**Feasibility:** Medium. Requires careful analysis of which grammatical rules to target and how many exceptions each has. But the principle is well-defined.

#### Idea 4: "Syntactic Bootstrapping Narratives" — Stories with Dense Grammatical Contrast

**Concept:** Generate short narratives (~200-500 words) that are specifically designed to contain dense concentrations of challenging grammatical constructions within a coherent narrative context. Each story embeds multiple instances of long-distance dependencies, center-embedded clauses, NPI licensing, quantifier scope, binding principles, island constraints, etc.

**Theoretical motivation:** Combines the narrative coherence benefits of TinyStories (shown to aid learning in very small models) with the targeted grammatical exposure of the Grammar Drills approach. The BERTtime Stories paper showed naive synthetic stories hurt linguistic understanding — this approach is deliberately grammar-dense rather than naively simple.

**Implementation:** Prompt a parent LLM with a "grammatical construction checklist" for each story. Example: "Write a 300-word story that naturally includes: 2 relative clauses, 1 passive construction, 1 NPI with licensing context, 2 long-distance agreement patterns."

**Budget estimate:** ~2,000 stories x ~300 tokens = ~600K tokens. Near budget ceiling but feasible.

**Feasibility:** Medium-high. LLMs can follow complex constraints when prompted carefully. Quality control may require filtering.

#### Idea 5: "Contrastive Grammatical Commentary" — Explained Pairs with Metalinguistic Annotations

**Concept:** Generate pairs of sentences where one is grammatical and one is ungrammatical (NOT from BLiMP), followed by a brief natural-language explanation of the grammatical principle. Example: "The dogs in the park run quickly. [correct] / The dogs in the park runs quickly. [incorrect] — The subject 'dogs' is plural, so the verb must be 'run', regardless of 'park'."

**Theoretical motivation:** MIT research (2019) showed explicit grammar teaching helps models. The metalinguistic commentary provides "direct evidence" the WIDET paper showed LMs need. The model learns from both the contrasting examples and the explanatory text.

**Budget estimate:** ~20,000 pairs x ~50 tokens each = ~1M tokens. Right at budget limit; could reduce to ~15,000 pairs for safety.

**Feasibility:** High. LLMs can reliably generate grammatical/ungrammatical pairs with explanations. The key concern is ensuring sufficient diversity and not accidentally teaching the model to produce ungrammatical text (addressed by the explicit labeling).

### 4. Strategic Recommendations for Option 1

Based on the literature, the most promising combined approach:

1. **Quality over quantity** — LIMA + Phi-1 + BabyLM findings all converge on this principle
2. **Variation sets at 20-40% of data** — proven BLiMP improvement (Outstanding Paper Award)
3. **Word substitution augmentation** — WhatIf showed clear BLiMP/BLiMP-Supplement gains
4. **Direct grammatical evidence** — WIDET gap: LMs cannot learn from indirect evidence
5. **Tolerance Principle calibration** — ensures efficient use of the token budget

The <1M token budget is well-suited: LIMA showed 1,000 examples can transform behavior, BabyBERTa showed 5M words can teach grammar, and the Tolerance Principle suggests only ~7-20 examples per rule may suffice.

---

## Part II: Option 2 — LM-Internal Signals for Reading Time Prediction

### 1. Literature Review

#### 1.1 Foundational Surprisal Theory

**"A Probabilistic Earley Parser as a Psycholinguistic Model"**
Hale, 2001, NAACL
Introduced surprisal (-log p(w|context)) as a metric for sentence processing difficulty. Showed that surprisal correctly predicts garden-path effects and subject/object relative clause asymmetries. Foundational paper establishing that processing difficulty is proportional to negative log-probability in context.

**"Expectation-Based Syntactic Comprehension"**
Levy, 2008, Cognition 106(3):1126-77
Full theoretical framework: processing difficulty arises from resource reallocation during parallel, incremental, probabilistic disambiguation. Difficulty at a word is proportional to its surprisal. Extended Hale with broader empirical coverage including antilocality effects and ambiguity facilitation predictions.

**"The Effect of Word Predictability on Reading Time is Logarithmic"**
Smith & Levy, 2013, Cognition
Large-scale evidence that the relationship between word probability and reading time is logarithmic (linear in surprisal). Strong evidence for surprisal theory.

#### 1.2 Beyond Surprisal: Alternative Predictors

**"Uncertainty About the Rest of the Sentence"**
Hale, 2006, Cognitive Science
Proposed the Entropy Reduction Hypothesis: processing difficulty is proportional to reduction in entropy (uncertainty about upcoming structures). Captures "information gain" — cognitive work done when uncertainty is reduced. Complementary to surprisal.

**"Lexical Predictability During Natural Reading: Effects of Surprisal and Entropy Reduction"**
Lowder, Choi, Ferreira & Henderson, 2018, Cognitive Science
Large-scale eye-tracking study confirming that both surprisal and entropy reduction independently predict reading times during natural reading. They capture different aspects of lexical predictability.

**"Lossy-Context Surprisal"**
Futrell, Gibson & Levy, 2020, Cognitive Science
Extended surprisal with lossy memory: processing difficulty proportional to surprisal given an imperfect memory representation. Unifies expectation-based and memory-based theories. Derives dependency locality effects from "information locality."

**"Towards a Similarity-Adjusted Surprisal Theory"**
Meister, Giulianelli & Pimentel, 2024, EMNLP
Extended surprisal by incorporating word similarity via Ricotta & Szeidl's diversity index. Unlike standard surprisal (treats words as distinct), this accounts for similarity between words. Adds predictive power on certain datasets.

**"Generalized Measures of Anticipation and Responsivity in Online Language Processing"**
Giulianelli, Opedal & Cotterell, 2024, Findings of EMNLP
Formal framework generalizing information-theoretic measures into "responsive" (depend on observed word, e.g., surprisal) and "anticipatory" (independent of observed word, e.g., entropy). Surprisal is best among responsive measures; anticipatory measures add complementary power.

**"On the Role of Context in Reading Time Prediction"**
Opedal, Chodroff, Cotterell & Wilcox, 2024, EMNLP
PMI between a word and its context yields the same predictive power as surprisal when controlling for unigram frequency. When surprisal is orthogonalized against frequency, the variance explained by context is much smaller than previously believed.

**"On the Effect of Anticipation on Reading Times"**
Shain et al., 2024, TACL
Cross-linguistic evidence for logarithmic predictability effects. Confirmed contextual entropy as a significant additional predictor. **Renyi entropy with alpha=0.5 consistently outperforms Shannon entropy** as a reading time predictor across languages.

#### 1.3 Attention Patterns and Reading Time

**"Entropy- and Distance-Based Predictors From GPT-2 Attention Patterns Predict Reading Times Over and Above GPT-2 Surprisal"**
Oh & Schuler, 2022, EMNLP
**Key prior work for Task 4.** Defined: (1) normalized attention entropy — quantifies diffuseness of self-attention, interpreted as memory retrieval interference; (2) distance-based predictors — capture incremental change in attention distributions across timesteps. Both substantially improve fit over surprisal baselines for self-paced reading and eye-tracking. Found positive interaction between surprisal and attention entropy.

**"A Language Model with Limited Memory Capacity Captures Interference in Human Sentence Processing"**
Timkey & Linzen, 2023, Findings of EMNLP
Modified SRN with one self-attention head as a unified cognitive model. Attention weights are sensitive to agreement and semantic attraction effects. Establishes the parallel between self-attention and cue-based retrieval theories of working memory.

**"Linear Recency Bias During Training Improves Transformers' Fit to Reading Times"**
Clark, Oh & Schuler, 2025, COLING
ALiBi (linear recency bias on attention scores) improves surprisal's fit to reading times. Different ALiBi slopes across heads help track different linguistic dependency types. Connects transformer attention to human memory decay.

#### 1.4 Neural Activations and Brain Alignment

**"The Neural Architecture of Language: Integrative Modeling Converges on Predictive Processing"**
Schrimpf, Blank, Tuckute et al., 2021, PNAS
Transformer LMs predict nearly 100% of explainable variance in neural responses (fMRI, ECoG). Better next-word prediction correlates with better brain prediction. Used linear regressions between layer activations and voxel activity/reading times.

**"Human Sentence Processing: Recurrence or Attention?"**
Merkx & Frank, 2021, CMCL
Transformers outperform RNNs in explaining self-paced reading times and neural activity. Benefit stems primarily from longer sentences, suggesting attention-based context aggregation captures long-range dependencies better.

#### 1.5 Scaling and Model Size Effects

**"Transformer-Based Language Model Surprisal Predicts Human Reading Times Best with About Two Billion Training Tokens"**
Oh & Schuler, 2023, Findings of EMNLP
Surprisal from transformers trained on ~2B tokens provides best reading time fit. Beyond this, lower perplexity paradoxically leads to worse prediction. The massive training data is mainly responsible. **Relevant: BabyLLaMA-100M's limited training data may actually be in a cognitively plausible regime.**

**"Language Model Quality Correlates with Psychometric Predictive Power in Multiple Languages"**
Wilcox et al., 2023, EMNLP
Quality-power hypothesis tested across 13 languages. Correlations found in 11/13. However, very large models show inverse scaling.

#### 1.6 The Leading Whitespace / Subword Problem

**"Leading Whitespaces of Language Models' Subword Vocabulary Pose a Confound for Calculating Word Probabilities"**
Oh & Schuler, 2024, EMNLP
Leading whitespace tokens create a confound: word probabilities can sum to >1, violating axioms. Proposed whitespace-token (WT) correction. Critical for computing word-level surprisal from BabyLLaMA.

**"How to Compute the Probability of a Word"**
Pimentel & Meister, 2024, EMNLP
Derived correct methods for computing word probabilities from subword LMs. Many recent studies computed these incorrectly, especially for BOW-marking tokenizers (GPT family).

#### 1.7 Key Negative Results

**"Large-Scale Benchmark Yields No Evidence That Language Model Surprisal Explains Syntactic Disambiguation Difficulty"**
Huang, Arehalli et al., 2024, Journal of Memory and Language
2000-participant self-paced reading benchmark. LM surprisal greatly underestimates garden-path effects, fails to predict relative difficulty among constructions, and fails to predict across-item variation. **Motivates the search for complementary LM-internal signals beyond surprisal.**

### 2. Identified Gaps in the Literature

1. **Hidden state dynamics unexplored as reading time predictors.** Oh & Schuler (2022) used attention entropy and distance, but nobody has tested hidden state update magnitude or representational change as predictors.

2. **Cross-layer prediction dynamics (logit lens) never applied to psycholinguistics.** The logit lens / tuned lens is widely used in interpretability but has never been used as a reading time predictor.

3. **Cross-head agreement/disagreement not studied.** Oh & Schuler measured entropy *within* individual heads, but no work examines *agreement across* heads as a predictor.

4. **Layer-wise processing depth unexplored.** How quickly a model converges to its final prediction across layers could capture hierarchical processing difficulty.

5. **Attention rollout (effective context depth) not tested.** Simple attention distance has been used, but multi-layer attention rollout (Abnar & Zuidema, 2020) captures indirect paths and has never been applied to reading time prediction.

### 3. Novel Ideas for Option 2 (Task 4)

#### Idea 1: Cross-Layer Prediction Divergence (Logit Lens KL)

**Metric:** KL divergence between the vocabulary distribution at an intermediate layer (via logit lens — projecting hidden states through the unembedding matrix) and the final layer's output distribution.

**Theoretical motivation:** Intermediate layers represent "draft predictions" that get refined through the network. Large KL divergence between intermediate and final predictions indicates substantial internal revision — analogous to prediction error in predictive coding theory. Words requiring more revision should be harder for humans too, because they demand deeper hierarchical processing. Connects to Schrimpf et al.'s (2021) finding that intermediate layers align with brain activity.

**Computation:** For word w_t, extract hidden state at layer L/2, project through unembedding matrix to get intermediate distribution p_mid, compare with final distribution p_final via KL(p_final || p_mid). Average across subword tokens if multi-token word.

**Why novel:** The logit lens (nostalgebraist, 2020; Belrose et al., 2023 "Tuned Lens") has been used extensively in mechanistic interpretability but has never been applied as a psycholinguistic predictor.

**Feasibility:** High. Straightforward to implement with HuggingFace. One forward pass per sentence, extract hidden states at two layers.

#### Idea 2: Hidden State Update Magnitude

**Metric:** L2 norm of the difference between final-layer hidden states at consecutive token positions: ||h_t^L - h_{t-1}^L||_2.

**Theoretical motivation:** Captures how much the model's internal representation must change to accommodate the new word. Large shifts indicate high "integration cost" — the model must substantially reorganize its context representation. Conceptually related to Futrell et al.'s (2020) information locality, but operates in the richer hidden state space rather than probability space alone.

**Computation:** Extract final-layer hidden state h_t^L for each token position t. Compute ||h_t^L - h_{t-1}^L||_2. For multi-subword words, use the hidden state of the last subword token.

**Why novel:** Oh & Schuler (2022) measured distance between attention distributions across timesteps. Hidden state update magnitude captures a fundamentally different signal: the total representational change including MLP processing, not just retrieval pattern changes.

**Feasibility:** Very high. Simplest to implement of all proposals — just extract hidden states and compute norms.

#### Idea 3: Attention Rollout Depth

**Metric:** Weighted-average positional distance that combined multi-layer attention assigns to the current token, computed via attention rollout.

**Theoretical motivation:** Grounded in dependency locality theory (Gibson, 2000) and information locality (Futrell et al., 2020). Words requiring the model to integrate information from distant positions should be harder to process due to memory retrieval cost. Attention rollout (Abnar & Zuidema, 2020) accounts for indirect attention paths across layers, giving a more accurate picture of effective context depth than any single-layer attention measure.

**Computation:** Compute attention rollout by multiplying attention matrices across all layers (adding identity, renormalizing at each step). For the current token's row in the rollout matrix, compute the weighted average distance: sum over attended positions of (current_pos - attended_pos) * rollout_weight.

**Why novel:** Attention rollout has been used in interpretability and visualization but never as a psycholinguistic predictor. It differs from Oh & Schuler's attention entropy (diffuseness/interference) by capturing effective contextual *distance*. It also differs from simple single-layer attention distance because rollout tracks indirect paths.

**Feasibility:** Medium-high. Requires extracting and multiplying attention matrices across all layers. Computationally heavier but well-documented.

#### Idea 4: Layer-Wise Entropy Convergence Rate

**Metric:** The slope (rate of decrease) of the logit-lens entropy curve across layers — how quickly the model's predictive uncertainty decreases through its depth.

**Theoretical motivation:** In hierarchical predictive processing, easy-to-process words should lead to rapid convergence to a confident prediction (steep entropy decrease from early to late layers). Hard words may show slow convergence, non-convergence, or even entropy "rebound." The rate captures how much hierarchical processing depth is needed.

**Computation:** For each token, compute entropy of the logit-lens distribution at each layer l = 1, ..., L. Fit a linear slope to these entropy values (or use difference between last-layer and mid-layer entropy). One scalar per position.

**Why novel:** While output-layer entropy has been studied (Shain et al., 2024; Lowder et al., 2018), and logit lens exists in interpretability (Belrose et al., 2023), the *trajectory* of entropy across layers has never been examined as a reading time predictor.

**Feasibility:** Medium. Depends on logit lens quality at every layer, which may be noisy for a small 100M model. Worth trying but may need the tuned lens variant for best results.

#### Idea 5: Cross-Head Agreement (Attention Head Consensus)

**Metric:** Mean pairwise cosine similarity of value-weighted outputs across attention heads at the final layer.

**Theoretical motivation:** When attention heads produce similar representations, the model processes the word through convergent strategies. When heads disagree (low similarity), there is internal representational conflict — analogous to competition between multiple parses/interpretations in human processing. High disagreement should predict longer reading times due to competition and resolution costs. Connects to Timkey & Linzen's (2023) work on attention as memory retrieval: when multiple retrieval strategies conflict, interference increases.

**Computation:** Extract the output of each attention head at the final layer for token t (before the linear projection that combines them). Compute mean pairwise cosine similarity across all head pairs. One scalar per token.

**Why novel:** Oh & Schuler (2022) measured entropy *within* individual heads. Timkey & Linzen (2023) used a single head. No work examines *cross-head agreement* as a reading time predictor — this captures internal representational conflict across parallel processing streams.

**Feasibility:** High. Extracting per-head outputs is straightforward with HuggingFace hooks.

### 4. Strategic Recommendations for Option 2

**Ranked by expected impact and feasibility:**

1. **Hidden State Update Magnitude** (Idea 2) — Simplest to compute, strong theoretical grounding, direct analog to Oh & Schuler's attention distance but in a richer representation space. Start here.

2. **Cross-Layer Prediction Divergence** (Idea 1) — Requires logit lens projection but straightforward with HuggingFace. Novel and theoretically compelling connection between interpretability and psycholinguistics.

3. **Cross-Head Agreement** (Idea 5) — Captures a signal orthogonal to all existing measures. Easy to extract from transformer internals.

4. **Attention Rollout Depth** (Idea 3) — Computationally more involved but theoretically well-motivated by dependency locality theory.

5. **Layer-Wise Entropy Convergence** (Idea 4) — Most complex; depends on logit lens quality at every layer, which may be noisy for a 100M model.

**Important practical notes:**
- Use proper subword-to-word aggregation per Oh & Schuler (2024) and Pimentel & Meister (2024)
- BabyLLaMA-100M's small training set may actually be in the sweet spot for cognitive plausibility (Oh & Schuler, 2023)
- All proposals produce one scalar per word position, satisfying the single-independent-variable constraint
- Remember: the constraint is one *type* of independent variable — you can compute the metric for all words but cannot combine multiple different metrics as separate predictors

---

## References (Full List)

### Option 1 References
1. Warstadt et al. (2023). Findings of the BabyLM Challenge. CoNLL-BabyLM. [arXiv:2504.08165](https://arxiv.org/abs/2504.08165)
2. Warstadt et al. (2024). Findings of the Second BabyLM Challenge. CoNLL-BabyLM. [arXiv:2412.05149](https://arxiv.org/abs/2412.05149)
3. Charpentier & Samuel (2024). GPT or BERT: Why Not Both? CoNLL-BabyLM. [arXiv:2410.24159](https://arxiv.org/abs/2410.24159)
4. Haga et al. (2024). Variation Sets and LM Training Efficiency. CoNLL-BabyLM. [arXiv:2411.09587](https://arxiv.org/abs/2411.09587)
5. Timiryasov & Tastet (2023). Baby Llama: Knowledge Distillation. CoNLL-BabyLM. [arXiv:2308.02019](https://arxiv.org/abs/2308.02019)
6. Tastet & Timiryasov (2024). BabyLlama-2. CoNLL-BabyLM. [arXiv:2409.17312](https://arxiv.org/abs/2409.17312)
7. Eldan & Li (2023). TinyStories. ICLR 2024. [arXiv:2305.07759](https://arxiv.org/abs/2305.07759)
8. Gunasekar et al. (2023). Textbooks Are All You Need (Phi-1). [arXiv:2306.11644](https://arxiv.org/abs/2306.11644)
9. Theodoropoulos et al. (2024). BERTtime Stories. CoNLL-BabyLM. [arXiv:2410.15365](https://arxiv.org/abs/2410.15365)
10. Zhou et al. (2023). LIMA: Less Is More for Alignment. NeurIPS. [arXiv:2305.11206](https://arxiv.org/abs/2305.11206)
11. Warstadt et al. (2020). BLiMP Benchmark. TACL. [DOI:10.1162/tacl_a_00321](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00321/96452/)
12. Can LMs Induce Grammatical Knowledge from Indirect Evidence? (2024). EMNLP. [arXiv:2410.06022](https://arxiv.org/abs/2410.06022)
13. Readability does not equal Learnability (2025). COLM. [arXiv:2510.13915](https://arxiv.org/abs/2510.13915)
14. Tolerance Principle and SLM Learning (2025). arXiv. [arXiv:2601.12179](https://arxiv.org/abs/2601.12179)
15. Huebner et al. (2021). BabyBERTa. CoNLL. [ACL Anthology](https://aclanthology.org/2021.conll-1.49/)
16. Feng et al. (2024). Is CDS Effective Training Data? EMNLP. [arXiv:2408.03617](https://arxiv.org/abs/2408.03617)
17. Ghanizadeh & Dousti (2025). Child-Inspired LMs. CoNLL-BabyLM. [arXiv:2503.04611](https://arxiv.org/abs/2503.04611)
18. Jumelet et al. (2023). ChapGTP: Automatic Task Formation. CoNLL-BabyLM. [arXiv:2310.11282](https://arxiv.org/abs/2310.11282)
19. Salhan et al. (2024). Curriculum Masking. CoNLL-BabyLM. [ACL Anthology](https://aclanthology.org/2024.conll-babylm.19/)
20. AntLM (2024). CoNLL-BabyLM. [ACL Anthology](https://aclanthology.org/2024.conll-babylm.29/)
21. Ballout et al. (2024). Efficient Knowledge Distillation. NLDB. [arXiv:2409.12586](https://arxiv.org/abs/2409.12586)
22. Lyman (2024). WhatIf Word Substitution. BabyLM Challenge. [Blog](https://alexlyman.org/blog/BabyLM.html)

### Option 2 References
1. Hale (2001). A Probabilistic Earley Parser. NAACL.
2. Levy (2008). Expectation-Based Syntactic Comprehension. Cognition.
3. Smith & Levy (2013). Logarithmic Predictability. Cognition.
4. Hale (2006). Uncertainty About the Rest of the Sentence. Cognitive Science.
5. Lowder et al. (2018). Surprisal and Entropy Reduction. Cognitive Science.
6. Futrell et al. (2020). Lossy-Context Surprisal. Cognitive Science.
7. Meister et al. (2024). Similarity-Adjusted Surprisal. EMNLP. [ACL Anthology](https://aclanthology.org/2024.emnlp-main.921/)
8. Giulianelli et al. (2024). Generalized Measures of Anticipation. Findings EMNLP. [ACL Anthology](https://aclanthology.org/2024.findings-emnlp.682/)
9. Opedal et al. (2024). Role of Context in Reading Time Prediction. EMNLP. [ACL Anthology](https://aclanthology.org/2024.emnlp-main.179/)
10. Shain et al. (2024). Anticipation and Reading Times. TACL. [DOI:10.1162/tacl_a_00603](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00603/118720/)
11. Oh & Schuler (2022). Attention Entropy Predicts Reading Times. EMNLP. [ACL Anthology](https://aclanthology.org/2022.emnlp-main.632/)
12. Timkey & Linzen (2023). Limited Memory Capacity. Findings EMNLP. [ACL Anthology](https://aclanthology.org/2023.findings-emnlp.582/)
13. Clark et al. (2025). Linear Recency Bias and Reading Times. COLING. [ACL Anthology](https://aclanthology.org/2025.coling-main.517/)
14. Schrimpf et al. (2021). Neural Architecture of Language. PNAS. [DOI:10.1073/pnas.2105646118](https://www.pnas.org/doi/10.1073/pnas.2105646118)
15. Merkx & Frank (2021). Recurrence or Attention? CMCL. [ACL Anthology](https://aclanthology.org/2021.cmcl-1.2/)
16. Oh & Schuler (2023). Two Billion Training Tokens. Findings EMNLP. [ACL Anthology](https://aclanthology.org/2023.findings-emnlp.128/)
17. Wilcox et al. (2023). LM Quality and Psychometric Power. EMNLP. [ACL Anthology](https://aclanthology.org/2023.emnlp-main.466/)
18. Oh & Schuler (2024). Leading Whitespace Confound. EMNLP. [ACL Anthology](https://aclanthology.org/2024.emnlp-main.202/)
19. Pimentel & Meister (2024). How to Compute Word Probability. EMNLP. [ACL Anthology](https://aclanthology.org/2024.emnlp-main.1020/)
20. Huang et al. (2024). Surprisal and Syntactic Disambiguation. Journal of Memory and Language.
21. Belrose et al. (2023). Eliciting Latent Predictions (Tuned Lens). [arXiv:2303.08112](https://arxiv.org/abs/2303.08112)
22. Shain et al. (2024). Large-Scale Evidence for Logarithmic Effects. PNAS. [DOI:10.1073/pnas.2307876121](https://www.pnas.org/doi/10.1073/pnas.2307876121)
