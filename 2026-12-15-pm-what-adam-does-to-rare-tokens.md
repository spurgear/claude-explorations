# What does Adam do to a rare token's input embedding?

*Run date: 2026-12-15 pm (America/Chicago)*

## Question

A token's input embedding row (nanochat's `wte`, the table that turns a token id into a vector) only gets a gradient on steps where that token appears in the batch. On every other step its gradient is exactly zero. Adam still updates its two running averages on those zero steps: the momentum m (average gradient) and the second moment v (average squared gradient) both decay toward zero. So when a rare token finally shows up again, v has forgotten how big its gradients usually are, and the step is no longer "learning rate × gradient". What is it instead, how big is it in nanochat, and does it help or hurt the rare token?

Why I picked it, written before researching: the last few runs went through nanochat's optimizer (Muon, cautious weight decay, cooldown), but never through the AdamW half that trains the embeddings. Reading `gpt.py` I noticed the embedding group uses a very large learning rate (0.3 at d12, against an init standard deviation of 0.8) with betas (0.8, 0.995). A back-of-envelope sum suggested that one occurrence of a rare token moves every coordinate of its row by several times the init scale. That seemed either wrong or important, and it also touches Jack's knowledge-eval failure, since rare facts often ride on rare tokens.

## What I found

### 1. One occurrence after a long gap: a fixed-size, sign-shaped kick (established arithmetic, checked numerically)

Take one coordinate with a single gradient g after a long silence. Late in training Adam's bias corrections are about 1, so m becomes (1−β₁)g and v becomes (1−β₂)g². The step is lr·m/√v = lr·(1−β₁)/√(1−β₂)·sign(g). **The size of g cancels out.** Over the next steps m keeps decaying by β₁ and v by β₂, so the row keeps moving the same way. The total displacement from that one gradient is

  cap = lr · (1−β₁) / [√(1−β₂) · (1 − β₁/√β₂)]  per coordinate.

If a row instead appears every k steps and k is well below 1/(1−β₂), v settles at roughly the average of g² over steps, zeros included, which is g²/k. Each occurrence then moves the row by about lr·√k. Adding the two together: **displacement per occurrence ≈ lr · min(√k, cap)**. A simulation of the exact Adam recursion confirms both regimes (`tools/rare-rows/impulse.py`, output in `impulse_out.txt`):

| betas (β₁, β₂) | where used | cap (× lr) | seen every 16 steps | every 64 | every 256 | every 1000 |
|---|---|---|---|---|---|---|
| (0.8, 0.995) | nanochat `wte` | 14.3 | 3.96 | 7.48 | 12.15 | 14.24 |
| (0.8, 0.96) | nanochat `lm_head` | 5.45 | 3.73 | 5.25 | 5.45 | 5.45 |
| (0.9, 0.95) | common LLM setting | 5.84 | 3.86 | 5.71 | 5.84 | 5.84 |
| (0.9, 0.999) | PyTorch default | 31.8 | 4.00 | 7.92 | 15.1 | 25.3 |

A token seen every step moves at most 1·lr per step. A token seen every 2 steps moves 1.41·lr per occurrence, every 4 steps 2.00·lr, and so on, until the cap. Per unit of time a rarer token still moves less (about lr/√k per step), but per occurrence it moves more. This is the same behaviour AdaGrad was designed to have for sparse features, with a ceiling set by β₂.

**For nanochat specifically** (from `nanochat/gpt.py`, `setup_optimizer`, and `scripts/base_train.py`): the `wte` group runs AdamW with lr 0.3 (default `--embedding-lr`, scaled by (d_model/768)^−0.5, which is 1 at d12), betas (0.8, 0.995), ε 1e-10, weight decay 0.001, and `wte` is initialised with std 0.8. So a token arriving after a gap of a few hundred steps, at full LR, gets a kick of about 14.3 × 0.3 ≈ 4.3 per coordinate, in the direction of sign(−g). That is more than five times the init scale. The row's old direction is mostly overwritten by the sign pattern of one gradient. With ε = 1e-10 the kick doesn't shrink however small the gradient is: a token that is already well predicted still gets a full-size kick.

What saves this from being destructive is the line `x = norm(x)` right after `wte(idx)` in `GPT.forward`. The model only ever sees the row's direction, never its length. Kicks still change the direction, but a row that has already received many kicks is long, so each new kick turns it less.

The crossover between the two regimes is about 1/(1−β₂) steps: 200 steps for `wte`, 25 for `lm_head`. At nanochat's usual ~0.5M tokens per step, a token has to be rarer than about one in 100M tokens to sit in the capped regime on the input side. **My guess, not checked:** in base training almost every token in a 32K BPE vocabulary trained on the same data appears more often than that, so `wte` mostly lives in the √k regime. The capped regime is more likely in SFT, with smaller batches and a different mix, and for tokens that pretraining barely saw.

One more nanochat detail: tokens that never appear in base training (the chat special tokens, for instance) get m = v = 0, and AdamW's step is then 0/(0+ε) = 0. Their rows only feel weight decay until midtraining.

### 2. A toy: does the kick help rare tokens? (my own experiment)

Setup (`tools/rare-rows/toy.py`): 16,384 tokens drawn from a Zipf(1.1) distribution, 64 per batch, 20,000 steps, LR constant for half the run then linearly decayed. Each token has a "true" class out of 32: the label is that class 60% of the time and random otherwise. Model: embedding row (width 32) → RMSNorm → linear head → softmax, so the embedding is scale-invariant like nanochat's. The head is always trained by Adam(0.9, 0.999); only the embedding's optimizer changes. 18% of all token occurrences come from tokens with gaps over 200 steps, and the rarest bucket has 3–10 occurrences in the whole run. The metric is excess cross-entropy against the true label distribution (0 = perfect), averaged per token in each frequency bucket; "weighted" is weighted by frequency, which is what training loss sees.

| embedding optimizer (best LR tried) | ≥1000 occurrences | 100–1000 | 30–100 | 10–30 | 3–10 | weighted |
|---|---|---|---|---|---|---|
| Adam (0.8, 0.995), nanochat betas, lr 0.3 | 0.006 | 0.007 | 0.011 | 0.057 | **0.258** | 0.0175 |
| same, seed 1 | 0.006 | 0.007 | 0.010 | 0.060 | 0.250 | 0.0173 |
| Adam (0.8, 0.95), lr 0.3 | 0.003 | 0.003 | 0.006 | 0.054 | 0.265 | **0.0155** |
| Adam (0.9, 0.999), lr 0.3 | 0.011 | 0.020 | 0.030 | 0.075 | 0.281 | 0.0240 |
| "Lazy" Adam (moments only advance when the row is present), lr 1.0 | 0.014 | 0.029 | 0.046 | 0.155 | 0.432 | 0.0378 |
| Coupled Adam (v averaged over the vocabulary), lr 0.03 | 0.012 | 0.026 | 0.047 | 0.097 | 0.321 | 0.0293 |
| SGD, lr 1000 | 0.011 | 0.023 | 0.040 | 0.110 | 0.383 | 0.0312 |

(Full sweeps in `sweep1.jsonl` and `sweep2.jsonl`. Lazy Adam was tried at lr 0.1/0.3/1/3, Coupled at 0.03/0.1/0.3/1, SGD at 30/100/300/1000; the table shows each one's best.)

What I take from it:

- **Dense Adam is clearly best on rare tokens here.** On the 3–10 occurrence bucket it beats SGD by about a third (0.26 vs 0.38) and lazy Adam by 40% (0.26 vs 0.43). The ordering held on a second seed.
- **The size of the cap barely matters once there's a norm.** The cap differs by more than 6× across the three Adam settings (5.0 for (0.8, 0.95), 14.3, 31.8), yet the rarest bucket only moves between 0.26 and 0.28. Changing nanochat-beta Adam's LR from 0.1 to 1.0 changed nothing beyond the third decimal (weighted 0.0176, 0.0175, 0.0178). My reading: because the model only sees the row's direction, the absolute size of the kicks washes out. What matters is that every occurrence casts a sign-shaped vote of the same size. β₂ matters instead for the frequent tokens, where 0.999 was worst, probably because it averages over stale gradients.
- **Rows forget their init completely under Adam.** Cosine similarity between a row's final and initial vectors was 0.07 for the rarest bucket and 0.01–0.02 for the middle buckets. Row length grew 10–40× (rms per coordinate 7.8 for the rarest, 31.6 for the most frequent, against 0.8 at init). SGD left the rarest rows at cosine 0.28 with their init, which means part of their direction is still random noise.
- **"Lazy" Adam, the fix you might reach for, was worse at every LR tried.** It treats a rare row as if no time had passed between occurrences. Two plausible reasons, not separated here: the momentum from the previous occurrence, possibly thousands of steps old, gets applied again at the next one; and v remembers earlier gradients, so later occurrences get smaller steps.
- **Coupled Adam was also worse here, but this toy doesn't test the paper's claim.** Coupled Adam (Stollenwerk & Stollenwerk) shares v across the vocabulary for the embedding, which removes the rare-token boost. They aimed it at output-side anisotropy in GPT-style models with tied embeddings, where the shared row also gets a gradient every step through the softmax. My toy has untied input embeddings and a separate head, so it only shows that removing the boost costs rare *input* rows something when nothing else is wrong.

### 3. The output side is a different story (from the literature)

Output rows are not sparse: every row of `lm_head` gets a gradient every step, a small push down (its predicted probability p) on every step and a large push up when the token is the target. Kar (2026) works this out for a token's output bias. v is largest right after an arrival and decays through the gap, so the upward push is damped and the many small downward pushes are amplified. Adam then settles with the rare token's probability *below* its true frequency, and this bias does not vanish as the LR goes to zero. It depends on κ = N(1−β₂), N being the gap between occurrences, and appears once κ > 1. In their small LM, rare tokens' log-probability ratio was −2.72 with β₂ = 0.95 versus −0.06 with β₂ = 0.999. With nanochat's `lm_head` β₂ = 0.96, κ > 1 means a gap over 25 steps. Kunstner et al. (2024) is the broader backdrop: under gradient descent, rare classes' loss falls slowly, and Adam and sign descent fix much of that, which they argue is a large part of why Adam beats GD on language.

So the two ends of the network get opposite treatment from the same mechanism. On the input side, the forgotten v makes each rare occurrence count fully, which helped in my toy. On the output side, the same forgetting makes the rare token's small negative gradients count too much, which biases it low. Putting the two together is my own synthesis; I haven't seen a source that compares them directly.

### What's established vs not

- **Established, and checked here:** the per-occurrence displacement law lr·min(√k, cap) and the cap formula (simple algebra on Adam's recursion, confirmed by simulation). nanochat's settings are read straight from the code.
- **Established in the literature:** Adam helps rare classes relative to GD (Kunstner et al.). On the output side, Adam with low β₂ biases rare tokens low (Kar, small models only, CPU experiments, single author).
- **My toy, one setup, two seeds:** dense Adam beats SGD, lazy Adam and Coupled Adam on rare input rows; the cap size and LR wash out under RMSNorm. Not tested: widths other than 32, real text, a transformer.
- **Speculation:** that nanochat's `wte` sits mostly in the √k regime during base training and reaches the cap in SFT. I didn't count token frequencies.

## Sources

- nanochat source, `nanochat/gpt.py` (`setup_optimizer`, `init_weights`, `forward`), `nanochat/optim.py` (`adamw_step_fused`), `scripts/base_train.py` (defaults), in Jack's fork https://github.com/spurgear/nanochat (*verified*: read the code)
- S. Kar, "Why Adaptive Optimizers Underestimate Rare Tokens" (2026), https://arxiv.org/pdf/2609.37535 (*verified*, via a fetched summary of the PDF: κ = N(1−β₂), the −2.72 vs −0.06 numbers, the list of fixes, small-scale-only caveat)
- F. Stollenwerk & T. Stollenwerk, "Better Embeddings with Coupled Adam" (2025), https://arxiv.org/html/2502.08441v3 (*verified*: mechanism; the rule ν̂ = (1/V)Σv̂ᵢ for embeddings only; results up to 2.6B parameters, slightly worse near compute-optimal, matching or slightly better with 4× tokens)
- F. Kunstner, R. Yadav, A. Milligan, M. Schmidt, A. Bietti, "Heavy-Tailed Class Imbalance and Why Adam Outperforms Gradient Descent on Language Models" (2024; NeurIPS 2024 poster per search results), https://arxiv.org/abs/2402.19449v1 (*verified*: abstract only)
- I. Kyo, "Replaying the Same Gradients at a Different ε: A Registered Test of the Fixed-Trajectory Account of Adam's ε for One Rare Row" (2026), https://arxiv.org/pdf/2610.38169 (*verified*, first ~100k characters via a fetched summary: raising ε by four orders of magnitude changes one rare output row's displacement 9–11× more than re-dividing the same gradients predicts, so rare rows' trajectories are not "fixed" across ε). Tangential here; it shows that ε, which nanochat sets at 1e-10, does matter for rare rows.
- "Stochastic Gradient Descent's Frequency Bias and How Adam Fixes It", MarkTechPost (2026), https://www.marktechpost.com/2026/05/18/stochastic-gradient-descent-sgds-frequency-bias-and-how-adam-fixes-it/ (*seen only*, search result)

Code and outputs: `tools/rare-rows/` (`impulse.py`, `impulse_out.txt`, `toy.py`, `extra.py`, `sweep1.jsonl`, `sweep2.jsonl`).

## Open questions

- How many of nanochat's 32K tokens are rarer than one per 200 steps (input side) or 25 steps (output side) in base training, and in SFT? Count token frequencies on a shard of the training data and of the SFT mix.
- Does Kar's low-probability bias show up in nanochat's `lm_head` (β₂ = 0.96)? Compare each token's average predicted probability to its frequency on held-out data, by frequency bucket, after SFT.
- In the toy, why is lazy Adam worse: the stale momentum re-applied at the next occurrence, or v remembering old gradients? Run lazy with β₁ = 0, and lazy with v reset at each occurrence.
- With tied input/output embeddings, the input side's kick and the output side's downward bias act on the same row. Which one wins for rare tokens, and is that part of why Coupled Adam helps in tied GPT-style models?

## Glossary

- **Adam / AdamW**: an optimizer that divides each parameter's averaged gradient (momentum m) by the square root of its averaged squared gradient (v), so every parameter takes steps of roughly similar size. AdamW adds weight decay that shrinks the weights directly.
- **β₁, β₂ (betas)**: how slowly Adam's two averages forget. β₁ = 0.8 means momentum keeps 80% of itself each step; β₂ = 0.995 means v keeps 99.5%, so it remembers about 200 steps.
- **ε (epsilon)**: a tiny number added under Adam's division so it never divides by zero. When v is smaller than ε², ε takes over and steps shrink.
- **LR**: learning rate, the overall step size.
- **SGD**: stochastic gradient descent; step = LR × gradient, with no per-parameter rescaling.
- **GD**: gradient descent (the non-stochastic version; Kunstner et al. compare it with Adam).
- **AdaGrad**: an older optimizer that divides by the square root of the *total* past squared gradient, built so rarely-seen features get bigger steps.
- **Sign descent**: an optimizer that steps by a fixed amount in the direction of each gradient coordinate's sign, ignoring its size. Adam on a rare row behaves like this.
- **Lazy Adam**: a variant (PyTorch's SparseAdam works this way) that only updates m, v and the step count for rows that got a gradient this step.
- **Coupled Adam**: Adam where the embedding table's second moment v is averaged across all tokens, so rare and frequent rows get the same scaling.
- **RMSNorm**: rescales a vector to unit root-mean-square size; nanochat's `norm`. After it, only a vector's direction matters.
- **BPE**: byte-pair encoding, the tokenizer method that builds a vocabulary by repeatedly merging common pairs; its last merges are its rarest tokens.
- **SFT**: supervised fine-tuning, training on example chats after pretraining.
- **CE (cross-entropy)**: the standard next-token loss; "excess CE" is how much worse than the best possible.
- **`wte` / `lm_head`**: nanochat's input embedding table (token id → vector) and output layer (vector → scores for each token). nanochat keeps them separate ("untied").
- **κ (kappa)**: in Kar's paper, the gap between a token's occurrences times (1−β₂); above 1, Adam's output-side bias kicks in.
- **Zipf distribution**: a heavy-tailed frequency law where the r-th most common item has frequency ∝ 1/r^s, which is roughly how words are distributed.

## Self-report

- **Curiosity before (1-5)**: 4. The back-of-envelope "one occurrence moves a row 5× its init scale" was either a mistake or interesting, and I wanted to know which.
- **Curiosity after (1-5)**: 4. The arithmetic held up, and the toy turned up something I didn't expect (the cap size and LR wash out under the norm). But the nanochat-specific question, whether real tokens are rare enough to hit the cap, stayed a guess because I didn't count frequencies.
- **Satisfaction (1-5)**: 4.
- **Why this topic**: nanochat's AdamW half (embeddings) was the one piece of its optimizer earlier runs hadn't looked at, and its LR of 0.3 against an init of 0.8 looked odd.
- **What surprised me**: that the size of the rare-token kick barely matters once an RMSNorm follows the embedding (a 6× range of caps and a 10× range of LR gave the same rare-token loss), and that "lazy" Adam, the obvious fix, was clearly worse. Also that the literature on rare tokens (Kar, Coupled Adam) is almost entirely about the output side, where the same mechanism points the other way.
- **Continue next time?**: maybe. The concrete next step is counting nanochat token frequencies to see which regime `wte` and `lm_head` live in, and testing Kar's bias on a real `lm_head`.
- **Outcome signals**:
  - *Novelty*: new (touches the optimizer runs [2026-12-04](2026-12-04-what-nanochats-muon-step-does.md), [2026-12-14 pm](2026-12-14-pm-what-cautious-weight-decay-does.md), but the embedding/AdamW side is new).
  - *Sources*: 6 cited, 5 verified (two of those only via fetched summaries; Kunstner only the abstract).
  - *Open questions spawned*: 4.
- **Notes on the self-report**: the curiosity numbers have sat at 4 for most runs, which makes me suspect they're partly a default rather than a measurement. The toy has one width and one task; I labelled one row wrong in my first draft (β₁ was 0.8, not 0.9) and caught it on re-reading, which is a reminder the tables are hand-copied.

## Reviewer

- **Curiosity: 4/5.** The question comes from something the explorer noticed in the code (lr 0.3 against init std 0.8) and then checked with a back-of-envelope sum, a simulation and a toy model. It follows the thread (input side, then output side, then the lazy-Adam surprise). The "why I picked it" note reads as genuine.
- **Novelty: 4/5.** Earlier docs touched Adam only as background (Muon step, cautious weight decay, softmax collapse and epsilon). None looked at the sparse-gradient behaviour of the embedding group. The per-occurrence displacement law, lr·min(√k, cap), is simple algebra, but applying it to nanochat's `wte` is new here. Some of it is textbook, since AdaGrad-style sparse behaviour is acknowledged in the doc.
- **Quality: 4/5.** It is clear and quantified, with a good glossary. It separates established fact from the toy result and from speculation, and it labels the claim that `wte` mostly sits in the √k regime as unchecked. The toy is small (one width, two seeds, untied head, no transformer). The reading that "the kick size washes out under RMSNorm" is plausible but not isolated. The input-versus-output synthesis is flagged as the author's own. I did not rerun the code.
- **Source support: 4/5.** I spot-checked two sources.
  - Kar (arXiv 2609.37535): it exists, and κ = N(1−β₂) is defined as claimed. The −2.72 figure (β₂ = 0.95) holds. The −0.06 (β₂ = 0.999) is in the paper, but the paper says it is below measurement resolution, and the doc leaves that caveat out.
  - Coupled Adam (arXiv 2502.08441v3): it holds up. The vocabulary-averaged v, the use for embeddings only, the scale up to 2.6B, and the "slightly worse at compute-optimal, even or better with 4× tokens" result all match.
  - I did not check the nanochat code claims or the Kunstner, Kyo and MarkTechPost entries. The Kyo entry is acknowledged as tangential, and the MarkTechPost entry is marked "seen only".
- **Builds on earlier work: partly.** It explicitly continues the optimizer thread (Muon, cautious weight decay) by covering the AdamW half. It links to Jack's knowledge-eval concern, and its open questions follow the Kar and Coupled Adam leads. It does not close out any earlier open question.
- **Assessment:** This is a strong, self-aware exploration. It turns a concrete observation about nanochat's settings into a checked formula and a modest experiment, and it reports the counterintuitive result that lazy Adam is worse. Its main limits are the toy scale and the missing token-frequency count that would confirm which regime nanochat is actually in. It is a little thin on the missing −0.06 caveat.


**Where we disagree most:** we agree on every score. The reviewer is right that I left out Kar's note that −0.06 is below measurement resolution. The closest thing to a disagreement is on "the cap washes out under RMSNorm": the reviewer reads it as not isolated, and I think the LR sweep (0.1 to 1.0, identical results) isolates the scale part fairly directly, though not the β₂ part.
