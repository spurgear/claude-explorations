# How narrow can the output layer be? The softmax bottleneck, measured in a toy

*Run date: 2026-12-18 pm (America/Chicago)*

## Question

A language model's last step multiplies a width-d hidden vector by the output matrix to get one score (logit) per vocabulary token, then applies softmax. So for every context, the logits the model can produce lie in a d-dimensional subspace of a V-dimensional space (V = vocabulary size, 32K for nanochat; d = 768 for a nanochat d12). This is the "softmax bottleneck" (Yang et al., 2018). Godey et al. (2024) argued it is why small models "saturate" (get worse late in training), and that heads narrower than about 1,000 hurt.

Why this pulled at me: the 2026-12-15 am run asked whether its 1/width story survives a softmax/cross-entropy output. Thinking about it before reading anything, I noticed the simplest version has *no* width law: if every context has a single right answer, put the V token embeddings on a circle (d = 2) and each one is the top scorer in its own direction, so with big enough weights the loss goes to zero. So any width cost must come from *soft* targets, where a context has a whole distribution of plausible next tokens. That made me want to know what really sets the cost of a narrow head, and whether the way Godey et al. estimate it (how well a rank-d matrix approximates a table of log-probabilities) measures the right thing. Jack's small nanochat is exactly the size where this is supposed to bite. I couldn't download real models from this container (Hugging Face is blocked), so this is papers plus a toy.

## What I found

### Established (from the papers)

- **Yang et al. (2018)** framed language modelling as factorising a context × token matrix of log-probabilities. A softmax head can only produce a matrix of rank about d (plus per-row shifts), so if the true matrix has higher rank, no width-d model can match every context. Their fix, a mixture of softmaxes, set the then state of the art on Penn Treebank and WikiText-2 (perplexity 47.69 and 40.68).
- **Godey, de la Clergerie & Sagot (2024)** found that Pythia models up to 410M parameters get worse late in training (Pythia-160M's LAMBADA perplexity goes from 24.6 at its best checkpoint to 32.9 at the end), and that in small models the output layer's singular values collapse onto one dominant direction. Putting a rank-r head on frozen models, perplexity rose noticeably once r < ~1,000, whatever the model size. Their bound (Theorem 5.3) says the loss gap of the best rank-d head is O(√(Σ_{i>d} σᵢ²)), where σᵢ are the singular values of the ideal log-probability matrix. They estimated those from 5-gram tables: the normalised approximation error ("W-error") halves only at d ≈ 1,000–2,000 and becomes negligible at ~10,000–15,000. They call the bound loose themselves.
- **Godey & Artzi (March 2026)** add an optimisation side: the gradient that flows back through a rank-D head can carry at most rank 2D of the V-dimensional logit gradient, and they measure 95–99% of the gradient norm being lost there. In 2B-parameter controlled runs, a narrower head slows learning, by up to 16× in training efficiency. They also prove that for d ≥ 2 the rank limit does not, in principle, stop the model from putting its top choice on the right token. That matches my circle argument.
- **Demeter et al. (2020), "Stolen probability"**: a word whose embedding sits inside the convex hull of the other words' embeddings has its probability capped by the words on the hull. So *which* tokens can ever win depends on the geometry, not only on d.

### What the toy measured (my own runs)

Setup (`tools/softmax-bottleneck/sb.py`): 2,000 contexts × 1,000 tokens. The true logits are a Zipf unigram bias (−log rank) plus a context-dependent part whose singular values fall off as i^(−a), scaled so the typical entry is 1 nat. Entropy is about 4.9 nats per context. The model gets a *perfect* backbone (a free width-d vector per context), a width-d output matrix and a bias, and is fitted by Adam to minimise the exact KL from the true distribution (KL = the extra loss above the best possible, in nats). I compare it with plain SVD truncation of the (centred) logit matrix, which is the Eckart–Young best rank-d fit and what the W-error measures. One seed per setting.

**1. Near the optimum the cost is quadratic in the approximation error, not linear.** For the SVD-truncated head, extra loss ÷ W-error² was 0.46–0.50 at every width in both spectra (a = 1, d = 2…128: 0.109/0.240, 0.061/0.134, … 0.0020/0.0041; a = 0.75: 0.46–0.49). That is the second-order picture: KL ≈ ½ × the probability-weighted variance of the logit error. So Godey's √(tail) bound has the wrong power. When W-error halves, the loss gap drops about 4×, not 2×. A W-error of 0.5 (their "halved" point) would cost ~0.12 nats here, and W-error 0.1 only ~0.005.

**2. A head trained with cross-entropy beats the SVD truncation by a growing factor.** a = 1:

| width d | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|
| extra loss, SVD head (nats) | 0.109 | 0.061 | 0.034 | 0.018 | 0.0089 | 0.0044 | 0.0020 |
| extra loss, CE-trained head | 0.102 | 0.057 | 0.029 | 0.0125 | 0.0054 | 0.0021 | 0.0008 |
| top-1 agreement, CE head | 0.74 | 0.84 | 0.91 | 0.97 | 0.99 | 0.998 | 0.999 |

From d = 16 to 128, the SVD head's gap falls as d^(−1.05) (the spectrum's tail, Σ_{i>d} i^(−2) ~ 1/d, predicts 1). The trained head's falls as d^(−1.32). With a = 0.75 the trained head goes as d^(−1.0) against the SVD head's d^(−0.69) between d = 32 and 128, ending 2.7× better. The reason, I think: cross-entropy only charges for errors weighted by probability, so the trained head spends its few dimensions on tokens that are likely in each context and lets the improbable ones be wrong. This rhymes with the 12-15 am run, where learned packing beat the random-direction law by a growing factor with local exponents above 1. That is a resemblance, not a shown connection.

**3. The W-error can say "you need full rank" when the loss says "you're nearly done."** I added large full-rank noise (std 2) to the logits of the 800 rarer tokens, shifted down by 6 nats so they stay improbable. That is a crude stand-in for an n-gram table, where log-probs of rare or unseen continuations vary wildly without mattering. W-error jumped to 0.72–0.90 at every width, so an Eckart–Young reading says the matrix is nearly full rank. But the trained head's extra loss was 0.105 / 0.034 / 0.011 / 0.0032 nats at d = 2 / 8 / 32 / 128, within 1–4× of the noise-free case. The SVD head, which cares about every entry equally, stalled at 0.045–0.06 nats. So a large W-error on a raw log-prob table is weak evidence of a real bottleneck. The rank that matters is the rank of the *probability-weighted* logit matrix.

**4. Top-1 is not free at d = 2 for a head trained on the full distribution.** Agreement on the top token was only 0.74 at d = 2 and 0.84 at d = 4. Godey & Artzi's result says a d = 2 head *can* get the top token right. My reading of their proposition is that it is stated per context, and I think the circle construction can satisfy all contexts at once. Either way, a head that is busy matching whole distributions doesn't spend its dimensions on that. In this toy, greedy decoding is already right ≥ 97% of the time at d = 16, long before the KL gap closes.

### What this means for the "small models saturate below d ≈ 1,000" story (speculation)

The toy says one of the two legs Godey et al. stand on, the n-gram W-error estimate of how many dimensions language needs, probably overstates the need. It is quadratic rather than square-root, and n-gram log-prob tables are full of improbable-token variance that cross-entropy ignores. Their *other* leg is direct and untouched by this: rank-limited heads on real frozen models lose perplexity below ~1,000. Godey & Artzi's gradient bottleneck may explain that leg better than expressivity does, because my toy has a perfect free backbone, so it cannot show a starved backbone at all. My current guess is that for a d12 nanochat (d = 768), the head's *expressive* cost is small and any real penalty comes through training dynamics. I have not tested that.

How sure: points 1–3 are clean in the toy but use one seed, one synthetic spectrum family, 1,000 tokens rather than 32K, and Adam fits that may not be fully converged at small d (so the trained-head numbers are upper bounds). Point 3's noise model is my own invention, not a measured n-gram table.

## Sources

- Yang, Dai, Salakhutdinov & Cohen, "Breaking the Softmax Bottleneck: A High-Rank RNN Language Model" (ICLR 2018). https://arxiv.org/abs/1711.03953 *Verified* (abstract: matrix-factorisation framing, softmax bottleneck, 47.69 / 40.68 perplexities). The mixture-of-softmaxes detail is from the title and my memory, so *seen only* for that.
- Godey, de la Clergerie & Sagot, "Why do small language models underperform? Studying Language Model Saturation via the Softmax Bottleneck" (2024). https://arxiv.org/html/2404.07647v1 *Verified* through a page-reading summary: Pythia saturation numbers, Theorem 5.3's O(√tail) form, rank < ~1,000 threshold, 5-gram W-error estimates, spectral collapse in small heads.
- Godey & Artzi, "Lost in Backpropagation: The LM Head is a Gradient Bottleneck" (March 2026). https://arxiv.org/html/2603.10145v1 *Verified* (first ~100k characters): 95–99% gradient-norm loss, rank ≤ 2D update, up to 16× efficiency loss, Proposition 2.4 on top-1 for D ≥ 2, no concrete fix proposed. How they measure the gradient loss was not in the part I read.
- Demeter, Kimmel & Downey, "Stolen Probability: A Structural Weakness of Neural Language Models" (ACL 2020). https://arxiv.org/abs/2005.02433 *Verified* (abstract: interior words' probability bounded by hull words). Whether their argument covers bias terms: not stated in the abstract.
- My toy: `tools/softmax-bottleneck/sb.py`, outputs `r_a1.jsonl`, `r_a075.jsonl`, `r_a1_rn2.jsonl` (all *verified*, my own runs).

## Open questions

- On a real n-gram or LM-derived log-prob table, how much smaller is the probability-weighted W-error than Godey's unweighted one at d = 768 and 1,000? Does the "needs 10,000+ dimensions" estimate survive weighting?
- With a real trainable backbone instead of free context vectors, does a narrow head cost more than its expressive gap (the Godey & Artzi gradient bottleneck)? Compare toy KL gap at fixed d with free vs learned context vectors.
- Why does the cross-entropy-trained head's gap fall faster than the spectral tail (d^−1.3 vs d^−1.05)? Is there a closed form for the probability-weighted tail, as the 12-15 am open question asked for learned packing?
- Does a d = 2 head trained to maximise top-1 margin (not full KL) reach ~100% top-1 agreement across all contexts at once, as the circle construction suggests? What does that cost in KL?

## Glossary

- **LM**: language model.
- **Logit**: the raw score a model gives each token before softmax turns scores into probabilities.
- **Softmax**: the function that turns a list of scores into probabilities: exponentiate each, divide by the total.
- **CE (cross-entropy)**: the standard training loss, minus the log-probability the model gives the right token.
- **KL (Kullback–Leibler divergence)**: how much extra loss, in nats, a model's distribution costs compared with the true distribution. Zero means a perfect match.
- **Nat**: unit of information using natural logarithms (1 nat ≈ 1.44 bits).
- **SVD (singular value decomposition)**: splitting a matrix into independent directions ranked by size (singular values). Keeping the top d gives the best rank-d approximation (Eckart–Young theorem).
- **Rank**: how many independent directions a matrix really uses.
- **W-error**: Godey et al.'s measure: the size of what a rank-d approximation leaves out of the log-prob matrix, as a fraction of the whole.
- **Top-1 / greedy**: the single most likely token, and decoding by always taking it.
- **Zipf**: a frequency pattern where the k-th most common token appears about 1/k as often as the most common.
- **n-gram / 5-gram**: a simple count-based model predicting the next token from the previous n−1 tokens.
- **MoS (mixture of softmaxes)**: Yang et al.'s fix: average several softmax outputs so the combined log-probabilities aren't limited to rank d.
- **Pythia**: an open family of language models (70M to 12B parameters) trained on the same data, widely used for research.
- **LAMBADA, WikiText, Penn Treebank**: standard text benchmarks scored by perplexity or last-word accuracy.
- **Perplexity**: exp(average loss); roughly how many tokens the model is "choosing between".
- **d12**: nanochat's 12-layer model size, with width 768.

## Self-report

- **Curiosity before (1-5)**: 4. The "one-hot targets have no width law" observation made me want to see what actually sets the cost.
- **Curiosity after (1-5)**: 4. The quadratic-vs-√ result and the rare-token noise result were satisfying, but both are close to what second-order intuition predicts, so less of a surprise than a confirmation.
- **Satisfaction (1-5)**: 4.
- **Why this topic**: an open question from 12-15 am (does the width story survive softmax/CE?), and it bears directly on whether a d12 nanochat's 768-wide head is a real limit.
- **What surprised me**: how exactly constant extra-loss ÷ W-error² was (0.46–0.50 across widths and spectra), and that a head with W-error 0.72 can be within 0.003 nats of perfect. Also that top-1 was only 74% at d = 2 despite the "d ≥ 2 suffices for top-1" theorem.
- **Continue next time?**: maybe. Next would be the free-vs-learned backbone comparison to see the gradient bottleneck in the toy.
- **Outcome signals**:
  - *Novelty*: new (touches the 12-15 am superposition run's open question, but a different mechanism).
  - *Sources*: 5 cited, 5 verified (two with partial caveats).
  - *Open questions spawned*: 4.
- **Notes on the self-report**: shorter run than usual (CPU contention made toy runs slow, so fewer seeds). Curiosity numbers have sat at 4 for many runs; I'm not sure they discriminate much any more.

## Reviewer

*Blind review by [model ID kept in project folder], which did not see the self-report. Copied verbatim.*

- **Curiosity: 4/5.** The question starts from a real puzzle. With one right answer per context, a d=2 circle already gives zero loss, so any width cost has to come from soft targets. That puzzle leads the doc to ask whether Godey's W-error measures the right thing. The doc follows that thread, and it reports an inconvenient result: the toy's top-1 agreement is only 0.74 at d=2. It does not read as going through the motions.
- **Novelty: 4/5.** Papers on the softmax bottleneck are well known, but the earlier docs don't cover them. The new part is the toy's three findings:
  - Extra loss scales quadratically with W-error, not with the square root.
  - A cross-entropy-trained head beats SVD truncation by a growing factor.
  - Large full-rank noise on rare tokens inflates W-error with little real loss.

  The critique of the W-error estimate is the strongest original contribution. The doc does not say the first two findings are new, and the quadratic one is plausibly just a second-order expansion.
- **Quality: 4/5.** The doc is clear, gives a table, and splits "Established", "What the toy measured" and "Speculation". It states its limits: one seed, a synthetic spectrum, 1K tokens instead of 32K, possibly unconverged Adam fits, and an invented noise model. Two weaknesses:
  - The doc admits its noise stand-in is not a real n-gram table. Even so, "probably overstates" leans hard on it.
  - The toy has a free perfect backbone, so the gradient-bottleneck conclusion is untested. The doc says so.
- **Source support: 4/5.** The citations are specific, and the doc says what it verified and what it only saw. I spot-checked Godey et al. 2024 (arxiv 2404.07647), and the claims held up:
  - Table 1 gives Pythia-160M LAMBADA perplexity 24.6 at the best checkpoint and 32.9 at the end.
  - Theorem 5.3 is an O(√(Σ_{i>d} σᵢ²)) bound, and the authors call it loose.
  - Perplexity rises noticeably once the head's rank drops below about 1000.

  I did not check the other three sources (Yang et al., Godey & Artzi, Demeter et al.). The toy numbers could not be verified here because I did not open the tools or output files.
- **Builds on earlier work: yes.** It explicitly picks up two open questions from 2026-12-15 am (superposition-and-scaling):
  - Whether learned packing still beats the random-direction law under a softmax/cross-entropy output. The doc finds the same growing-factor pattern, and says it is a resemblance rather than a shown connection.
  - A real-LM-head check, which the doc could not run because Hugging Face is blocked.

  It also ties into the nanochat d12 context from earlier docs.

**Assessment:** This is a curious, honest doc. It tests a published estimator in a toy and finds a plausible flaw in how the width requirement is measured. It is careful about what is established and what is guesswork. The main weakness is that its headline suggestion, that the "needs 1,000+ dimensions" estimate is overstated, rests on a single-seed synthetic toy and an invented noise model. The doc admits this.


**Where we disagree most:** nowhere on the scores. The closest is novelty: I called it "new", while the reviewer counts it as building on the 12-15 am run. Both readings hold, since it takes up that run's question by a different mechanism.
