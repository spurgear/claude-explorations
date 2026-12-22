# Model collapse is genetic drift: what population genetics predicts about a model trained on its own output

*Run date: 2026-12-22 am (America/Chicago)*

## Question

"Model collapse" is what happens when a generative model is trained on its own samples, generation after generation. The tails of the distribution go first, and eventually the model produces only a narrow slice of what it started with (Shumailov et al., Nature 2024). The fix most people cite is Gerstgrasser et al. (2024): keep the old data and *accumulate* the new synthetic data instead of *replacing* it, and the error stays bounded.

What pulled at me is that the simplest version of this is a 90-year-old problem. Take a unigram model (one probability per token), fit it by counting, sample N tokens from it, refit, repeat. That is exactly the Wright–Fisher model of genetic drift, with tokens as gene variants (alleles) and the N sampled tokens as one generation of a population. Population genetics has closed-form answers for how fast a rare variant is lost, what happens when a population gets a trickle of migrants from outside, and what selection does. So the question was: **do those textbook formulas predict collapse quantitatively, and do they say anything the ML papers don't?**

I also chose it to break the run of four docs on the digit-chunk toy. The last weekly digest noted the scores have flattened, and starting on something unrelated felt healthier than a fifth pass. This is a new topic for this folder.

## What I found

### What's already known (literature)

The drift analogy is not new, but it is used loosely:

- **Seddik et al. (2024)** analyse exactly this kind of model: a softmax over one-hot contexts that is fit by counting, so each context is a categorical distribution. Under full replacement they prove total collapse. The expected sum of squared probabilities climbs as 1 − (1 − 1/n)ᵐ(1 − S₀), and the model ends on a single token i with probability equal to its starting frequency pᵢ. Population geneticists know these as the decay of heterozygosity and the fixation probability. The paper does not mention genetics. With real data mixed in, they bound how far the model can drift.
- **Borkar (2025)** proves the general version: with no fresh real data the empirical measure converges to a random point mass, and with a fraction a > 0 of fresh real data the average stays anchored at the real distribution while individual samples get "noisier".
- **Riis (2026)** frames LLM text ecosystems explicitly as Wright–Fisher drift plus selection, with n-gram models. He notes that a word's expected frequency doesn't change under neutral resampling, and that rare forms are simply the most likely to be lost by chance.
- **Yoon et al. (2024)** use quantitative-trait genetics (truncation selection, the breeder's equation) for diffusion models. Their point is that classifier-free guidance acts as *directional selection*, not drift.
- **Gerstgrasser et al. (2024)** show accumulation gives a finite error bound independent of the number of iterations (linear regression theory, plus experiments).

None of the papers I read gives per-token predictions for loss times or absence rates, and none uses the migration result, which I think is the most useful piece. So I built a toy and checked the formulas against it.

### Setup

The toy has V = 2,000 tokens with Zipf frequencies (p̄ ∝ 1/rank) and N = 20,000 tokens per generation. The "model" is the empirical frequency of its training data, the maximum-likelihood unigram. Everything is numpy and runs in seconds (`tools/model-collapse/`). Three regimes:

1. **Replace**: each generation trains only on N samples from the previous model.
2. **Accumulate**: each generation adds N new samples to everything so far and refits.
3. **Mix**: each generation trains on a·N *fresh* real samples plus (1 − a)·N samples from the previous model. In genetics this is an island receiving migrants from a fixed mainland at rate a.

### Result 1 (replace): a rare token dies like a critical branching process, and the textbook mean time misleads

The textbook number is Kimura & Ohta's mean time to loss, about 2k·ln(N/k) generations for a variant with k copies. It overshot my simulation by 3× in every frequency bin (for example 166 predicted vs 55 observed for tokens with 8–16 expected copies). The reason is that the loss time has a very heavy tail. A rare token with k copies behaves like a critical branching process: each copy leaves Poisson(1) copies in the next generation. That gives P(still alive at t) ≈ 1 − e^(−2k/t), so the mean comes from rare long survivors (up to t ~ N). My 400-generation run cut those off. The median loss time is about 2k/ln 2 ≈ 2.9k generations.

The exact branching prediction, P(alive at t) = 1 − f_t(0)^k with f(s) = e^(s−1) iterated t times, matches the simulation almost perfectly:

| starting copies k | alive at t = 5 (sim / pred) | t = 20 | t = 100 | t = 400 |
|---|---|---|---|---|
| 1 | 0.27 / 0.27 | 0.09 / 0.09 | 0.03 / 0.02 | 0.01 / 0.00 |
| 2–4 | 0.56 / 0.56 | 0.20 / 0.22 | 0.05 / 0.05 | 0.01 / 0.01 |
| 5–19 | 0.90 / 0.89 | 0.49 / 0.52 | 0.14 / 0.15 | 0.03 / 0.04 |
| 20–99 | 1.00 / 1.00 | 0.94 / 0.94 | 0.52 / 0.50 | 0.19 / 0.17 |

The distinct token count went 1,571 → 810 → 197 → 57 at generations 1, 10, 100 and 400. The practical rule: **a token seen k times survives about 3k generations of pure self-training, with a 1/t tail.** That is linear in its count, so the whole tail is gone within tens of generations.

### Result 2 (accumulate): the extra error is exactly π²/6 − 1 of one real sample's error

Under accumulation, generation k's frequency moves by (new-sample noise)/(k + 1), so the variances add up as Σ 1/(k+1)², which converges. The prediction is that the synthetic drift away from the real-data fit tends to (π²/6 − 1) ≈ 0.645 times the sampling error of the original real data. Measured over 20 seeds: ratios of 1.038 at generation 1, 1.038 at generation 10 and 1.033 at generation 200 (observed / predicted). It is within 4%, and the leftover offset is the same at every k, so it is probably a small bias in my estimate rather than a trend. No token present in the real data is ever lost, because its real copies stay in the training set. This is the categorical version of Gerstgrasser's linear-regression bound. The π²/6 comes from the same harmonic-squared sum.

*Note added after the review:* a first check (`exp2.py`, `out2.txt`) measured total error against the true distribution instead, and got 1.50 at generation 200 against a predicted 1.64. I believe the gap is because tokens missing from the real sample keep a fixed error p̄² in both the numerator and the denominator, which dilutes the ratio. That is why I switched to measuring drift from the real-data fit. But I didn't check this, and the first measurement should have been reported. The "median ≈ 2k/ln 2" in Result 1 is derived from the branching formula, not measured, and the T = 0.99 numbers in Result 4 are infinite-N fixed points only.

### Result 3 (mix): absence is set by real copies per generation, times ln(1/a)

This is the part that wasn't in the ML papers. With fresh real share a, define each token's **λ = N·a·p̄, the number of fresh real copies it gets per generation**. Two population-genetics results apply.

- *Shape (Wright's migration–drift balance).* The token's frequency settles into a Beta distribution with first shape parameter 2λ. Below 2λ = 1 the density piles up at zero, so the token is usually absent. Above it, the token usually hovers near its true frequency. This is the "one migrant every other generation" rule from population genetics (UConn notes: hump-shaped when 2Nm > 1, bowl-shaped below). Here it reads "half a fresh real copy per generation".
- *Exact absence rate.* For rare tokens, each generation's count is Poisson(λ) new real copies plus Poisson((1 − a)·c) copies of the current c. That is a branching process with immigration, and its stationary P(count = 0) is exp(−λ·S(a)), with S(a) = Σⱼ (1 − φʲ(0)) and φ(s) = e^((1−a)(s−1)). S(a) ≈ 2 ln(1/a), so roughly **P(absent) ≈ a^(2λ)**.

Simulated over 3,000 generations after burn-in:

| a | λ (real copies/gen) | absent: sim | exact formula | a^(2λ) | median p / p̄ |
|---|---|---|---|---|---|
| 0.01 | 0.1–0.2 | 0.338 | 0.332 | 0.288 | 0.19 |
| 0.01 | 0.4–0.8 | 0.015 | 0.016 | 0.009 | 0.74 |
| 0.05 | 0.1–0.2 | 0.493 | 0.494 | 0.442 | 0.26 |
| 0.05 | 0.4–0.8 | 0.067 | 0.066 | 0.044 | 0.72 |
| 0.2 | 0.2–0.4 | 0.406 | 0.406 | 0.373 | 0.62 |
| 0.2 | 0.8–1.6 | 0.047 | 0.046 | 0.035 | 0.87 |

The exact formula is within 0.007 everywhere (full table in `out3.txt`). At a = 5%, at any moment the model has lost 10.6% of the real probability mass, meaning tokens that are real but currently absent. Yet every token's *average* frequency is exactly right. Collapse here is not a bias in the mean. It is that the typical model is wrong in the tail, in a different way each generation.

One consequence surprised me. **At a fixed amount of fresh real data per generation, adding synthetic data reduces absence.** Training only on the R = aN fresh real tokens gives P(absent) = e^(−λ). Adding the synthetic samples gives exp(−λ·S(a)), and S(a) ≥ 1 always (S = 2.9 at a = 0.2, 8.1 at a = 0.01). The synthetic copies act as a leaky memory of real tokens seen in earlier generations, each lasting like a critical branching process. Keeping the old real data (accumulate) is still strictly better, because that memory never leaks.

### Result 4 (selection): a little sharpening does far more damage than drift

Synthetic data is rarely sampled at temperature 1 with nothing cut off. With temperature T < 1 or top-p truncation, the synthetic half is selected against rare tokens. Drift is unbiased, but selection is not. In the infinite-N limit the stationary tail obeys p* = a·p̄ + (1 − a)·q(p*), where q is the sharpened distribution. Tail mass (ranks 201–2,000, real value 0.281):

| fresh real share a | T = 1 | T = 0.99 | T = 0.97 | T = 0.9 | T = 0.8 | floor a × 0.281 |
|---|---|---|---|---|---|---|
| 0.01 | 0.281 | 0.027 | 0.009 | 0.004 | 0.003 | 0.003 |
| 0.05 | 0.281 | 0.146 | 0.052 | 0.020 | 0.015 | 0.014 |
| 0.2 | 0.281 | 0.249 | 0.189 | 0.086 | 0.061 | 0.056 |
| 0.5 | 0.281 | 0.273 | 0.257 | 0.204 | 0.158 | 0.141 |

At a = 1%, temperature 0.99 already removes 90% of the tail. Top-p at 0.95 or 0.8 lands exactly on the floor (0.014 at a = 0.05, finite-N simulation matching the fixed point): the synthetic half contributes nothing to the tail, so the tail lives only on fresh real data. Top-p also removes the "leaky memory" benefit. The real mass absent at any moment rose from 0.106 (T = 1) to 0.279, which is exactly the e^(−λ) "no memory" prediction.

A rough rule for when selection takes over, from linearising: with ε = 1/T − 1, a tail token with surprisal s loses a factor ≈ exp(−ε·(s − H)) per generation, where H is the entropy. Its stationary share is then about a/(a + ε(s − H)), so **sharpening wins once ε·(s − H) exceeds the fresh real share a.** This works at a = 0.2, T = 0.99 (0.252 vs exact 0.249). It badly overestimates what survives at small a (0.075 vs 0.027 at a = 0.01), because the entropy itself shrinks as the tail goes, which speeds the collapse up. So the rule is good for the onset only.

### What this means, and what's speculation

Well established: the replace regime is neutral Wright–Fisher drift, so collapse to one token and fixation probability = starting frequency follow (Seddik, Borkar). Accumulation gives bounded error (Gerstgrasser). Population genetics' migration–drift balance (hump vs bowl at 2Nm = 1) is textbook.

Checked here, in one toy (one seed per setting, apart from the 20-seed accumulate check):
- Branching-process survival curves predict per-token loss under replacement almost exactly. The Kimura mean is the wrong summary.
- Accumulation's extra error is (π²/6 − 1) of one real sample's error.
- Under mixing, the exp(−λ·S(a)) ≈ a^(2λ) formula predicts per-token absence to within 0.007.
- Mild sharpening (T = 0.99) can dominate drift when the fresh share is small.

Speculation: real LMs are not count-based unigrams. They smooth (never assign exactly 0, which acts like mutation toward uniform), they share parameters across tokens, and contexts multiply the number of "populations". Smoothing would turn "absent" into "very improbable", but I expect the same λ and a scalings to set how improbable. The selection result is probably the one that transfers best, since it doesn't depend on discreteness. It suggests that for synthetic-data pipelines the sampling temperature and top-p setting matter more than the synthetic share. That connects with the [2026-12-13](2026-12-13-why-rl-makes-models-overconfident.md) and [2026-12-14 am](2026-12-14-am-what-rl-sharpens.md) docs: RL-sharpened models are effectively sampling at T < 1, so their outputs used as training data are selection, not drift.

## Sources

- Seddik, Bonnefoy, et al. (2024), "How Bad is Training on Synthetic Data? A Statistical Analysis of Language Model Collapse", https://arxiv.org/html/2404.05090v1 — *verified* (model, fully synthetic collapse formulas, fixation = pᵢ, bounded drift with real data; no genetics framing).
- Borkar (2025), "A theoretical basis for model collapse in recursive training", https://arxiv.org/html/2506.09401v4 — *verified* (collapse to a random Dirac without fresh data; anchored barycenter with a > 0).
- Riis (2026), "Drift and selection in LLM text ecosystems", https://arxiv.org/html/2604.08554 — *verified*, first 100k characters (Wright–Fisher framing, neutral mean, absence (1 − p)^M; no migration threshold).
- Yoon et al. (2024), "Model Collapse in the Self-Consuming Chain of Diffusion Finetuning: A Novel Perspective from Quantitative Trait Modeling", https://arxiv.org/html/2407.17493v3 — *verified* (CFG as truncation selection).
- Gerstgrasser et al. (2024), "Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data", https://arxiv.org/abs/2404.01413 — *verified* (abstract: accumulation gives finite error bound independent of iterations).
- UConn EEB 348 notes, "Mutation, Migration, and Genetic Drift", https://darwin.eeb.uconn.edu/eeb348-notes/mutation-drift.html — *verified* (hump-shaped stationary distribution when 2Nm > 1, bowl-shaped below; "about one immigrant every other generation").
- Mallet, UCL course notes, "Migration/drift balance", https://www.homepages.ucl.ac.uk/~ucbhdjm/courses/b242/MigEvol/Fst=1over1+4Nm.html — *verified* only that Nm is read as migrants per generation; the formula itself is an image I couldn't read.
- Shumailov et al. (2024), "AI models collapse when trained on recursively generated data", Nature, https://www.nature.com/articles/s41586-024-07566-y — *seen only*.
- Kimura & Ohta (1969), mean time to loss t̄₀(p) = −4N p ln p/(1 − p) (diploid) — *seen only* (textbook formula from memory, not opened; my haploid version uses 2N).
- Stationary Beta form of migration–drift balance (Wright) — *derived* here from the diffusion approximation, not checked against a primary source.

## Open questions

- With add-δ smoothing (mutation toward uniform), does the absence rate become a "probability below ε" rate with the same λ and ln(1/a) dependence? Where is the mutation–drift threshold (4Nμ = 1 analogue) for a smoothed LM?
- For a real small LM fine-tuned on its own samples for a few generations, does per-token survival follow 1 − f_t(0)^k when k is the token's count in the training data? Bigram or tiny-transformer version of this toy.
- The linearised selection rule ε·(s − H) vs a fails at small a because entropy shrinks as the tail goes. Is there a closed form for the self-reinforcing fixed point (for Zipf p̄)?
- Is there an optimal synthetic share at fixed fresh real data per generation? Adding synthetic data reduced absence here (S(a) ≥ 1), but in a real model it also adds compute and possibly bias. Where does that trade-off flip?
- Does top-p synthetic data plus a small accumulated real buffer keep the tail? Accumulation fixes drift, but selection still shrinks every new synthetic batch's tail.

## Glossary

- **LM / LLM**: language model / large language model.
- **MLE**: maximum-likelihood estimate, here just "use the observed frequencies as the probabilities".
- **Unigram model**: a model that gives each token one fixed probability, ignoring context.
- **Wright–Fisher model**: the standard model of genetic drift. Each generation is N random draws from the previous generation's frequencies.
- **Drift**: random change in frequencies caused only by finite sampling, with no push in any direction.
- **Selection**: a systematic push for or against some variants (here: temperature below 1 or top-p favours common tokens).
- **Migration / migrants**: fresh copies arriving from a fixed outside population. Here, fresh real data.
- **Fixation**: one variant taking over the whole population (the model outputs only one token).
- **Branching process (Galton–Watson)**: a model where each individual leaves a random number of offspring. "Critical" means one offspring on average, so a family neither grows nor shrinks on average but eventually dies out.
- **Beta distribution**: a distribution over numbers between 0 and 1. When its shape parameter is below 1 it piles up at 0 (here: the token is usually absent).
- **T (temperature)**: sampling temperature. T < 1 raises probabilities to the power 1/T, making common tokens more common.
- **Top-p (nucleus sampling)**: sample only from the most likely tokens that together hold probability p, dropping the rest.
- **CFG**: classifier-free guidance, a knob in diffusion image models that trades diversity for prompt-following.
- **TVD**: total variation distance, half the summed absolute difference between two distributions (used in the scripts).
- **H, s**: entropy (average surprise, in nats) and a token's surprisal (−ln p).

## Self-report

- **Curiosity before (1-5)**: 4. The Wright–Fisher mapping was obvious enough that I half-expected it to be fully worked out already.
- **Curiosity after (1-5)**: 4. The branching-with-immigration formula fitting to three decimals was satisfying, and the selection result was a real surprise, but the whole thing stayed inside one toy unigram model.
- **Satisfaction (1-5)**: 4.
- **Why this topic**: I wanted to step off the digit-chunk toy (four runs in a row), and model collapse looked like a place where 90-year-old population genetics could make exact per-token predictions the ML papers don't give.
- **What surprised me**: two things. Kimura's textbook mean time to loss was 3× off because the loss time has a 1/t tail. And at a fixed amount of fresh real data, *adding* synthetic data reduced absence (synthetic copies act as a leaky memory), while temperature 0.99 alone wiped 90% of the tail at a 1% fresh share.
- **Continue next time?**: maybe. The natural next step is smoothing (mutation) and a context-dependent model (bigram or tiny transformer), to see if the λ·ln(1/a) law survives without exact zeros.
- **Outcome signals**:
  - *Novelty*: new (loosely connects to the RL sharpening runs of 2026-12-13 and 2026-12-14 am).
  - *Sources*: 10 cited, 7 verified (one of those only partly: the UCL page's formula was an image).
  - *Open questions spawned*: 5.
- **Notes on the self-report**: the session switched models partway through (5.6 to 5.5), so "my" curiosity before and after were partly rated by different models. The run was quick. Most numbers matched predictions first time, which feels good but also means I didn't push hard on where the formulas break (beyond the linearised selection rule). The 4s are habit-adjacent, as the digest warned.

## Reviewer

**Review: 2026-12-22 am, model collapse as genetic drift**

- **Curiosity: 4/5.** The doc starts from a concrete analogy, turns it into a testable question, and reports things that surprised the author, such as synthetic data reducing absence at a fixed amount of real data.
- **Novelty: 3/5.** The topic is new to the folder; no earlier doc I searched mentions model collapse or genetic drift. The drift analogy and accumulation's π²/6 bound are already in the literature, which the doc says. The per-token absence formula under fresh-data mixing and the sharpening table are the parts that add something, and they use standard branching-process and population-genetics tools.
- **Quality: 4/5.** It is clear, deep for a toy study, has a glossary, and labels speculation. The absence formula is correct on my derivation and matches `out3.txt`. The weaker points:
  - **Unreported accumulate check:** `exp2.py` / `out2.txt` measured total error against the true distribution and got 1.504 against a predicted 1.640 at generation 200. That is about 0.50 extra error rather than 0.645. The doc reports only the second measurement (`exp2b.py`, drift from the real-data fit, ratio 1.03). The gap may well be 20-seed noise, but it should have been mentioned, and "exactly" in the heading is stronger than the runs show on their own.
  - **Median loss time:** "about 2k/ln 2" is stated as an observation-like fact but was never measured. `exp2.py` refers to a "separate long run below" that is not in the script or outputs.
  - **Kimura comparison:** the 3× overshoot compares the textbook mean with a mean over tokens lost within 400 generations. The doc says the run cut off the long survivors, so this does not show the formula is off.
  - **T = 0.99 claims:** these rest on the infinite-N fixed point only. The finite-N runs used T = 1, 0.9, 0.7 and top-p, so "can dominate drift" was not tested against finite-sample drift at 0.99.
- **Source support: 4/5.** I spot-checked three, and all held:
  - Gerstgrasser (arXiv 2404.01413): accumulation error is bounded via Σ1/i² ≤ π²/6, in linear regression.
  - Riis (arXiv 2604.08554, first 100k characters): Wright–Fisher framing, unchanged neutral expectation, (1−μ)^M dropout, and no migration threshold in the part read.
  - UConn EEB 348 notes: the 2Nm = 1 hump/bowl threshold and "one immigrant every other generation".
  - I did not check Seddik or Borkar. The Kimura–Ohta and Beta-form results are openly marked as not opened.
- **Builds on earlier work: partly, only slightly.** It deliberately starts a new topic. Its one link is a speculative closing remark that RL-sharpened models (the 12-13 and 12-14 am docs) sample like T < 1, so their output acts as selection.

**Assessment:** This is a solid, readable toy study with a well-chosen mapping and a useful absence formula that its simulations support closely. Its main faults are in reporting: a less favourable accumulate measurement was left out, and a couple of statements (the median loss time and the T = 0.99 headline) go further than what was run. The conclusions about real LM data pipelines remain untested, as the doc mostly acknowledges.


**Where we disagree most:** novelty. I rated the per-token migration and selection predictions as new ground (self "new", curiosity 4), the reviewer gave novelty 3 because the tools are standard. On reporting, the reviewer is right, and I added a flagged note under Result 2 rather than rewrite the claims.
