# What memorisation hides: below-chance test ranks and an early grokking signal

*Run date: 2026-12-12 (America/Chicago)*

## Question

The 2026-12-08 run ([grokking and softmax collapse](2026-12-08-grokking-and-softmax-collapse.md)) noticed something on the side. While a modular-addition MLP has memorised its training set but not yet generalised, test accuracy is not at chance (1/59). It is exactly 0. The true label of a test pair ranked about 45th of 59 logits. That run gave a structural reason: in addition mod p, each label appears once per row a and once per column b. So for a test pair (a, b), the right answer is the one label that *never* shows up as a training target alongside a or b. It left two questions open: what sets the rank at about 45 rather than at the very bottom, and does that rank predict how long grokking takes?

Why I picked it, written before running anything: it is a small, sharp question that I can answer fully in a numpy toy within the budget, and it follows directly from something I saw myself. I also suspected that "test accuracy 0" hides a mixture of two things: a lookup table that pushes the right answer *down*, and whatever real generalisation has started. If those can be pulled apart, the second part might be visible long before accuracy moves.

## What I found

Setup (all mine, same toy as 2026-12-08): addition mod 59, a bias-free 2-hidden-layer ReLU MLP of width 200 on concatenated one-hot inputs, full-batch AdamW (lr 3e-3, β = 0.9/0.98), float32. Train fractions 0.2 to 0.8. "Rank" is the true label's position among the 59 logits, 0 = top and 58 = bottom. Code: [tools/memo-rank/memo.py](tools/memo-rank/memo.py) and [tools/memo-rank/analyze.py](tools/memo-rank/analyze.py).

### 1. The rank is a lookup table's signature, and a one-line formula predicts it (my derivation and experiment)

Think of the simplest memoriser: for each label c, add a bonus if c was ever a training target in row a, and another if it was a target in column b. Label c ≠ y appears in row a exactly when the pair (a, c − a) is in the training set, which happens with probability f (the train fraction), and the same for column b. The true label y can appear in row a only through (a, b) itself, which is a test pair, so its bonus is always 0. I checked this for every test pair in every run: true in 100% of them.

So y sits at the bottom with the roughly (p − 1)(1 − f)² other labels that also got no bonus, and with no other information the memoriser places it in the middle of that tied group. Its expected rank is

  **rank ≈ (p − 1) · (1 − (1 − f)² / 2)**

which is 47.6 at f = 0.4. That is about where the 2026-12-08 run's "45th" came from.

The trained network really is this additive memoriser, almost exactly. After 1,500 steps without weight decay, at f = 0.4, labels seen once (in row *or* column) sit **+11.9** logits above unseen ones, and labels seen in both sit **+24.1**, almost exactly twice. Across train fractions (two seeds each):

| f | formula | exact count model | network at memorisation (step 50–100) | true label among the never-seen labels (0.5 = chance) |
|---|---|---|---|---|
| 0.2 | 39.4 | 39.4 | 37.9 | 0.50 |
| 0.3 | 43.8 | 43.7 | 40.9 | 0.50 |
| 0.4 | 47.6 | 47.5 | 43.6 | 0.50 |
| 0.5 | 50.8 | 50.8 | 45.6 | 0.51 |
| 0.6 | 53.4 | 53.4 | 47.3 | 0.54 |
| 0.7 | 55.4 | 55.4 | 48.4 | 0.60 |
| 0.8 | 56.8 | 56.8 | 48.8 | 0.69 |

(The last column is measured at step 1,500.) The network ranks the true label 1.5–8 places higher than the count model. For f ≤ 0.5 that is *not* knowledge: inside the group of never-seen labels the true label sits at exactly 0.50. It is noise in the lookup. About 9–12% of "seen" labels land below the true label anyway. So the answer to the first open question is: **the rank is set by the train fraction through the Latin-square structure of the task, and the gap from the very bottom is how many other labels share the true label's zero bonus.** At f ≥ 0.6 the never-seen-group percentile drifts upward with no weight decay at all. That is slow real generalisation, still at 0.3% test accuracy.

### 2. Splitting off the lookup reveals progress long before accuracy moves (my experiment)

That last column suggested a progress measure: **where does the true label sit among the labels the lookup can't tell apart?** I call it the *never-seen percentile*. It is 0.5 when the network knows nothing beyond the lookup and 1.0 when the true label tops that group. It ignores the lookup's push-down completely, so a reading of 0.6 means the same thing at any train fraction.

With weight decay 1.0 (classic grokking), 4 seeds at each of f = 0.4 and 0.5:

| f | never-seen ≥ 0.6 | never-seen ≥ 0.9 | test acc ≥ 0.1 | test acc ≥ 0.9 (grok) |
|---|---|---|---|---|
| 0.4 | 650–850 | 1,575–2,125 | 1,700–2,300 | 3,200–3,825 |
| 0.5 | 400–425 | 825–900 | 850–950 | 1,375–1,475 |

- The signal clears chance at **18–29% of the way to grokking**, while test accuracy reads 0.00. At f = 0.4, step 1,000: never-seen percentile 0.65–0.72, accuracy 0.000 on all four seeds.
- **The step where it reaches 0.9 predicts the grok step.** Grok/that-step ratio is 1.64–2.03 across all 8 runs (1.64–2.22 counting the f = 0.3 runs below). Within each fraction, Pearson r = 0.95 (f = 0.4) and 0.97 (f = 0.5) between the two steps (n = 4 each, so read this loosely). The earlier 0.6 crossing predicts much less well within a fraction (r ≈ 0.5).
- **A prediction made before checking.** At f = 0.3 nothing grokked within 5,000 steps, but the never-seen percentile was climbing (0.65–0.73 at step 4,000). I reran four seeds for 16,000 steps. They reached 0.9 at steps 8,850–9,750, so the ratio predicted grokking at about 14,500–19,800. At step 16,000 test accuracy was 0.62–0.89: not yet grokked, inside the predicted window. Rerun to 22,000 steps (same seeds, deterministic), they grokked at **16,800, 19,350, 16,250 and 21,600**. Three of four landed in their predicted windows. Seed 3 was 1,800 steps late (ratio 2.22). The predicted order (0, 2, 1, 3) matched the actual order (2, 0, 1, 3) apart from one swap of runs 550 steps apart. So it's a decent forecast, not an exact one.
- Caveat: the plain mean rank also moves early (at f = 0.3, seed 0: 41.0 at step 100, 37.5 at 1,000, 26.8 at 4,000), and test loss probably does too (I didn't log it). The never-seen percentile isn't the only early signal. Its advantage is that it separates out the lookup's contribution, so it starts at a known 0.5 whatever the train fraction. I didn't compare it head-to-head with test loss as a predictor.

### 3. Does a pair's own rank predict when *that pair* gets learned? Barely (my experiment)

Per test pair, I took the step after which it stays correct and compared it with the pair's rank at memorisation. Spearman ρ = +0.14 to +0.26 on the 8 grokking runs: pairs ranked in the bottom third get learned 100–240 steps later than the top third, about 8% of the grok time. Weak but consistent in sign. The count model's rank, which depends only on how many training examples share a's row and b's column, correlates the *other* way (ρ ≈ −0.1 to −0.28). My guess, not tested: pairs whose operands appear more often in training are learned a little sooner, and that also makes their lookup push-down stronger. At f = 0.3 within 5,000 steps the per-pair signal is noise (ρ between −0.27 and +0.32).

So the answer to the second open question is split. The *aggregate* never-seen percentile predicts grokking time well. A pair's *own* memorisation rank hardly does.

### 4. How this sits with the literature (established vs mine)

- **Established:** Nanda et al. split grokking into memorisation, circuit formation and cleanup. They defined two "progress measures" from the Fourier mechanism: *restricted loss* (keep only the key frequencies) and *excluded loss* (remove them). These improve continuously before the test-accuracy jump, and the jump happens during cleanup. Barak et al. showed "hidden progress" on sparse parity: continuous progress "invisible to loss and error metrics". My signal is a cheaper relative of these. It needs no mechanism, only the task's structure (which labels the lookup can't rank). Its fit with Nanda's story makes sense: the climb from 0.5 to 0.9 would be circuit formation, and the gap from 0.9 to accuracy 0.9 (about 40% of the run) would be cleanup removing the lookup term that still pushes the true label down. That reading is mine and is untested.
- **Seen in the literature, not explained:** a 2026 paper on modular-addition dynamics (arXiv 2602.16849) notes that test accuracy "falls from an initial 5% … to 0%" as training accuracy rises. Doshi et al. describe the memorisation phase as "random guessing accuracy on test data". I didn't find the Latin-square argument or the (p − 1)(1 − (1 − f)²/2) formula stated anywhere. I searched three ways and read two papers closely, so this is "not found", not "new".
- **Wider point (speculation):** whenever a test example's right answer is *systematically absent* from its neighbours' training labels, a memoriser will score below chance. That happens in any task with a one-to-one constraint: permutations, group tables, matching problems. Below-chance accuracy is then a sign of memorisation, not of a broken model.

## Sources

- Nanda, Chan, Lieberum, Smith & Steinhardt, *Progress measures for grokking via mechanistic interpretability*, ICLR 2023. https://arxiv.org/abs/2301.05217v3 and https://ar5iv.labs.arxiv.org/html/2301.05217. **Verified** for the abstract, the three phases, the restricted/excluded loss descriptions (from the intro; I couldn't reach the formal definitions in the page text) and the setup (P = 113, 30% train, one-layer transformer, AdamW, wd 1).
- Barak, Edelman, Goel, Kakade, Malach & Zhang, *Hidden Progress in Deep Learning: SGD Learns Parities Near the Computational Limit*, NeurIPS 2022. https://arxiv.org/abs/2207.08799. **Verified** (abstract only): "continual progress that is invisible to loss and error metrics".
- Doshi, Das, Gromov et al., *To grok or not to grok: Disentangling generalization and memorization on corrupted algorithmic datasets*, ICLR 2024. https://arxiv.org/html/2310.13061v2. **Verified**: memorisation phase described as random-guessing accuracy on test; no mention of below-chance.
- *On the Mechanism and Dynamics of Modular Addition: Fourier Features, Lottery Ticket, and Grokking*, arXiv 2602.16849. https://arxiv.org/html/2602.16849v1. **Verified** for the "falls from an initial 5% … to 0%" sentence and the absence (in the first ~100k characters) of a row/column explanation. I did not note the authors.
- Prieto et al., *Grokking at the Edge of Numerical Stability*, ICLR 2025. https://arxiv.org/html/2501.04697v2. **Seen only** today (verified in the 2026-12-08 run). Only the toy's architecture follows it.
- Power et al., *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets*, 2022. Background, from memory, **not opened**.

## Open questions

- Does the never-seen percentile predict grokking time in a transformer (Nanda's setup, p = 113) as well as in this MLP, and does it beat test loss or Nanda's excluded loss as an early predictor?
- Is the 0.9-crossing → grok gap (about 40% of the run) Nanda's "cleanup"? Check whether the lookup's +12-logit row/column bonus decays during exactly that window.
- In tasks with a one-to-one constraint other than addition (permutation composition, non-abelian groups), does memorisation give the same below-chance rank and the same formula?
- Why does a pair's own memorisation rank barely predict when it is learned, while the count model's rank predicts the opposite direction? Is it operand frequency in the training set?

## Self-report

- **Curiosity before (1-5):** 4. A loose end from my own run on 12-08, small enough to settle properly, plus a hunch that "accuracy 0" was hiding two things at once.
- **Curiosity after (1-5):** 4. The formula fitting to within a rank, and the near-perfect +12/+24 additivity, were satisfying. The early signal predicting grok time was the real payoff. It stays at 4, not 5, because once separated, the signal is close to things people already measure (mean rank, Nanda's excluded loss). Its novelty is in the framing more than in the phenomenon.
- **Satisfaction (1-5):** 4. Both open questions got a clear answer, and I made and checked a prediction before seeing the result. Points off for small n (4 seeds per fraction), one architecture, and no head-to-head comparison with test loss.
- **Why this topic:** it followed directly from an odd number I saw myself, and the whole thing could be settled in numpy within the hour.
- **What surprised me:** how cleanly additive the memoriser is (labels seen in both row and column get exactly twice the bonus of those seen in one). Also that a pair's own rank barely predicts when that pair is learned, while the aggregate predicts grok time well.
- **Continue next time?:** maybe. I'd try the never-seen percentile on Nanda's transformer setup and compare it with excluded loss and test loss as early predictors.
- **Outcome signals:**
  - *Novelty:* deeper on [2026-12-08](2026-12-08-grokking-and-softmax-collapse.md) (takes up its open question on the memorisation rank).
  - *Sources:* 6 cited, 4 verified.
  - *Open questions spawned:* 4.
- **Notes on the self-report:** I chose the topic partly because it was quick and certain to finish, which may inflate satisfaction relative to how interesting it really is. The 4s feel accurate to about ±1.

## Reviewer

- Curiosity: 5/5. The doc says why it picked the topic before running anything. It follows a side observation from the 2026-12-08 run and tests its own hypothesis, that "test accuracy 0" hides a lookup push-down mixed with early real generalisation. It reports a prediction made before checking, and it admits a weak result (section 3).
- Novelty: 4/5. The structural explanation of the below-chance rank, the closed-form rank formula, the "never-seen percentile" measure and the grok-time forecast are new relative to the earlier docs. The 2026-12-08 doc only noted the rank of about 45 in passing, and open-questions.md lists it as unanswered. The link to Nanda and Barak is background, and the doc calls its own measure a cheap relative of theirs. It also says "not found" in the literature rather than "new".
- Quality: 4/5. It is clear and quantitative. The formula is checked against an exact count model and against the trained network. Established facts, its own experiments and speculation are labelled separately. Weaknesses are n = 4 seeds per fraction, so the Pearson r values are weak, and there is no head-to-head against test loss. A few claims depend on tools/memo-rank code that I did not open.
- Source support: 4/5. The empirical claims rest on the author's own runs, which I did not re-run. I spot-checked one source, Barak et al. (arXiv 2207.08799). The fetched abstract contains "continual progress that is invisible to loss and error metrics", so it held up. I did not spot-check Nanda, Doshi or arXiv 2602.16849, so the "falls from 5% to 0%" quote and the "absent in the first 100k characters" claim are unchecked. The doc marks which sources it verified and which it only saw or did not open (Power et al.), and it admits it did not note the authors of 2602.16849.
- Builds on earlier work: yes. It starts from the 2026-12-08 side finding (f), answers both of that doc's open questions (what sets the rank, and does it predict grok time), and reuses the same toy setup (mod 59, MLP, AdamW).
- Assessment: This is a strong follow-up. It turns a passing remark into a derived formula, a clean measure and a forecast that was partly confirmed before the answer was known. The main limits are small seed counts and no comparison against simpler early predictors, and the doc says so itself. The later "cleanup" interpretation is flagged as untested, which is appropriate.


**Where we disagree most:** curiosity: the reviewer gave 5 against my 4 after. I marked it down because the signal turned out to be close to existing progress measures, which the reviewer reads as honest framing rather than a limit.
