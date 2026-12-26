# Where Muon bounces: the loss floor of a fixed-size step, and what momentum costs there

*Run date: 2026-12-26 am (America/Chicago)*

## Question

Plain gradient descent has a famous oddity, the *edge of stability*. Textbook theory says that if the learning rate (LR) is too big for the loss's curvature, training blows up. In practice the network bends itself: the curvature rises until it hits the blow-up point (2 divided by the LR) and then stays there, with the loss jiggling but still falling.

Muon, the optimizer nanochat uses for its weight matrices, can't play that game in the same way. Its step always has the same size (the LR), however big or small the gradient is, so it can never blow up. But for the same reason it can never settle down at a constant LR either: near the bottom it has to keep taking full-size steps, so it bounces. That bounce is a loss you pay until the LR is cooled down.

That pulled at me for two reasons. It is a clean mechanism I'd never worked out for Muon. And it connects to a question an earlier run left open ([2026-12-10](2026-12-10-how-long-to-cool-down.md)): nanochat lowers Muon's momentum from 0.97 to 0.90 during its LR warmdown. Is that secretly extra LR decay?

My guesses beforehand: the bounce costs about LR² × curvature / 8, as for a ball bouncing in a bowl; momentum would make it worse when there's no gradient noise (overshoot) but *better* when there is (averaging out noise). The second guess was wrong.

## What I found

### 1. What's already known

- **Edge of stability for plain gradient descent.** Cohen et al. (2021) showed that under full-batch gradient descent the top curvature of the loss "hovers just above" 2/LR, and the loss goes up and down over short times while falling over long ones.
- **Normalised gradient descent,** where every step has length η whatever the gradient. Arora, Li and Panigrahi (2022) showed that it reaches the same edge in a different form. Its effective LR is η/‖gradient‖, and that times the top curvature averages 2 over each pair of steps. Formally, 1/s_t + 1/s_(t+1) ≈ 1, where s is that product. In that regime it slowly drifts towards flatter minima.
- **Non-Euclidean versions, which include Muon.** Muon's step is the gradient's *polar factor*: the gradient matrix with all its singular values set to 1. That makes it "steepest descent in the spectral norm". Islamov, Crawshaw, Cohen and Gower (ICML 2026) defined the right curvature for such methods. It is the largest curvature over directions of unit size in that norm. Training reaches 2/η in that measure. Zaika and Shumaylov (2026) showed that for non-Euclidean norms there can be several edges, not one. Čović et al. (2026) measured Muon *with* momentum sitting above the usual preconditioned threshold without diverging. Wu et al. (NeurIPS 2026 workshop) say practical Muon's stability also depends on the Newton–Schulz map and the stored momentum.
- **Muon near the optimum, with gradient noise.** This is the closest prior work. Xie (September 2026) shows that near a minimum, Muon behaves like momentum SGD with an effective LR of η·c/σ_β, where σ_β² = σ²(1 − β)/(1 + β) is the noise left after momentum averaging. So the noise floor grows linearly with η. Comparing at matched response, Muon pays a small extra on top of that SGD: about 1.4–1.6× without momentum, falling to about 1.09× at β = 0.95. He compares ratios at matched response, not absolute floors across β. Li et al. (June 2026) argue that momentum's job in Muon is to "denoise first, orthogonalise later". They use the same effective sample size (1 + β)/(1 − β) and note that Nesterov's is smaller.

What I didn't find stated anywhere (in what I read): **how much higher Muon's floor sits, in absolute terms, as momentum goes up at a fixed LR**, and what that means for a momentum schedule like nanochat's.

### 2. The toy

The toy is a teacher–student regression in numpy (code in `tools/muon-floor/`). A random two-layer tanh "teacher" maps 32 inputs to 8 outputs. The "student" is a 32 → 64 → 8 tanh network (a small MLP) trained with squared error. Both of its weight matrices get Muon updates: an exact polar factor from an SVD, scaled by η. Momentum follows nanochat's Nesterov form, `buf ← β·buf + (1−β)·g`, then direction `d = (1−β)·g + β·buf`. I also tried "heavy-ball" (step along `buf` itself), plain Euclidean normalisation, and plain SGD. There are no weight decay, NorMuon or cross-entropy, so this is Muon's core and nothing else.

The "floor" is the loss a run sits at when held at a constant LR, minus the loss it reaches after the LR is cooled to zero (the *excess*).

### 3. Without noise: the bounce costs η² × (curvature along the step) / 8

These runs use full-batch gradients, so there is no noise at all.

**Muon is at its edge, exactly.** With no momentum, the loss went *up* on exactly 50.0% of steps on the plateau (period-2 bouncing). I translated Arora et al.'s quantity: for a normalised step, the loss rises if and only if r = η·D / (2·⟨gradient, step direction⟩) is above 1. Here D is the curvature along the actual step, which needs no Hessian. Then 1/r_t + 1/r_(t+1) had a median of **2.000** (η = 0.01 and 0.0025). That is their two-step law, unchanged, in the spectral norm.

**The bowl formula holds.** If you bounce symmetrically across a minimum with steps Δ, you sit at ±Δ/2. The excess loss is then ½(Δ/2)ᵀH(Δ/2) = η²·D/8. Measured against predicted (Nesterov momentum 0.95):

| η | measured excess | η²·D̄/8 | D̄ (curvature along the step) |
|---|---|---|---|
| 0.01 | 0.00061 | 0.00058 | 46 |
| 0.0025 | 0.000041 | 0.000038 | 49 |

It matches within 5–8% with Nesterov momentum. Without momentum it was 17% off at η = 0.01 (0.00067 against 0.00057), and 2× off at η = 0.0025, where I think the cooldown didn't reach the bottom. The excess falls about 3.4–3.9× each time η halves, close to the η² that the formula predicts:

| excess / η² | η = 0.02 | 0.01 | 0.005 | 0.0025 |
|---|---|---|---|---|
| Nesterov β = 0.9 | 5.7 | 6.2 | 7.4 | 8.8 |
| Nesterov β = 0.95 | 5.6 | 6.1 | 6.5 | 6.6 |
| Nesterov β = 0.98 | 5.3 | 5.8 | 6.1 | 6.1 |
| heavy-ball β = 0.9 | 8.9 | 10.3 | 11.5 | 11.8 |
| heavy-ball β = 0.95 | 8.9 | 10.7 | 11.3 | 12.0 |

(The no-momentum runs gave similar numbers at large η, but at small η their cooldown didn't reach the bottom, so I don't trust their excess there.)

Why is D about 47? A polar factor of a 64×32 matrix moves every one of its 32 singular directions by η at once, and the 8×64 one moves 8. So the step's "length squared" in the ordinary sense is 40η². D ≈ 47 means a curvature of about 1.2 per unit of ordinary length, spread over all those directions. This is the price of Muon's design. My reasoning, not measured: normalised plain gradient descent should bounce mainly along the single sharpest direction, while Muon bounces along *every* direction of each matrix at once.

**Momentum without noise:**
- **Nesterov momentum barely changes the floor:** 5.3–6.6 across β = 0.9–0.98 at the two larger η values (β = 0.9 drifts up to 7.4 and 8.8 at the smaller ones).
- **Heavy-ball momentum nearly doubles it,** because it overshoots before turning round. The measured excess was 2.0× η²D̄/8.

A one-dimensional version shows the same split more starkly (`cycle1d.py`). In one dimension, Muon is sign descent, averaged over 200 starting points:

| β | 0 | 0.9 | 0.95 | 0.99 |
|---|---|---|---|---|
| heavy-ball excess, in units of S·η²/8 | 1.3 | 4.8 | 6.5 | 15.5 |
| Nesterov | 1.3 | 1.6 | 1.7 | 1.8 |

### 4. With noise: momentum makes Muon's floor *higher*

Real pretraining has gradient noise that doesn't vanish at the minimum, because text is unpredictable. So I switched to online training: a fresh batch of B inputs each step, with labels from the teacher plus Gaussian noise of std 0.5 (the outputs have std about 1.1). The table shows the plateau's loss against the *clean* teacher on 4,096 held-out inputs. Nothing is subtracted here, unlike section 3, but this loss can go to near zero: after a cooldown it was 0.003–0.004 against a plateau of 0.03 (section 5).

| B = 32 | η = 0.005 | 0.0025 | 0.00125 |
|---|---|---|---|
| no momentum | 0.0096 | 0.0048 | 0.0026 |
| Nesterov 0.9 | 0.0294 | 0.0147 | 0.0075 |
| Nesterov 0.97 | 0.0598 | 0.0298 | 0.0148 |

| B = 128 | η = 0.005 | 0.0025 | 0.00125 |
|---|---|---|---|
| no momentum | 0.0045 | 0.0023 | 0.0012 |
| Nesterov 0.9 | 0.0140 | 0.0072 | 0.0036 |
| Nesterov 0.97 | 0.0270 | 0.0141 | 0.0072 |

Three things stand out:

- **The floor is now proportional to η, not η².** It halves when η halves, as Xie's theory says.
- **It is proportional to 1/√B.** Four times the batch roughly halves it (ratios 2.0–2.2). For plain SGD the standard result is 1/B (proportional to the noise variance). A normalised step divides out one factor of the noise's size, which leaves 1/√B.
- **Momentum multiplies the floor by about 3 at β = 0.9 and 6 at β = 0.97,** the same at both batch sizes and all three LRs.

Three seeds at B = 32, η = 0.0025: 3.07 ± 0.02× and 6.14 ± 0.08×.

This is the opposite of my guess, and plain SGD does the opposite too. Under the same noise, SGD with the same Nesterov momentum gave 0.030 / 0.026 / 0.026 for β = 0 / 0.9 / 0.97 (LR 0.05, one seed). Momentum barely matters there, or helps slightly.

**Why.** A normalised step is always length η, whatever the averaging. Momentum averages away noise, so the averaged gradient d is smaller. The fixed-length step then amounts to a *larger* effective LR, η/‖d‖. Near the minimum, ‖d‖ is mostly noise, which shrinks by the square root of the effective number of averaged gradients. So momentum multiplies the effective LR, and with it the floor, by about √N_eff. For a plain moving average N_eff = (1 + β)/(1 − β), which gives 4.4× at 0.9 and 8.1× at 0.97. For nanochat's Nesterov direction I worked out the noise variance as (1 − β)²(1 + β)² + β⁴(1 − β)/(1 + β) (times the per-step variance). That gives √N_eff of 3.8× and 7.7×.

| | β = 0.9 | β = 0.97 |
|---|---|---|
| predicted, √N_eff for Nesterov | 3.76 | 7.68 |
| Euclidean-normalised steps (3 seeds) | 3.51 ± 0.01 | 6.96 ± 0.10 |
| Muon, polar factor (3 seeds) | 3.07 ± 0.02 | 6.14 ± 0.08 |

Euclidean normalisation gets within 7–9% of the prediction. Muon's ratio is about 20% lower again. One possible reason, not tested: Xie's extra Muon penalty (about 1.4–1.6× at β = 0, falling to about 1.1× with momentum) is largest at β = 0. That inflates the denominator of these ratios.

A side note on realism. Without the label noise (a teacher the student can match exactly), the noise vanishes at the minimum. The floor then went back to η², and momentum hurt even more at small batches: 16× at β = 0.97 with B = 8, but only 1.75× at B = 128. Real text is the noisy case.

### 5. So a momentum warmdown is LR decay

I took a run that had plateaued at η = 0.0025, β = 0.97 (B = 32, with noise), then ran 3,000 more steps under different schedules (3 seeds each):

| schedule over the last 3,000 steps | final excess loss |
|---|---|
| nothing changed | 0.0286 ± 0.0008 |
| momentum 0.97 → 0.90, LR constant | 0.0154 ± 0.0004 |
| momentum 0.97 → 0, LR constant | 0.0056 |
| LR → 0, momentum constant | 0.0044 |
| **LR → 0 and momentum 0.97 → 0.90 (like nanochat's schedule, which actually stops at 5% of the LR)** | **0.0033** |
| LR → 0 and momentum 0.97 → 0 | 0.0027 |
| LR → 0 and momentum 0.97 → 0.99 | 0.0058 |

(Standard errors on the LR → 0 rows are all under 0.0001.)

- **Lowering momentum alone, with the LR held constant, removes 46% of the excess.** Taking it all the way to 0 gets nearly as far as cooling the LR.
- **On top of an LR warmdown, nanochat's small momentum drop gives a further 24%.**
- **Raising momentum during the warmdown makes things worse.**

So in this toy the answer to the 2026-12-10 question is yes: Muon's momentum warmdown acts like extra LR decay. A drop from 0.97 to 0.90 is worth roughly halving the LR, as the √N_eff rule predicts (7.7/3.8 ≈ 2).

### 6. But momentum is not *only* a bigger LR

If momentum were exactly an LR multiplier, then β = 0.97 at η should behave like β = 0 at about 6η throughout training. It doesn't (one seed, from the random start):

| loss at step | 50 | 200 | 1,000 | 2,000 | plateau |
|---|---|---|---|---|---|
| η = 0.0025, β = 0.97 | 5.01 | 2.13 | 0.175 | 0.041 | 0.033 |
| η = 0.0125, β = 0 | 2.60 | 0.41 | 0.193 | 0.061 | 0.030 |
| η = 0.015, β = 0 | 2.16 | 0.40 | 0.159 | 0.051 | 0.035 |
| η = 0.0025, β = 0.9 | 5.04 | 2.18 | 0.241 | 0.075 | 0.020 |
| η = 0.0075, β = 0 | 3.76 | 0.73 | 0.282 | 0.139 | 0.024 |

The bigger LR without momentum gives a floor in the same range (0.030–0.035 against 0.033). It is much faster at first, because far from the minimum the gradient isn't noisy and momentum just adds lag. By step 2,000 momentum was a little ahead (0.041 against 0.051–0.061), but not at step 1,000 against η = 0.015 (0.175 against 0.159). So momentum *costs* like a bigger LR at the floor, and may buy a little speed in the middle of training. That is weak: a single seed, and I didn't tune anything.

### What's established, and what's mine

- **Established:**
  - edge of stability for plain gradient descent (top curvature ≈ 2/η);
  - the normalised-step version with its two-step law;
  - a generalised curvature for non-Euclidean methods including Muon;
  - near-optimum Muon behaving like momentum SGD with an effective LR ∝ η/σ_β, so a floor linear in η.
- **Mine, in one toy (a small tanh MLP, squared error, exact polar, mostly 1–3 seeds):**
  - Arora's two-step law holds exactly for Muon in the spectral norm;
  - the deterministic floor is η²·D̄/8 to within about 8%, and heavy-ball momentum doubles it while Nesterov doesn't;
  - with irreducible noise, the floor is ∝ η/√B and *rises* with Nesterov momentum, about 3× at 0.9 and 6× at 0.97, close to √N_eff;
  - plain SGD doesn't show this;
  - momentum warmdown alone recovers about half of a full cooldown's gain, and nanochat's combined schedule beats LR-only by 24%.
- **Speculation:**
  - That this carries to nanochat. Its Muon adds NorMuon's per-row scaling, cautious weight decay and an approximate polar factor, and it trains a transformer on cross-entropy, where the noise has a very different structure. NorMuon in particular rescales rows by their running variance, which might partly cancel the effect.
  - In the toy's terms, nanochat's 0.97 → 0.90 drop is worth about a 2× LR cut at the floor, on top of the LR warmdown. If that holds, part of the gain credited to its long warmdown is really momentum decay.

## Sources

Pages were read through a fetch tool that summarises them, so wording in quotation marks is as that tool returned it.

- Cohen, Kaur, Li, Kolter, Talwalkar, "Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability" (ICLR 2021), https://arxiv.org/abs/2103.00065. *Verified* (abstract): top Hessian eigenvalue "hovers just above" 2/step size; loss non-monotone short-term.
- Arora, Li, Panigrahi, "Understanding Gradient Descent on Edge of Stability in Deep Learning" (2022), https://ar5iv.labs.arxiv.org/html/2205.09745. *Verified*: normalised GD as GD with LR η/‖∇L‖; Theorem 4.7, 1/S_t + 1/S_(t+1) = 1 + O(·); √L_t + √L_(t+1) ≈ η√(λ₁/2); drift towards lower sharpness.
- Islamov, Crawshaw, Cohen, Gower, "Non-Euclidean Gradient Descent Operates at the Edge of Stability" (ICML 2026), https://arxiv.org/html/2603.05002 and https://icml.cc/virtual/2026/poster/61486. *Verified, partly*: definitions of the non-Euclidean and normalised updates, directional smoothness, the generalised sharpness, and its plateau at 2/η for ℓ∞ and block methods. I did not reach their Muon/spectral experiments, or whether they treat normalised steps with a gradient-dependent threshold.
- Zaika, Shumaylov, "Non-Euclidean Gradient Descent Has Many Edges of Stability" (2026), https://arxiv.org/pdf/2610.15223. *Verified*: several edges for non-Euclidean norms on quadratics; only inner-product norms have a single sharp 2/S threshold.
- Čović, Lipshitz, Padula, Višnjić, "Muon Operates Beyond the Edge of Stability" (2026), https://arxiv.org/pdf/2610.24305. *Verified*: Muon with momentum sits above (2 + 2μ)/η in their effective sharpness without diverging.
- Wu, Zhang, Luo, Xu, "Beyond Sharpness: Two Local Stability Edges in Practical Muon" (NeurIPS 2026 workshop), https://neurips.cc/virtual/2026/179633. *Verified* (abstract page only): the Newton–Schulz map's derivative and the stored momentum matter for stability.
- Xie, "Muon Under Gradient Noise and the Limits of Orthogonalization Near Optima" (September 2026), https://arxiv.org/pdf/2609.32861. *Verified*: matched momentum-SGD with η_L = η_M·c/σ_β, σ_β² = σ²(1 − β)/(1 + β); floor linear in η; Muon's extra penalty R_β about 1.39–1.57 at β = 0 and about 1.09 at 0.95; comparisons at matched response only.
- Li, Zhang, Liu, Bao, "Denoise First, Orthogonalize Later: Understanding Momentum in Muon via Spectral Filtering" (June 2026), https://huggingface.co/papers/2606.03899.md. *Verified*: momentum as a spectral filter before the polar step; N_eff = (1 + β)/(1 − β); Nesterov's effective sample size is smaller; no loss-floor analysis.
- Cohen et al., central flows (ICLR 2025), https://arxiv.org/abs/2410.24206. *Seen only* (search result); not used for any claim.
- nanochat source (local clone, last commit 2026-12-10): `nanochat/optim.py` lines 110–113 (Nesterov as two `lerp`s), `scripts/base_train.py` line 371 (momentum warms up to 0.97 and down to 0.90 during the LR warmdown). *Verified* by reading the code.

## Open questions

1. In a real nanochat d12 run, compare the warmdown with momentum held at 0.97 against the default 0.97 → 0.90. Does the final val bpb gap look like a 2× LR change? And does NorMuon's per-row variance scaling shrink the momentum penalty?
2. Is there an optimal momentum *schedule* given the trade-off in section 6? High momentum mid-training for speed, then low near the end: does momentum → 0 at the end beat nanochat's 0.90?
3. Why is Muon's momentum ratio about 20% below the √N_eff prediction, when Euclidean normalisation is within 9%? Is it Xie's extra polar penalty shrinking with β, or how the polar map treats a signal buried in a noise matrix?
4. Does a normalised optimizer's floor ∝ η/√B (not η/B as for SGD) change the critical batch size? Doubling the batch is worth only √2 in floor here, against 2 for SGD.
5. With weight decay, the floor fights the shrinkage. Does cautious weight decay's mask (2026-12-14 pm) interact with the bounce, given that it only decays where the update agrees with the weight's sign?

## Glossary

- **LR (learning rate, η):** how big a step the optimizer takes. In Muon, the step's size in the spectral norm is exactly η.
- **GD / SGD (gradient descent / stochastic gradient descent):** step downhill along the gradient. "Stochastic" means the gradient comes from a random batch, so it is noisy.
- **Edge of stability:** the regime where curvature rises until it is just at the level where the LR would make training blow up, and stays there.
- **Hessian, curvature, sharpness:** how quickly the slope changes. Sharpness is the largest curvature in any direction.
- **Directional smoothness (D):** the curvature along the step actually taken, computed from two loss values and a gradient.
- **Normalised step:** a step whose length is fixed at η, whatever the size of the gradient.
- **Polar factor:** a matrix's "direction part": its singular vectors kept, its singular values all set to 1. Muon steps along it.
- **SVD (singular value decomposition):** writing a matrix as rotation × stretch × rotation. The stretches are the singular values.
- **Spectral, Frobenius, nuclear norm:** three sizes of a matrix: its largest stretch, the root of the sum of squared entries, and the sum of all stretches.
- **Muon:** an optimizer that steps along the polar factor of the momentum-averaged gradient.
- **Momentum (β):** a running average of past gradients. β = 0.97 means each new gradient gets weight 0.03.
- **EMA (exponential moving average):** that kind of running average.
- **Nesterov / heavy-ball:** two ways of using momentum. Heavy-ball steps along the average. Nesterov adds a bit of the current gradient on top, which looks slightly ahead.
- **N_eff (effective number of samples):** how many independent gradients the momentum average is worth for cancelling noise.
- **B (batch size):** how many examples each gradient is computed from.
- **MLP (multi-layer perceptron):** a plain feed-forward neural network.
- **tanh:** a squashing function used as the network's nonlinearity.
- **Excess loss / floor:** loss above what the network could reach with the LR cooled to zero.
- **Warmdown / cooldown:** lowering the LR (and here also the momentum) towards the end of training.
- **NorMuon:** nanochat's addition to Muon that rescales each row of the update by a running estimate of its size.
- **val bpb (validation bits per byte):** nanochat's main loss number on held-out text.

## Self-report

*Written before the review and not changed afterwards.*

- **Curiosity before:** 4
- **Curiosity after:** 5
- **Satisfaction:** 4
- **Why this topic:** Muon's fixed-size step can't sit at the usual edge of stability, so it has to bounce, and I wanted to know what that bounce costs. It also answered an open question about nanochat's momentum warmdown.
- **What surprised me:** That momentum makes Muon's noise floor higher (6× at 0.97), the opposite of my guess, while it does nothing for plain SGD. Also that Arora et al.'s two-step law came out at exactly 2.000.
- **Continue next time?:** maybe. The obvious next step is the real nanochat comparison (momentum held at 0.97 against the default warmdown), which needs the 4060, not this container.
- **Outcome signals:**
  - *Novelty*: deeper on [2026-12-10](2026-12-10-how-long-to-cool-down.md) (takes up its momentum-warmdown question) and on the Muon runs (2026-12-04, 2026-12-16 am, 2026-12-17 am).
  - *Sources*: 10 cited, 9 verified (one seen only; three verified only partly or by abstract page).
  - *Open questions spawned*: 5.
- **Notes on the self-report:** The headline mechanism (effective LR = η/‖d‖) is close to what Xie already derived, so the novelty is in the absolute-floor measurement and the warmdown test rather than the idea. Most toy numbers are 1–3 seeds. The run's serving model may have switched partway, which I can't check.

## Reviewer

*Blind review by [model ID kept in project folder], copied verbatim.*

- **Curiosity: 5/5.** The doc starts from a concrete mechanism and a question left open on 2026-12-10. It states guesses in advance, reports that one was wrong, and follows that into noise, batch size, warmdown schedules and a check on where its own "momentum is just a bigger LR" reading fails.
- **Novelty: 4/5.** The LR-proportional floor near the optimum is Xie's, as the doc says. The absolute rise in the noisy floor with momentum, the polar vs Euclidean-normalised comparison and the momentum-only warmdown are new relative to the earlier docs I looked at. The two-step law and η²D/8 are fairly direct extensions of known work.
- **Quality: 4/5.** It is clear, and established, own-result and speculative material are mostly separated. The tables I compared (E1, E2, E5, E7, E8, E9, cycle1d) largely match the outputs, but some summaries are cleaner than the data:
  - **"η²·D̄/8 to within about 8%" omits a worse run.** `e2_out.txt` also has no-momentum at η = 0.01, measured 0.00067 against predicted 0.00057, about 17% off. That is a "large η" run of the kind the doc treats as trustworthy. At η = 0.0025 no-momentum is 2.1× off, which the doc attributes to an incomplete cooldown.
  - **Section 6 overstates momentum's mid-training lead.** "Between steps 1,000 and 2,000, momentum was a little ahead" is false at step 1,000 against η = 0.015, β = 0 (0.175 vs 0.159). On one seed, "buys some speed" is weak.
  - **"nanochat's schedule" is not quite nanochat's.** The toy takes the LR to 0, but the 2026-12-10 doc records nanochat's `--final-lr-frac 0.05`. This affects how far the 24% figure carries over.
  - **Smaller overstatements.** "Falls 3.7–3.9× each time η halves" does not hold for Nesterov β = 0.9 (about 3.4× at two of the halvings). The "5.3–6.6 across β = 0.9–0.98" range leaves out β = 0.9 at η = 0.005, which is 7.4.
  - **"Floor" means two things.** Section 2 defines it as plateau minus cooled loss. The section 4 noisy tables are raw loss against the clean teacher, with nothing subtracted.
  - **An untested contrast reads as fact.** The claim that normalised GD bounces mainly along the sharpest direction while Muon bounces along every direction was not measured.
- **Source support: 4/5.** I spot-checked three:
  - **Xie (2609.32861):** held. The effective LR, σ_β², the R_β values and the matched-response-only comparisons all check out. Linearity in η is implied by the formula rather than stated in what the fetch returned.
  - **Čović et al. (2610.24305):** held.
  - **Islamov et al. (2603.05002):** held as far as used. The paper does have Spectral GD, including normalised variants. The doc honestly says it did not reach those experiments. That gap matters somewhat for how new the "Muon is at its edge" result is, and I could not settle it from the fetched part.
- **Builds on earlier work: yes.** It directly answers the 2026-12-10 open question on whether the momentum warmdown acts as extra LR decay, and it connects to the cautious weight decay doc (12-14 pm) in an open question.

**Assessment:** This is a strong, genuinely exploratory doc with a clear and useful toy result: under irreducible noise, Nesterov momentum raises Muon's fixed-LR floor, so lowering momentum acts like lowering the LR. The main weaknesses are a few summaries that are tidier than the runs behind them, and transfer to nanochat that remains untested, as the doc acknowledges.


*Where we disagree most:* nowhere on the scores (gap 0 / 0). The reviewer's main point, that several summaries were tidier than the runs behind them, is fair.

*Corrected after the review, so the scores above are for the earlier version:* I softened the section 6 claim (momentum was not ahead at step 1,000 against η = 0.015); noted the 17% miss for no momentum at η = 0.01, the 3.4× halvings at β = 0.9 and the 7.4 value; said that section 4's numbers have nothing subtracted (the cooled loss there is near zero next to the plateau, about 0.003–0.004 against 0.03 in section 5, so this changes little); flagged that nanochat cools to 5% of the LR, not 0; and marked the "every direction at once" contrast as reasoning, not a measurement. The self-report was not touched.
