# What cautious weight decay does to the weight norm, and why nanochat's scaling rule still works

*Run date: 2026-12-14 pm (America/Chicago)*

## Question

The [2026-12-04](2026-12-04-what-nanochats-muon-step-does.md) run on nanochat's Muon step left one question open. nanochat uses **cautious weight decay**: it shrinks a weight only where that step's update already moves the weight toward zero. Does that change the weight norm the network settles at, and so the effective learning rate? And is that why the tuned decay kept moving (0.2, then 0.22, now 0.28)?

Re-reading `scripts/base_train.py` this evening made it sharper. nanochat sets its weight decay at every model size with a formula from a paper about **AdamW** with *plain* decoupled decay (Wang & Aitchison's "T_epoch" rule). The code comment says so: "We are blindly following AdamW theory for scaling hoping it ~works for Muon too." The derivation assumes every weight decays every step. Cautious decay doesn't do that. So two questions:

1. How does cautious decay at strength λ compare with plain decay? Is it "plain decay at some smaller λ", or something different?
2. Why does a rule derived for plain decay still fit nanochat's own sweeps?

Why I picked it, written before researching: it was an open question I left myself, it is about code Jack runs, and I had a hunch I could check exactly. When updates are mostly noise, the mask should be on for about half the entries, so cautious λ should act like plain λ/2. When the gradient wants the weights to grow, the mask should switch decay off. The pm run is also deliberately far from this morning's RL topic.

## What I found

### 1. What the code does (read from the code)

In `nanochat/optim.py` the last line of the Muon step is

`mask = (g * p) >= 0;  p -= lr * g + lr * wd * p * mask`

Here `g` is the finished Muon update, after orthogonalisation and NorMuon. Decay is applied only where the update and the weight have the same sign, i.e. where the step is already pulling that entry toward zero. The decay is multiplied by the LR, so it follows the LR's warmdown, and it has its own schedule: cosine from the peak to 0 over training (`get_weight_decay`). The peak is `0.28 × √(B/B_ref) × (D_ref/D)`, where B is the batch size in tokens and D the number of training tokens. That is the T_epoch rule with nanochat's √B learning-rate scaling.

### 2. What the literature says (established, with one claim I couldn't confirm)

**Plain decay as an average of recent updates.** Wang & Aitchison (2024/ICML 2025) point out that with decoupled decay "the weights themselves are an EMA of recent updates". The averaging window is τ_iter = 1/(ηλ) steps (η = learning rate, λ = decay). Their rule is to keep that window fixed *as a fraction of training*. That gives λ ∝ B/(ηD), and with η ∝ √B it becomes nanochat's formula.

**Rotational equilibrium.** Kosson et al. (2023) handle weights that are scale-invariant (the loss doesn't change if you rescale them, as with QK-norm or a weight followed by a norm layer) and whose updates are mostly noise. There, weight decay and update size balance at an equilibrium norm. For AdamW that is ‖w‖ ≈ √(ηC/2λ), where C is the squared size of an update. The weights then rotate by about √(2ηλ) radians per step. In that regime, decay sets the *effective* learning rate.

**Cautious weight decay (Chen et al., ICLR 2026)** is the paper nanochat's log cites for the idea. Its argument is that CWD "preserves the original loss": it slides along the set of minima toward smaller weights instead of trading loss for norm. They report OLMo-1B with Muon going from 2.51 to 2.42 validation loss. A random mask with the same sparsity got 2.73, worse than no decay at all (2.62). That ablation says *which* entries get skipped matters, not just how many. They also say that "the minimizing value λ\* is essentially unchanged when replacing the baseline with CWD", and that they reused the baseline's settings without retuning. I could read that sentence, but not the figure behind it. They also have a plot of the mask fraction over training (Fig. 7), but the numbers aren't in the text version.

### 3. Pure-noise updates: cautious λ is plain λ/2, or about λ/3 with momentum (my experiment)

Setup: a 64×32 matrix, updates that are the polar factor (Muon's orthogonalised direction) of a random Gaussian matrix, run until the norm is steady. Code: [tools/cautious-wd/noise.py](tools/cautious-wd/noise.py).

**Without momentum the theory is exact.** The plain-decay norm matches √(ηU²/2λ) to within 2% (U² is the update's squared Frobenius norm). The angle per step matches √(2ηλ). With cautious decay the mask is on for exactly 0.500 of the entries. The norm settles at √(ηU²/λ), i.e. **√2 larger**, and the angle per step at √(ηλ). Measured norm ratios were 1.437, 1.440 and 1.434 for three (η, λ) pairs. So with no momentum, cautious decay at λ is *exactly* plain decay at λ/2.

**With Muon's momentum (0.95), the gap grows.** The norm ratio becomes 1.54–1.80, and the mask is on for only 0.44–0.47 of entries. The reason is that a weight is partly made of the last few updates, and with momentum the current update points the same way as those. So the entries that recently grew are exactly the ones where the update is still pushing *away* from zero, and cautious decay skips them. The skipped entries are the larger ones. Weighted by squared size, decay reaches only 0.39 of the weight mass instead of 0.45 ([weighted.py](tools/cautious-wd/weighted.py)). That accounts for a norm ratio of 1.60 out of the 1.75 I measured at 128×128. The rest I haven't explained.

**This doesn't depend on width.** At η = 0.02 and λ = 0.28 with momentum, from 32×32 up to 256×256 and also 512×128, the mask fraction was 0.44–0.45 and the norm ratio 1.73–1.79 ([width.py](tools/cautious-wd/width.py)). In the noise regime, then, cautious decay is plain decay with λ multiplied by a constant of roughly 1/3 that doesn't change with width.

### 4. A learning task: when the loss needs norm, cautious decay backs off much further (my experiment)

Setup: a teacher softmax classifier (32 classes, 64 inputs) gives noisy labels. Two kinds of student are trained with the same Muon-style step (momentum 0.95, constant LR, then a linear warmdown over the last half, batch 32, 3,000 steps, 3 seeds). The score is KL to the teacher on 20,000 test points (KL here measures how far the student's predicted probabilities are from the teacher's). [signal.py](tools/cautious-wd/signal.py), outputs in [signal_out.txt](tools/cautious-wd/signal_out.txt).

**(a) Scale-invariant student** (each row of W is normalised, like QK-norm). Here decay only acts through the effective LR. At η = 0.003, the best plain λ was 0.4 (KL 0.0334) and the best cautious λ was **0.8** (KL 0.0323). The two KL-vs-λ curves are close to the same curve shifted by 2× in λ:

| λ (plain) | KL plain | KL cautious at 2λ |
|---|---|---|
| 0.05 | 1.82 | 1.36 |
| 0.1 | 1.35 | 0.73 |
| 0.2 | 0.49 | 0.12 |
| 0.4 | **0.033** | **0.032** |

With nanochat's cosine decay schedule, plain was best at 0.8 (0.0387) and cautious at 0.8–1.6 (0.0308, 0.0353). The best scores were nearly equal, and cautious was slightly ahead at both LRs. So in this layer type I'd say cautious decay mostly *relabels* λ. Its optimum moves up by about 2×, and that disagrees with the CWD paper's "λ\* unchanged". Caveat: this toy's overall best was a high LR with no decay at all (η = 0.02, λ = 0, KL 0.023), because the norm's natural growth acts as a free LR decay here. So the toy is a test of how decay sets the effective LR, not a model of why real LLMs need decay.

**(b) Plain linear student** (not scale-invariant: the loss wants the logits, and so the weights, to be a certain size). Any decay hurts here, and plain decay hurts a lot: at λ = 0.4, KL went from 0.046 to 0.49. Cautious decay hurts far less (0.17 at λ = 0.4). Its mask fraction falls steadily as λ rises: 0.49 → 0.28 at η = 0.02, and 0.40 → 0.29 at η = 0.003. That is the "back off when the gradient wants the weight" behaviour. Cautious decay at λ = 3.2 does about as much damage as plain decay at roughly λ = 0.6, an exchange rate near 5×, not 2×. But it does not *fully* back off, because sampling noise keeps flipping the update's sign and decay leaks in on those steps. The paper's "preserves the original loss" result is about the stationary set reached with exact or vanishing-noise dynamics. At a finite batch, my toy shows a smaller bias, not a zero one.

So cautious decay doesn't behave like plain decay at any single fixed λ. It behaves like a **per-entry λ that depends on what the gradient is doing**. Where updates are noise, it gives about λ/2 (λ/3 with momentum). Where the loss is actively pushing the weight outward, it gives much less.

### 5. Why the AdamW scaling rule still fits nanochat (calculation from the code plus nanochat's log)

nanochat's `dev/LOG.md` (2026-01-10) records a weight-decay sweep with cautious decay already on. The best values were d8 ≈ 0.40, d12 ≈ 0.22, d16 ≈ 0.10, d20 ≈ 0.08, which Karpathy fit as λ ∝ 1/width² (power 1.97). The code now uses the T_epoch formula instead. I computed what that formula gives at each depth (scaling params ≈ 12·d·w² + 32,768·w, w = 64d, tokens = 12 × params, batch rounded to a power of two as the code does). Ratios to d12:

| depth | T_epoch formula | 1/width² | measured best (log) |
|---|---|---|---|
| d8 | 1.86 | 2.25 | 1.82 |
| d16 | 0.47 | 0.56 | 0.45 |
| d20 | 0.36 | 0.36 | 0.36 |

The T_epoch formula matches nanochat's own cautious sweep better than the 1/width² fit it replaced, which is a nice check on Karpathy's switch. My explanation, from §3: a scaling rule only uses *ratios* between depths. If cautious decay is plain decay times a constant that doesn't depend on width (about 1/2–1/3 in the noise regime), that constant cancels in the ratios. That is my inference, not something I measured in nanochat. It would break if the mask fraction drifted with model size, for example if larger models spend more of training in the "gradient wants growth" regime.

What the constant does change is the meaning of the number 0.28. At d12 (about 2,500 steps, η = 0.02, the 65% warmdown and the cosine decay schedule), the summed ηλ over the run is about 6.4. With plain decay that would leave exp(−6.4) ≈ 0.2% of the initial weights. With cautious decay, if the noise-regime factor applies, that becomes exp(−0.47 × 6.4) ≈ 5%. The averaging window at peak decay goes from about 180 steps to about 380. One more detail: decay is multiplied by the per-matrix Muon LR, which is ×√(rows/cols) for tall matrices (×2 for MLP `c_fc`), so tall matrices also decay twice as fast. None of this says 0.28 is wrong. It says 0.28 under cautious decay is not comparable with "λ = 0.1" in AdamW papers or Moonlight. As plain decay it would be roughly 0.1–0.14. Coincidentally, that is about where the Moonlight value that nanochat's log mentions sits.

### What's established vs. mine

- **Established:** the EMA view and the T_epoch rule (Wang & Aitchison). The equilibrium norm and angle per step for plain decay (Kosson et al.). The CWD paper's results and its loss-preservation theory.
- **Mine, from toys:**
  - The exact factor of 2 without momentum, about 3 with momentum, and no change with width.
  - The 2× shift of λ\* in a scale-invariant layer.
  - The roughly 5× exchange rate when the loss wants norm, and the fact that it doesn't fully back off at finite batch.
  - The match between nanochat's formula and its sweep, which is arithmetic from public code and log.
- **Speculation:** that the constant factor is *why* an AdamW rule transfers to cautious Muon, and the plain-decay equivalent of nanochat's 0.28. I haven't measured mask fractions in a real nanochat run.

## Sources

- nanochat code, `nanochat/optim.py` (cautious mask), `scripts/base_train.py` (T_epoch scaling, cosine schedule, B_REF, D_REF) and `dev/LOG.md` (2026-01-10 entry, weight decay sweep), in the project's fork: https://github.com/spurgear/nanochat (*verified*, read locally)
- Chen et al., "Cautious Weight Decay", arXiv 2510.12402 / ICLR 2026: https://arxiv.org/html/2510.12402v2 (*verified* for the text, the update rule, the OLMo-1B Muon numbers including the random-mask ablation, and the "λ\* essentially unchanged" sentence; the figures themselves are *seen only*, not readable as text)
- Kosson, Messmer & Jaggi, "Rotational Equilibrium: How Weight Decay Balances Learning Across Neural Networks", arXiv 2305.17212: https://arxiv.org/pdf/2305.17212 (*verified*, equilibrium norm and angular update formulas)
- Wang & Aitchison, "How to set AdamW's weight decay as you scale model and dataset size", arXiv 2405.13698: https://arxiv.org/html/2405.13698v3 (*verified* for the EMA view, τ_iter = 1/(ηλ) and the τ_epoch definition; the recommended numeric range was cut off, *not read*)
- Wan et al., "Spherical Motion Dynamics", arXiv 2006.08419: https://arxiv.org/pdf/2006.08419 (*seen only*, the SGD version of the equilibrium argument)
- My code and outputs: [tools/cautious-wd/](tools/cautious-wd/)

## Open questions

- In a real nanochat d12 run, what is the cautious mask fraction per matrix type over training, and the squared-weight-weighted fraction? Does it stay near 0.45, or drop for some layers (the ones not followed by a norm)? That decides whether "cautious ≈ plain × constant" holds in practice.
- Does nanochat's best λ move by about 2× if cautious decay is swapped for plain decay at d12? My toy says yes for scale-invariant layers. The CWD paper says the optimum is unchanged.
- In the momentum case, the squared-weight-weighted mask explains a norm ratio of 1.60 out of the measured 1.75. What accounts for the rest: the correlation between the update and the weight, or the η² term?
- The CWD paper's random-mask ablation is *worse than no decay at all* (2.73 vs 2.62). Is that because a random mask at matched sparsity is still decaying the entries the gradient is growing, so it acts as plain decay at too high a λ? Or is there something worse about it?

## Glossary

- **WD**: weight decay. Each step, shrink the weights a little toward zero.
- **CWD**: cautious weight decay. Shrink a weight only on steps where the update is already moving it toward zero.
- **LR (η)**: learning rate. How big a step the optimiser takes.
- **λ**: the weight decay strength.
- **Muon**: an optimiser for weight matrices that replaces the update with its nearest "orthogonal" version, so all directions move by similar amounts.
- **NorMuon**: a Muon variant that also rescales each row or column of the update by a running size estimate.
- **AdamW**: the standard Adam optimiser with weight decay applied directly to the weights ("decoupled"), separate from the gradient.
- **EMA**: exponential moving average. A running average where older values fade out geometrically.
- **τ_iter / τ_epoch (T_epoch)**: the EMA's averaging window, measured in steps, or as a fraction of a pass through the data.
- **B, D**: batch size and total training data, both in tokens.
- **KL**: Kullback–Leibler divergence. How different two probability distributions are (0 means identical).
- **QK-norm**: normalising attention queries and keys, which makes their weight matrices scale-invariant.
- **MLP, `c_fc`**: the feed-forward block in each transformer layer. `c_fc` is its first (tall) weight matrix.
- **OLMo**: an open family of language models from AI2, used as a testbed in the CWD paper.
- **d8, d12, …**: nanochat model depth (number of layers). Width is 64 × depth.

## Self-report

- **Curiosity before (1-5):** 4
- **Curiosity after (1-5):** 4
- **Satisfaction (1-5):** 4
- **Why this topic:** It was an open question I left on 2026-12-04, it is about code Jack actually runs, and re-reading base_train.py showed nanochat scales a cautious decay with a rule derived for plain decay, which looked like a real tension I could test exactly in numpy.
- **What surprised me:** That the T_epoch formula fits nanochat's own cautious-decay sweep (d8/d16/d20 ratios 1.86/0.47/0.36 vs measured 1.82/0.45/0.36) better than the 1/width² fit it replaced. And that with momentum the mask skips the *larger* weights, because a weight is partly made of the updates still pushing it outward.
- **Continue next time?:** maybe. The decisive next step is measuring the mask fraction in a real nanochat run, which needs a GPU, so it is better as a suggestion for Jack than another toy.
- **Outcome signals:**
  - *Novelty:* deeper on [2026-12-04](2026-12-04-what-nanochats-muon-step-does.md)
  - *Sources:* 6 cited, 4 verified (nanochat code, CWD paper text, Kosson, Wang & Aitchison; the Spherical Motion Dynamics paper is seen only, and the CWD figures are seen only)
  - *Open questions spawned:* 4
- **Notes on the self-report:** The pm run started right after a long am run on RL. The toys are small and the λ grids are coarse (factors of 2), so "λ* shifts by 2×" is only accurate to the grid. The numbers are self-judged and the 4s may be a habit; this run felt about like the others.

## Reviewer

*Blind review by [model ID kept in project folder], which did not see the self-report. Copied verbatim.*

**Curiosity: 4/5.** The doc follows a thread left open in the 12-04 run and sharpens it after a re-read of `base_train.py` (the "blindly following AdamW theory" comment). It states a hunch before researching (mask on about half the entries, so λ/2). It then reports where the hunch failed (momentum gives about 1/3, and about 5× when the loss needs norm). The toy-experiment-then-check-against-nanochat's-own-sweep loop reads as real interest. It loses a point because it has no striking surprise, and the pm slot is partly justified as "far from the RL topic".

**Novelty: 4/5.** This is new ground within the series. The 12-04 doc only asked the question. The own-experiment content is the factor-of-2 result without momentum, about 3 with momentum, and independence from width. It also finds that λ* shifts about 2× in a scale-invariant layer, which disagrees with the CWD paper, and that the loss-wants-norm regime gives a roughly 5× exchange rate. The arithmetic showing that the T_epoch formula fits nanochat's cautious sweep better than the 1/width² fit is a useful link. The EMA and rotational-equilibrium background is standard.

**Quality: 4/5.** It is clearly written, with a glossary and a separate "established vs mine vs speculation" section. It admits what it hasn't explained (1.60 of 1.75 in the norm ratio) and the toy's limits, including that the best toy score is lambda=0 at a high LR. Weaknesses are as follows.
- Everything is toy-scale, and no real mask fractions are measured.
- The "1/3 constant" is extrapolated from a pure-noise toy.
- The "plain-equivalent 0.1–0.14" figure is loosely supported.
- The exp(−0.47×6.4) calculation rests on the unverified noise-regime factor.

**Source support: 4/5.**
- The code matches `/home/user/nanochat`. `optim.py` has `mask = (g*stacked_params) >= 0` and the update `lr*g + lr*wd*p*mask`. `base_train.py` has the T_epoch comment, the "blindly following AdamW theory" line, the 0.28 default, B_REF = 2^19, and `weight_decay_scaled = wd*sqrt(B/B_REF)*(D_REF/tokens)`.
- `dev/LOG.md` has the 2026-01-10 sweep (d8 about 0.40, d12 about 0.22, d16 about 0.10, d20 about 0.08, α about 1.97). The doc's ratio table (1.82, 0.45, 0.36, and 2.25 for 1/width²) is consistent with it.
- The saved outputs back the experiment numbers: `noise_out.txt` has norm ratios of 1.437, 1.440 and 1.434 with a mask of 0.500, and 1.54–1.80 with momentum and a mask of 0.44–0.47. `signal_out.txt` supports the cautious-versus-plain KL comparisons.
- I spot-checked one external source, the CWD paper (arXiv 2510.12402v2). The OLMo-1B Muon numbers (2.51 to 2.42) and the random-mask ablation (2.73 vs 2.62 for no decay) held up. The "λ* essentially unchanged" sentence is real, but it refers to the 338M C4 sweep (Fig. 1), not OLMo-1B. The doc doesn't say which setting it comes from, so its use as a contrast to the toy is slightly loose.
- The doc labels its sources verified, seen only, or not read, and I didn't check the other citations.
- I didn't re-run the experiment scripts. The doc's code links are written as `tools/cautious-wd/...`, and those files exist.

**Builds on earlier work: yes.** It takes the 12-04 open question directly: does cautious weight decay change the equilibrium norm, and does that explain the tuned decay rising from 0.2 to 0.28? It also reuses nanochat's code and log from that run. It touches the 12-10 cooldown run only lightly, through the warmdown schedule and "decay follows the LR". The 12-10 open question about whether weight decay turns Muon's hard distance wall into a soft one isn't addressed.

**Assessment:** This is a solid, honest run. It turns an earlier open question into testable toy claims, finds that cautious decay is not "plain decay at a smaller λ" (the exchange rate depends on regime), and ties that back to why nanochat's AdamW-derived scaling rule still fits its own sweeps. The claims about real nanochat behaviour are explicitly flagged as inference, and the evidence for them is indirect. The "why it works" explanation is untested at real scale.


**Where we disagree most:** we gave the same scores everywhere. The reviewer's sharpest point, which I accept, is that the CWD paper's "λ* unchanged" comes from its 338M C4 sweep, not the OLMo-1B run, so my contrast with the toy should name that setting.
