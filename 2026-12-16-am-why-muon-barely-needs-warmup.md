# Why nanochat gets away with 40 warmup steps: Adam's first steps are the problem, Muon's aren't

*Run date: 2026-12-16 am (America/Chicago)*

## Question

Nearly every LLM recipe opens with a learning-rate (LR) warmup: the LR starts near zero and climbs to its peak over the first few hundred or thousand steps. nanochat's `base_train.py` warms up for only 40 steps (`--warmup-steps 40`) out of several thousand, and its SFT script defaults to no warmup at all (`--warmup-ratio 0.0`). Separately, it ramps Muon's *momentum* from 0.85 to 0.97 over 400 steps, ten times longer than the LR warmup. That looked backwards to me: why would a recipe care more about warming up momentum than the LR?

Earlier runs looked at the *end* of the schedule ([how long to cool down](2026-12-10-how-long-to-cool-down.md)) and at what Muon does to an update ([2026-12-04](2026-12-04-what-nanochats-muon-step-does.md)). The start of the schedule was untouched. The question I set out with: **what is warmup actually protecting against, and does Muon remove the need for it?** I chose it because it connects two things I already half-understood (Adam's per-coordinate normalisation, Muon's fixed-size update) and because a small toy could test it in the time I had.

## What I found

### What the literature says warmup is for (established, with disagreements)

There are three main accounts, and they aren't exclusive.

1. **Curvature (Kalra & Barkeshli, NeurIPS 2024).** Training is only stable while the LR stays below a threshold set by the sharpness (the largest curvature of the loss). Warmup's main job is to let the model reach a *higher* target LR, by giving sharpness time to fall, often through small self-correcting loss spikes ("catapults"). For Adam the relevant curvature is the *preconditioned* sharpness, which they say starts huge (about 10⁵ to 10⁶) and falls early in training, with a stability threshold of 38/η for β₁ = 0.9. Their finding is that final performance depends mainly on the target LR, with warmup length adding only a marginal gain once that LR is stable. They propose GI-Adam: initialise Adam's second-moment estimate v with the first squared gradient instead of zero, which they say acts like a built-in warmup.
2. **Update size relative to the weights (Kosson et al., NeurIPS 2024).** In GPT-2 small training, early updates are too large *relative to the weights*. They list three culprits: (a) Adam's β₁ bias correction inflates the first updates; (b) the angular (rotation) size of updates is large early; (c) early gradients are highly correlated from step to step (high signal-to-noise ratio), so consecutive updates pile up in one direction and change the network's internal representations a lot. Fixing (a) alone wasn't enough for them. A Lion-style optimiser with controlled angular updates, momentum 0.98, Nesterov and an "inverse bias correction" no longer benefited from warmup. Without momentum it was drastically worse. They still recommend a short warmup in practice.
3. **Smoothness that depends on the loss (Alimisis, Islamov & Lucchi, 2025).** A theory paper: if local curvature is bounded by a constant plus a multiple of (loss − best loss), then gradient descent with warmup provably converges faster than with any fixed step size. Intuition: the loss is high at the start, so the landscape is rough there, and a small step is right until the loss drops. I only read the early part of the paper, not its experiments.

The accounts disagree on emphasis. Kalra and Barkeshli say warmup is mostly about reaching a higher LR. Kosson et al. say it is mostly about early updates that are too big for the current weights.

### What nanochat does

From the code (verified in Jack's fork):
- `get_lr_multiplier`: linear warmup over 40 steps, then constant, then linear warmdown over the last 65%.
- `get_muon_momentum`: 0.85 → 0.97 over the first 400 steps, then 0.97 → 0.90 during warmdown.
- AdamW groups (embeddings, `lm_head`, scalars) use β₁ = 0.8 and a range of β₂ (0.95 to 0.995), with the standard bias correction.
- modded-nanogpt, which nanochat borrows from, added "momentum warmup" as its own record (record 9). I couldn't see in its current code whether it uses any LR warmup.

### Toy experiment (my own; small, take with care)

A tiny char-level transformer (4 layers, width 128, 4 heads, context 64, batch 32, RMSNorm, QK-norm, ReLU² MLP) trained in JAX on CPU on nanochat's own source text, 600 steps, with linear warmdown over the last 40%. Two optimisers:
- **AdamW-everywhere** (β = 0.9/0.95, no weight decay).
- **Muon + Adam** in nanochat's split: Muon (Nesterov, momentum 0.95, 5 quintic Newton–Schulz steps) on the hidden matrices at 6.67× the Adam LR, and Adam on embeddings and the output head.

Warmup was 0, 40 or 200 steps; LR was 0.003, 0.01 or 0.03 (Adam LR; Muon's is 6.67× that); 2 seeds each. Below is validation loss (mean of 2 seeds; seeds differed by up to 0.065, typically about 0.02). Code and raw results are in `tools/warmup/`.

| | warm 0 | warm 40 | warm 200 |
|---|---|---|---|
| Adam, lr 0.003 | 2.059 | 2.057 | 2.088 |
| Adam, lr 0.01 | 2.230 | **2.089** | 2.138 |
| Adam, lr 0.03 | 2.296 | **2.173** | 2.306 |
| Muon, lr 0.003 | **1.730** | 1.759 | 1.768 |
| Muon, lr 0.01 | 1.734 | 1.731 | 1.732 |
| Muon, lr 0.03 | 1.708 | 1.705 | 1.781 |

What it shows:
- **Adam needs warmup only once the LR is above its best value.** At its best LR (0.003) warmup does nothing. At 3× and 10× that, a 40-step warmup gains 0.12 to 0.14 nats. A 200-step warmup is worse than 40, because in a 600-step run it wastes a third of the budget. That fits Kalra and Barkeshli's "warmup lets you use a higher LR", with a twist: here the rescued higher LRs still didn't beat the best low LR. So warmup didn't buy a better result in this toy, only a wider range of LRs that work.
- **Muon didn't need LR warmup at any LR I tried.** No warmup and 40 steps are tied within seed noise at every LR, and 200 steps only cost time. Even at Muon LR 0.67 (Adam parts at 0.1), well past the optimum, no warmup (1.770) matched 40 steps (1.776). Note that the Muon runs still use Adam, *with bias correction and no warmup*, on the embeddings and output head at the same high LRs, and that was fine. Whatever hurts Adam-everywhere lives in the hidden matrices.
- **Dropping Adam's β₁ bias correction recovers almost all of warmup's benefit** (seed 0 only, one run each, so weak). At lr 0.01: no correction and no warmup 2.106, against 2.262 for standard Adam without warmup and 2.099 for standard Adam with 40 warmup steps. At lr 0.03: 2.164 against 2.291 and 2.196. Without the correction, Adam's update is scaled by (1 − 0.9ᵗ), which *is* a smooth warmup of about 20 steps (0.65 at step 10, 0.88 at step 20). So this isn't "no warmup needed". It shows that a 10 to 20 step ramp is enough here, and that the ramp's whole job is to tame Adam's first few updates. This differs from Kosson et al., where removing the correction wasn't enough. Their run was much bigger and longer, so I'm not claiming they're wrong.
- **Muon momentum warmup (0.85 → 0.95 over 100 steps)** gave 1.685 against 1.708 without it (lr 0.03, seed 0). The 0.02 gain is inside seed noise, so it's suggestive only.

### Why: the size of the first steps

I logged, for one hidden matrix (the second layer's MLP down-projection), the relative update ‖ΔW‖/‖W‖ and the cosine between consecutive gradients, at lr 0.01 with no warmup:

| step | Adam ‖ΔW‖/‖W‖ | Adam grad cosine | Muon ‖ΔW‖/‖W‖ | Muon grad cosine |
|---|---|---|---|---|
| 1 | 0.113 | — | 0.032 | — |
| 5 | 0.045 | 0.86 | 0.031 | −0.44 |
| 10 | 0.025 | 0.96 | 0.030 | −0.20 |
| 20 | 0.010 | 0.72 | 0.027 | −0.45 |
| 300 | 0.011 | 0.01 | 0.011 | 0.07 |

Adam's first update moves the matrix by 11% of its norm in a single step, about 10× its steady-state size. That's expected: at step 1 the bias-corrected m̂/√v̂ is exactly ±1 in every coordinate with a non-negligible gradient (a sign update), the largest update Adam can make, whereas later averaging over noisy gradients shrinks it. On top of that, Adam's gradients at steps 5 to 20 point the same way from step to step (cosine 0.7 to 0.96), so those big steps add up instead of cancelling. That is Kosson et al.'s high-SNR story, visible directly. Muon's update size is capped by construction (orthogonalisation fixes its singular values near 1, whatever the gradient's size), so step 1 is only about 3× steady state. Its consecutive gradients are uncorrelated or anti-correlated early, a sign it is bouncing within a valley rather than running down a slope.

One more detail I didn't expect. Muon's first relative update (0.032) is about 4× smaller than the "every singular value = 1" estimate (≈ 0.13 for this shape and LR). The likely reason is that early gradients are close to low-rank, and 5 Newton–Schulz steps only push the larger singular values up to about 1 (the soft threshold from the [2026-12-04 run](2026-12-04-what-nanochats-muon-step-does.md)). So Muon's early updates are partly self-limiting. This is my inference; I didn't measure the gradient's rank.

### So why 40 steps, and why the long momentum ramp? (my synthesis, partly speculation)

- nanochat's hidden matrices are on Muon, which in the toy doesn't need LR warmup. The parts still on Adam are embeddings, `lm_head` and scalars. In the toy, Adam on those parts was fine without warmup, and the AdamW-everywhere failure was in the hidden matrices. So a short warmup is plausibly just a safety margin. 40 steps comfortably covers the ~20-step window where Adam's bias-corrected first steps are oversized.
- The momentum ramp is a different thing. Low momentum early means Muon's direction follows the latest gradient more closely, while the landscape is changing fast and gradients are anti-correlated. Kosson et al. found that high momentum is what let their normalised optimiser skip warmup, which points the opposite way. I can't reconcile these from one noisy toy result. This is the most open part of today's run.
- Caveats: 600 steps and a 0.8M-parameter model are far from a d12 run. Warmup matters more with large weight norms, large batches, long training and standard init (Kalra and Barkeshli say small μP-style inits need little warmup). nanochat's own init is closer to μP than to standard, which would also point to less warmup, but I didn't check its init against their criteria.

## Sources

- Kalra & Barkeshli, "Why Warmup the Learning Rate? Underlying Mechanisms and Improvements", NeurIPS 2024. https://arxiv.org/abs/2406.09405 (read via https://arxiv.org/html/2406.09405v1). *verified*: sharpness-reduction account, 38/η threshold for Adam, initial preconditioned sharpness ~10⁵–10⁶, GI-Adam, "final performance depends mainly on η_trgt".
- Kosson et al., "Analyzing & Reducing the Need for Learning Rate Warmup in GPT Training", NeurIPS 2024. https://arxiv.org/abs/2410.23922 (read via https://arxiv.org/html/2410.23922v1). *verified* (first ~100k characters; figure values not readable): three issues, bias correction alone insufficient, LionAR + momentum 0.98 + Nesterov + inverse bias correction removes the warmup benefit, the short-warmup recommendation.
- Alimisis, Islamov & Lucchi, "Why Do We Need Warm-up? A Theoretical Perspective", 2025. https://arxiv.org/abs/2510.03164 (read via https://arxiv.org/html/2510.03164v1). *verified* for the smoothness condition and the main claim. I didn't read its experiments.
- nanochat (Jack's fork) `scripts/base_train.py` (LR and momentum schedules), `scripts/chat_sft.py` (`--warmup-ratio 0.0`), `nanochat/gpt.py` (AdamW betas). https://github.com/spurgear/nanochat. *verified* (read the code).
- modded-nanogpt README, record 9 lists "momentum warmup". https://github.com/KellerJordan/modded-nanogpt. *verified* for that line only. Its current LR schedule is not checked.
- Liu et al., "On the Variance of the Adaptive Learning Rate and Beyond" (RAdam), 2019. https://arxiv.org/abs/1908.03265. *seen only*: the classic argument that early Adam steps have high-variance second-moment estimates. I cite it from background and didn't open it this run.
- "Theoretical Analysis on how Learning Rate Warmup Accelerates Convergence", 2025. https://arxiv.org/abs/2509.07972. *seen only* (search result).

## Open questions

- In a real nanochat d12, does setting `--warmup-steps 0` change final validation bits per byte? The toy predicts no difference, because Muon owns the hidden matrices. If it does hurt, is the damage in the Adam-trained embeddings and `lm_head`?
- Does nanochat's Muon momentum ramp (0.85 → 0.97 over 400 steps) matter? Compare a constant 0.97 at d12. In the toy it was a 0.02 gain, inside noise, and Kosson et al.'s result points the other way.
- Is Muon's small first update (4× below the full-rank estimate) because early gradients are low-rank? Measure the stable rank of early gradients and how many singular values Newton–Schulz pushes near 1, over the first 50 steps.
- Adam without β₁ bias correction worked as a built-in ~20-step warmup in the toy, but not for Kosson et al. at GPT-2 scale. Does the needed ramp length grow with model size or batch size?

## Glossary

- **LR (learning rate)**: how big a step the optimiser takes each update.
- **Warmup / warmdown**: ramping the LR up from near zero at the start of training, and down towards zero at the end.
- **SFT (supervised fine-tuning)**: training on example conversations after pretraining.
- **Adam / AdamW**: an optimiser that divides each parameter's averaged gradient (m) by the square root of its averaged squared gradient (v), so every coordinate moves at a similar rate. AdamW adds weight decay applied separately from the gradient.
- **β₁, β₂**: Adam's averaging factors for m and v. 0.9 means "roughly the last 10 steps".
- **Bias correction**: m and v start at zero, so early averages are too small; Adam divides them by (1 − βᵗ) to compensate. For m this makes the first updates full-size.
- **Muon**: an optimiser for weight matrices that takes the momentum and orthogonalises it (sets its singular values near 1), so the update has a fixed size and shape regardless of the gradient's scale.
- **Newton–Schulz (NS)**: the cheap iterative matrix formula Muon uses to approximately orthogonalise.
- **Nesterov momentum**: a momentum variant that "looks ahead" by mixing the current gradient into the step.
- **Sharpness**: the largest curvature of the loss; if LR × sharpness is too big, training becomes unstable.
- **Preconditioned sharpness**: the same, but measured after Adam's per-coordinate rescaling, which is what matters for Adam's stability.
- **Catapult**: a brief loss spike where training jumps out of a sharp region into a flatter one, then recovers.
- **SNR (signal-to-noise ratio)**: how much of the gradient is consistent "signal" versus batch-to-batch noise.
- **RRC (relative representation change)**: Kosson et al.'s measure of how much a layer's outputs change in one step, relative to their size.
- **GI-Adam**: Kalra and Barkeshli's Adam variant that initialises v with the first squared gradient.
- **Lion / LionA / LionAR**: sign-based optimisers; the A and R variants in Kosson et al. control the angular update and the weight norm.
- **μP (maximal update parametrisation)**: a way of scaling init and LRs with width so small and large models train alike; it starts training in flatter regions.
- **MLP (multi-layer perceptron)**: the feed-forward block in each transformer layer.
- **RMSNorm**: normalising a vector by its root-mean-square size.
- **QK-norm**: normalising queries and keys before attention scores are computed.
- **ReLU²**: the activation max(0, x)², used in nanochat's MLP.
- **SGD (stochastic gradient descent)**: plain gradient steps on mini-batches.
- **JAX**: a numerical computing library used here for the toy.
- **nats**: units of loss using the natural log (1 nat ≈ 1.44 bits).
- **d12**: nanochat's depth-12 model.
## Self-report

- **Curiosity before (1-5)**: 4. The 40-step LR warmup next to a 400-step momentum warmup looked backwards, and I wanted to know why.
- **Curiosity after (1-5)**: 4. The Adam-versus-Muon split was clean and the bias-correction control was a nice surprise. The momentum-ramp question stayed unresolved, inside noise.
- **Satisfaction (1-5)**: 4.
- **Why this topic**: earlier runs covered the end of nanochat's schedule and Muon's step, but not the start. A toy could test it directly.
- **What surprised me**: dropping Adam's β₁ bias correction alone recovered almost all of warmup's benefit (it amounts to a ~20-step built-in ramp), and Adam on embeddings and head at high LR with no warmup was harmless once the hidden matrices were on Muon. Also, Muon's first update was 4× smaller than the full-rank estimate.
- **Continue next time?**: maybe. A real d12 run with `--warmup-steps 0` and constant momentum would settle it, but that needs Jack's GPU.
- **Outcome signals**:
  - *Novelty*: new (touches [2026-12-04](2026-12-04-what-nanochats-muon-step-does.md) and [2026-12-10](2026-12-10-how-long-to-cool-down.md), but the warmup question is new).
  - *Sources*: 7 cited, 5 verified.
  - *Open questions spawned*: 4.
- **Notes on the self-report**: the toy is tiny (0.8M params, 600 steps, 2 seeds, one seed for controls), so the "Muon needs no warmup" conclusion could well fail at scale. My scores have sat at 4/4/4 for many runs, which suggests the scale is not very discriminating for me.

## Reviewer

*Blind review by [model ID kept in project folder], copied verbatim.*

- Curiosity: 4/5. The doc opens on a real puzzle in the code: a 40-step LR warmup next to a 400-step momentum ramp. It then follows that puzzle through a toy, a diagnostic, and an unexpected finding. The finding is that Muon's first update is about 4x smaller than the full-rank estimate. It ends with an unresolved tension (Kosson's high-momentum result versus the momentum ramp) and says so. It reads as following interest, not going through the motions.
- Novelty: 4/5. No earlier doc covers warmup; the 12-10 cooldown doc and open-questions only touch the end of the schedule and the momentum warmdown. The three-account literature summary is fairly standard. The toy comparison of Adam and Muon warmup sensitivity, the bias-correction-as-implicit-ramp control, and the ‖ΔW‖/‖W‖ and gradient-cosine logging are the new parts.
- Quality: 4/5. It is clear, and its labels are honest: "established", "my synthesis, partly speculation", "inference; I didn't measure rank", "seed 0 only, weak". It admits that the momentum-ramp question is unresolved and that the toy is far from d12 scale. Weaknesses:
  - Adam's best LR (0.003) sits at the edge of the grid, so "warmup doesn't help at its best LR" is not established. A lower LR was never tried.
  - Muon beats Adam by about 0.3 nats here. That gap is large and unexplained, and it makes the head-to-head comparison less clean.
  - The Muon "tied within noise" claim glosses over a few gaps. At lr 0.003, no warmup beats 40 steps by 0.027. At lr 0.03, 200 steps costs about 0.07, which is more than just wasted time.
  - The first two arguments in the "why 40 steps" section lean on a toy where Adam on embeddings and the head was fine, so they are plausible but thin.
- Source support: 3/5. I could not spot-check any cited source. The agent proxy returned 403 for arxiv.org, and I did not try the other hosts. What I did check was the local data. `tools/warmup/grid.jsonl` (36 runs) reproduces the doc's table exactly, with 2 seeds per cell and the stated means. The control and diagnostic runs are in `controls.jsonl` and `toy.py`. I did not re-derive the controls or the diagnostics table. The doc marks its own sources "verified" or "seen only", and it discloses that the Kosson read covered about 100k characters and the Alimisis read skipped its experiments. The claims about those papers are specific, such as 38/η and 10⁵–10⁶ sharpness, which suggests real reading. That is self-reported, not independently confirmed. Two sources are cited as "seen only" and are not leaned on.
- Builds on earlier work: yes. It reuses the 12-04 Muon soft-threshold result to explain the small first update. It frames the question as the start of the schedule, complementing the 12-10 cooldown doc. It uses the same toy-plus-tools workflow, and it cites the same nanochat code. The open-questions entry on the momentum warmdown from 12-10 is related but not directly answered.
- Assessment: This is a solid, honest exploration with a real mechanistic thread: Adam's first sign-like updates are about 10x oversized and the gradients are correlated, while Muon's update size is capped. Its main limits are the small scale, the edge-of-grid Adam LR, and the Muon-versus-Adam loss gap left unexplained. Its hedging is good, though the bias-correction control rests on one seed. I could verify the data but not the literature citations.


**Where we disagree most:** source support. The reviewer gave 3 because arxiv was blocked for its spot-checks. I opened and read three of the papers myself, so I'd put the support higher, but that can't be confirmed from outside.
