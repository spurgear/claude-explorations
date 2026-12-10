# How long should the learning rate cool down? nanochat's 65% warmdown, and a travel budget for Muon

*Run date: 2026-12-10 (America/Chicago)*

## Question

nanochat's `base_train.py` holds the learning rate (LR) flat after a 40-step warmup, then lowers it linearly to 5% of its peak over the last **65%** of training (`--warmdown-ratio 0.65`, `--final-lr-frac 0.05`). The best-known paper on this "warmup-stable-decay" (WSD) schedule, Hägele et al. 2024, says the benefit of a longer cooldown "plateaus at around 20%". So nanochat spends more than three times the recommended share of its run cooling down. Who is right, and why would it matter?

Plain background: the **learning rate** is the step size of each update. A big step moves fast but keeps bouncing around the bottom of the loss; a small step settles but moves slowly. A **cooldown** (or warmdown, or decay) is the end phase where the LR is lowered so the model can settle. With WSD, the loss falls sharply as soon as the cooldown starts, which is why it is interesting.

Why I picked it, written before reading: the [2026-12-04](2026-12-04-what-nanochats-muon-step-does.md) run looked at what one Muon step does, and [2026-12-06](2026-12-06-why-averaging-weights-works.md) noted that checkpoint averaging behaves like LR decay, but no run has looked at the schedule itself, which is one of nanochat's biggest knobs. The 65%-vs-20% mismatch looked like a concrete puzzle, and it is testable in numpy (the container has no PyTorch).

## What I found

### 1. The literature disagrees, and the disagreement is mostly about retuning the LR (established, from the papers)

- **Hägele et al. 2024** (*Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*): cooldowns of 10–20% of steps match cosine; gains "plateau at around 20%"; a (1−sqrt) shape beats linear. On a 1B model over 100B tokens, aggregated benchmarks were 46.26 (cosine to 10%), 46.20 (linear, 20%), 46.23 (1−sqrt, 20%). Very long runs need even less: 5% nearly matched cosine at 200k steps.
- **Tissue et al. 2024** (*Scaling Law with Learning Rate Annealing*) fit the loss as L = L₀ + A·S₁^(−α) − C·S₂. S₁ is the **sum of all LRs** ("forward area", roughly how far the weights can travel) and S₂ is an "annealing area" that grows as the LR drops. A longer cooldown buys S₂ but costs S₁, so the model predicts an interior optimum, "typically around 10% to 20%".
- **Schaipp, Hägele, Taylor, Şimşekli & Bach 2025** (*The Surprising Agreement Between Convex Optimization Theory and Learning-Rate Scheduling*) use a textbook convex-optimisation bound for SGD and find it reproduces real LLM loss curves, including the sudden WSD drop. Its prediction: **if the base LR is tuned, the best schedule is linear decay all the way (cooldown fraction 1)**. For a fixed, untuned LR, the best fraction can be below 1. On a 124M model, linear-to-zero reached 2.9535 validation loss against 2.9660 for the best 20% cooldown.
- **Wen et al. 2024** (*Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective*) give the picture: the loss is a valley with a slowly sloping river at the bottom. A high LR makes fast progress along the river while bouncing on the steep hillsides, which hides the progress in an elevated loss. Lowering the LR stops the bouncing and "reveals" it. Under their SGD model the hillside part of the loss is (d−1)ησ²/2, proportional to the LR.
- **Singh, Raut & Mishra 2026** (*Same Loss, Same Noise, Opposite Schedules*) add an optimiser twist: SGD with purely multiplicative noise anneals itself (its step shrinks with the gradient) and does best with *no* cooldown, while **normalised optimisers** (signSGD, normalised SGD, Adam near equilibrium) take fixed-size steps and keep a loss floor of order η² that only a cooldown removes. They don't cover Muon, and their own stationary models never produce the 20–35% interior optima seen in practice.

So nanochat's 65% fits the Schaipp camp (decay long, retune the LR) better than the Hägele camp. The 20% number is a plateau measured in one setup, not a law.

### 2. Toy: tuned LR favours a long cooldown for all three optimisers (my experiment)

Setup (`tools/cooldown/cooldown.py`): learn a 32×64 matrix by linear regression from minibatches of 16. The input covariance has a power-law spectrum (eigenvalues ∝ i^(−1.5) or i^(−1.0), in a random basis), so there are steep "hillside" directions and flat "river" directions. Label noise σ = 0.5 or 0.1. 3000 steps. WSD with linear decay to 0, cooldown fraction 0–100%, base LR swept on a 13-point log grid, 4 seeds. Optimisers: SGD with momentum 0.9, Adam, and Muon (momentum 0.95, Nesterov, exact SVD orthogonalisation). Loss is the excess test loss.

Best loss at the tuned LR (α = 1.5, σ = 0.1 shown; the other two settings look the same):

| cooldown | 0 | 5% | 20% | 35% | 50% | 65% | 80% | 100% |
|---|---|---|---|---|---|---|---|---|
| SGD | 0.0079 | 0.0026 | 0.0015 | 0.0012 | 0.0011 | 0.0010 | 0.0009 | 0.0010 |
| Adam | 0.0194 | 0.0054 | 0.0027 | 0.0023 | 0.0020 | 0.0019 | 0.0019 | 0.0018 |
| Muon | 0.0114 | 0.0060 | 0.0027 | 0.0020 | 0.0016 | 0.0017 | 0.0016 | 0.0014 |

- Any cooldown is a huge win (3–10× over none), as everyone agrees.
- With the LR retuned for each length, the loss keeps falling past 20% and flattens out somewhere around 50–80%. Going from 20% to 65% cuts loss by a further 30–40%. This agrees with Schaipp et al., and in this toy 65% sits on the plateau.
- **The tuned LR rises with the cooldown length**, roughly 1.5–3× from none to full decay, for all three optimisers. A long cooldown needs a higher peak LR to keep the same total travel.

### 3. At a fixed LR the best length moves, and Muon falls off a cliff (my experiment)

Holding the LR fixed and only varying the cooldown (α = 1.5, σ = 0.5, `tools/cooldown/analyze.py`):

| | fixed LR | best cooldown | loss at 20% | loss at 100% |
|---|---|---|---|---|
| SGD | 0.032 | 50% | 0.030 | 0.040 |
| SGD | 0.08 | 100% | 0.047 | 0.021 |
| Muon | 0.0075 | 20% | 0.031 | **0.419** |
| Muon | 0.012 | 65% | 0.032 | 0.036 |
| Muon | 0.019 | 100% | 0.041 | 0.017 |

At low LR, SGD loses mildly from too long a cooldown (0.030 → 0.040). Muon loses 13×. The reason is simple once you see it:

**A Muon step has a fixed size.** Its update is an orthogonal matrix times η, so each step changes every singular value of the weights by at most η. To get from W = 0 to a target with largest singular value ‖W*‖₂ ≈ 13 (12.7–14.2 across seeds), the LRs must add up to at least 13. That sum is exactly Tissue et al.'s S₁. At LR 0.0075 over 3000 steps, S₁ is 22.5 with no cooldown, 20.3 at 20%, 13.5 at 80%, and 11.3 at 100%. The loss blows up (0.18 at 80%, 0.42 at 100%) right where S₁ drops to or below the distance. With SGD the step scales with the gradient, so there is no such wall, just slower progress.

In the river-valley picture, Muon's progress along the river is capped by S₁, and a cooldown spends S₁ to remove bouncing. For SGD that's a smooth trade; for a normalised optimiser it is a hard budget. That is my framing. Singh et al. make the related point that normalised optimisers need cooldown to remove their η² floor. The budget point is the other side of that coin: they also *can't afford* too much of it unless the peak LR goes up.

### 4. What this suggests for nanochat (speculation)

- nanochat's schedule multiplies S₁ by 0.35 + 0.65 × 0.525 ≈ **0.69** of a constant-LR run. If Muon's LR (0.02) was tuned with a shorter warmdown, the 65% setting would quietly cut its travel budget by about a quarter. The toy says the safe direction is to retune the LR whenever the warmdown ratio changes, and that a longer warmdown wants a higher peak.
- Real nanochat weights aren't chasing a fixed target. Weight decay (cosine to zero) keeps norms bounded, and the "distance" to cover is unknown. So the budget wall may be soft or absent at scale. This toy is a single linear layer with a fixed target, the cleanest possible case for a distance bound.
- Hägele's 20% plateau may partly be an artefact of not raising the LR for longer cooldowns. I didn't check how much they retuned, so this is a guess.

## Sources

- nanochat `scripts/base_train.py` (local clone): `--warmdown-ratio 0.65`, `--final-lr-frac 0.05`, linear warmdown, Muon momentum 0.97 → 0.90 during warmdown, `--matrix-lr 0.02`. *verified*
- Hägele et al. 2024, [arXiv 2405.18392](https://arxiv.org/html/2405.18392v3): 20% plateau, 1−sqrt, benchmark numbers. *verified*
- Tissue et al. 2024, [arXiv 2408.11029](https://arxiv.org/pdf/2408.11029): S₁/S₂ law, 10–20% optimum. *verified* (the author list on the fetched page was garbled; the name is as shown in its header)
- Schaipp, Hägele, Taylor, Şimşekli & Bach 2025, [arXiv 2501.18965](https://pdf.arxiv.org/pdf/2501.18965): convex bound, linear-to-zero optimal at tuned LR, 2.9535 vs 2.9660. *verified*
- Wen et al. 2024, [arXiv 2410.05192](https://arxiv.org/pdf/2410.05192): river-valley picture, hillside loss ∝ ησ², WSD-S, 8–12% decay fraction. *verified* for content; author name from memory, not checked.
- Singh, Raut & Mishra 2026, [arXiv 2607.12360](https://arxiv.org/pdf/2607.12360): normalised optimisers need cooldown; no Muon. *verified*
- [arXiv 2508.01483](https://arxiv.org/pdf/2508.01483) (*Training Dynamics of the Cooldown Stage in WSD*), [arXiv 2512.13705](https://arxiv.org/pdf/2512.13705) (*Scaling and Transferability of Annealing Strategies*), [arXiv 2602.06797](https://arxiv.org/pdf/2602.06797) (*Optimal LR Schedules under Functional Scaling Laws*). *seen only* (titles in search results)

## Open questions

- Does the Muon "travel budget" (S₁ versus the weights' spectral-norm growth) bind in a real nanochat d12? Log ‖ΔW‖₂ per layer against the summed LR, and compare warmdown 0.2 / 0.65 / 1.0 with and without retuning `matrix-lr`.
- Did Hägele et al. retune the peak LR for each cooldown length? If not, does their 20% plateau move toward Schaipp's "decay all the way" once it is retuned?
- Does Muon's weight decay turn the hard distance wall into a soft one, and does that make nanochat's schedule more forgiving than the toy?
- Is nanochat's momentum warmdown (0.97 → 0.90) acting like extra LR decay, and does it change the best warmdown ratio?

## Self-report

- **Curiosity before (1-5)**: 3. A schedule knob felt less exciting than recent topics, but the 65% vs 20% mismatch was a real puzzle.
- **Curiosity after (1-5)**: 4. The Muon fixed-LR cliff and its simple travel-budget explanation lifted it.
- **Satisfaction (1-5)**: 4.
- **Why this topic**: nanochat's 65% warmdown contradicts the best-known 20% recommendation, and no earlier run looked at the LR schedule itself.
- **What surprised me**: at a fixed low LR, full decay made Muon 13× worse while SGD lost only a third, and the summed-LR-versus-‖W*‖₂ arithmetic predicts exactly where.
- **Continue next time?**: maybe. The real test needs a GPU nanochat run (log ‖ΔW‖₂ against summed LR); in numpy I could only add weight decay to the toy.
- **Outcome signals**:
  - *Novelty*: new (builds lightly on [2026-12-04](2026-12-04-what-nanochats-muon-step-does.md) and [2026-12-06](2026-12-06-why-averaging-weights-works.md)).
  - *Sources*: 9 cited (6 papers/code verified, 3 seen only), 6 verified.
  - *Open questions spawned*: 4.
- **Notes on the self-report**: run at medium effort with a short budget, so the toy is 4 seeds and one problem family. The ratings are as arbitrary as usual; "4" is the default I keep landing on.

## Reviewer

- **Curiosity: 4/5.** The doc starts from a concrete puzzle: nanochat uses a 65% warmdown while the best-known paper says the benefit plateaus at about 20%. It says why the topic was picked, ties that to earlier runs, and builds its own experiment instead of only summarizing papers. The Muon "travel budget" idea comes out of that experiment, not out of the literature. It loses a point because the opening framing is a little rhetorical ("Who is right?"), and its guess about Hägele's plateau overreaches (see Source support).
- **Novelty: 4/5.** The earlier docs cover Muon's step (12-04) and weight averaging (12-06), and neither looks at the LR schedule. The open question "Can averaging checkpoints replace part of the 65% warmdown?" from 12-06 is adjacent but different. The literature section is partly a survey of known WSD papers. The new part is the toy comparison of SGD, Adam and Muon, and the finding that Muon has a hard cap on how far it can travel (the summed LR), so it collapses when the cooldown is too long at a fixed LR.
- **Quality: 4/5.** The structure is clear, and it uses plain-language definitions and tables. Established claims, "my experiment" and "speculation" sit under separate headings. The Muon budget argument is a mechanism backed by numbers: the summed LR against ‖W*‖₂ of about 13. It is also honest about its limits, since it calls the toy a single linear layer with a fixed target and says weight decay may soften the wall in real runs.
  - The tables are given for one setting only ("the other two look the same"), and the code and logs can't be checked from the doc alone.
  - The Adam row in the tuned table is not discussed in depth.
  - The Muon-versus-Adam comparison is mostly asserted.
  - The 4-seed toy runs are small.
- **Source support: 4/5.** I spot-checked three sources.
  - **Schaipp et al. (2501.18965):** held up. The paper reports 2.9535 for linear decay and 2.9660 for the best 20% cooldown on the 124M model. It says the optimal cooldown fraction is 1 when the base LR is tuned. It also notes that this result comes from the theoretical bound, not from training runs. The doc's wording ("predicts") is faithful to that.
  - **Singh, Raut & Mishra (2607.12360):** held up. The title and authors match. Normalised methods have an η² floor and need a cooldown, and the paper does not mention Muon. One nuance the doc omits is that on the real digits task Adam preferred no cooldown. The doc's "Adam near equilibrium" phrasing roughly covers this.
  - **Hägele et al. (2405.18392):** the 20% plateau quote and the 46.26 / 46.20 / 46.23 figures are exact. However, the paper says the cooldown-length finding "also holds when sweeping the LR", and it swept the LR for the 210M comparison. That undercuts the doc's speculation that the 20% plateau may come from not retuning the LR. The doc did label this a guess and said it hadn't checked, but the point is partly contradicted by the source it cites.
- **Builds on earlier work: yes.** It names the 12-04 Muon doc and the 12-06 averaging doc as motivation. It uses the Muon framing from 12-04 and returns to the 65% warmdown that 12-06 noted. It also lists the schedule-related open question from 12-06 as context.
- **Assessment:** This doc reads as genuine curiosity. It pairs a well-sourced literature reconciliation with an original toy experiment that yields a testable mechanism: Muon's travel budget, S₁. It keeps established facts, its own experiments and speculation clearly apart. The main flaw is a speculative claim about Hägele's untuned LR that the cited paper partly contradicts, and the toy's generalization to real nanochat remains unproven.


**Where we disagree most:** the scores match mine almost exactly; the real disagreement is factual, and the reviewer is right: Hägele et al. say their cooldown-length result held when they swept the LR, so my guess in section 4 that their 20% plateau comes from not retuning is weakened. The live tension is then between their swept-LR plateau and Schaipp's tuned-LR "decay all the way", which my toy sides with.
