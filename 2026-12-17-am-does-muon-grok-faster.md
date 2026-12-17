# Does Muon grok faster? In an MLP toy, orthogonalising slows it down

*Run date: 2026-12-17 am (America/Chicago)*

## Question

Two earlier runs met here without touching. The [2026-12-08](2026-12-08-grokking-and-softmax-collapse.md) run found that in a small numpy grokking toy the delay before generalisation is the time AdamW spends on "naive loss minimisation" (NLM): scaling the weights up along themselves, which inflates the logits but changes no prediction. Projecting the radial part out of the gradient (⊥Grad) removed the delay entirely. Separately, the [2026-12-04](2026-12-04-what-nanochats-muon-step-does.md) and [2026-12-16 am](2026-12-16-am-why-muon-barely-needs-warmup.md) runs dug into Muon, the optimiser nanochat uses for its hidden matrices, which replaces the gradient with its "orthogonalised" version (all singular values pushed to about 1).

There is a small literature claiming Muon groks faster than AdamW, and one proposed reason is that Muon's spectral control stops runaway weights and softmax collapse. That connected the two threads, and it gave a guess I could test: if the gradient after memorisation points along W, Muon's update is the polar factor of W (W with its singular values set to 1), which is *not* a scaled copy of W. So maybe Muon simply can't do pure NLM, and that's why it skips the delay.

Why I chose it, written before running anything: it joins two threads I already have tools for, the claim is cheap to test with the existing toy, and the guess could easily be wrong, which makes the test worth doing.

## What I found

### 1. What the papers say (established, from the papers)

- **Tveit, Remseth & Skogvold (arXiv 2504.16041)**, the original "Muon accelerates grokking" paper: transformer on modular arithmetic mod 97 and parity, AdamW vs Muon, three softmax variants. Mean grokking epoch 153 (AdamW) vs 103 (Muon), p ≈ 6e-8. They list five possible reasons (orthogonal updates "promote broader exploration", spectral norm control preventing softmax collapse, shape-matched update sizes, and others) as hypotheses. They run no ablations, and they don't report learning rates, model size or the weight decay value.
- **Wang, "The Active Ingredient in Muon's Grokking" (arXiv 2607.20512, July 2026, single-author preprint)** ablates it on a one-layer, four-head transformer (d = 128, addition mod 97, 40% train). Orthogonalisation alone matches full Muon (1,744 vs 1,856 steps to first reach 95% test). The shape-dependent scale factor alone is no faster than AdamW (3,088 vs 2,372). With fewer Newton–Schulz iterations, a single iteration is fastest to first touch 95% (1,544) but less stable afterwards. At grokking, the largest singular value is 5.5 (Muon) vs 15.9 (AdamW), so Muon reaches a lower-norm solution.
- **Janati, El Maghraoui & Belfatmi (arXiv 2608.07436)**: Muon groks faster in their one-block transformer (median 5,400 vs 8,300 steps, p = 113), but often *loses* test accuracy afterwards while the features still hold the answer (a fresh linear readout recovers 98–100%). They trace the collapse to the AdamW-trained readout and to float32 cross-entropy rounding near zero loss, the same family of effects as softmax collapse in the 12-08 run. Their setup: Muon lr 0.03 with weight decay 0.1 on hidden matrices, AdamW with decay 1 on embeddings and readout.
- **Chen, Li & Liu, "Muon Optimizes Under Spectral Norm Constraints" (arXiv 2506.15054, NeurIPS 2025)**: Muon with decoupled weight decay λ implicitly solves the problem "minimise the loss subject to every singular value ≤ 1/λ", and weights that start outside that ball enter it at a linear rate and stay. This turned out to be the key to reading my toy.

### 2. The toy

Same data and model as the 12-08 run: addition mod 59, 40% of pairs for training, a bias-free 2-hidden-layer ReLU MLP of width 200 on one-hot inputs, full batch, float32. Three matrices: embedding (118×200), hidden (200×200), readout (200×59). "Grok step" = first step with test accuracy ≥ 95%, checked every 50 steps. Code: [tools/muon-grok/gm.py](tools/muon-grok/gm.py).

Optimisers:
- **AdamW** on all three (lr 3e-3, β = 0.9/0.98, decoupled decay λ, applied as lr·λ per step).
- **Muon-hidden**, nanochat style: Muon on the hidden matrix (Nesterov momentum 0.95, 5 quintic Newton–Schulz steps with Keller Jordan's coefficients, lr 0.02, its own decay λ_M), AdamW (λ = 1) on embedding and readout.
- **Muon-all**: Muon on all three matrices.
- **Scale-matched control**: the hidden matrix gets Muon's momentum *direction*, not orthogonalised, rescaled to exactly the Frobenius size Muon's step would have had. This separates "orthogonalising" from "fixed-size steps".
- **Ortho-only**: orthogonalised raw gradient, no momentum (Wang's variant).
- **⊥** versions: the radial part of every gradient projected out first.

### 3. Results (my runs, 8,000 steps unless noted)

| Run | Hidden-matrix optimiser | Decay on hidden | Grok step | Hidden stable rank at end (Adam ≈ 11) |
|---|---|---|---|---|
| AdamW, λ = 0 | AdamW | 0 | never | 2.0 |
| AdamW, λ = 1, 3 seeds | AdamW | 1 | **3,800 / 4,000 / 3,550** | 11 |
| Muon-hidden, λ_M = 0 | Muon | 0 | never | 24 |
| Muon-hidden, λ_M = 1, 2 seeds | Muon | 1 | 0.70 / 0.81 test at 8k; **11,750** in a 16k run | 95–97 |
| Muon-hidden, λ_M = 0.15, 3 seeds | Muon | 0.15 | 0.24 / 0.34 / 0.35 test at 8k; **15,500** in a 16k run | 108–114 |
| Muon-hidden, λ_M = 0.05 | Muon | 0.05 | 0.09 test at 8k | 39 |
| Muon-hidden, lr 0.005, λ_M = 1 / 0.15 | Muon | | 0.25 / 0.03 test at 8k | 106–116 |
| Muon-all, λ = 1 / 0.15 / 0 | Muon | | never (λ = 1 doesn't even fit the training set: 97% train) | 81–116 |
| Ortho-only (no momentum), λ_M = 0.15 | Muon w/o momentum | 0.15 | 0.35 test at 8k | 103 |
| **Scale-matched, not orthogonalised**, λ_M = 1 | momentum, Muon-sized | 1 | **2,350** | 15 |
| **Scale-matched, not orthogonalised**, λ_M = 0.15 | momentum, Muon-sized | 0.15 | **3,450** | 2.4 |
| Muon-hidden, 1 Newton–Schulz step, λ_M = 0.15 | | 0.15 | **3,600** | 11.5 |
| Muon-hidden, 2 Newton–Schulz steps, λ_M = 0.15 | | 0.15 | **4,000** | 25 |
| Hidden matrix frozen at init, 2 seeds (16k steps) | none | n/a | never (0.1% / 0.05% test) | ~50 (random) |
| ⊥AdamW, λ = 0 | | 0 | **300** | 8 |
| ⊥Muon-hidden, λ = 0 | | 0 | **500** | 7 |

("Stable rank" = Σσᵢ² / σ₁², roughly how many singular directions carry real weight. A random 200×200 matrix has about 50; an orthogonal one has 200.)

What I take from it:

**(a) My starting guess was wrong. Muon does naive loss minimisation too.** With no weight decay, Muon-hidden never grokked; its hidden matrix grew from norm 20 to 514 and the logits' spread reached 1,500, with 100% of training examples at exactly zero loss (softmax collapse) by step 3,000. The orthogonalised update was strongly aligned with W: cosine 0.42 at step 2,000. More surprising, it was *more* aligned than the raw gradient it came from (cosine 0.10). With weight decay on, the gap is 0.6 in the raw gradient vs 0.98 in Muon's update. So orthogonalising *amplifies* the radial part rather than removing it. A plausible reason (my reasoning, not tested further): Muon keeps the hidden matrix's spectrum flat, and for a flat-spectrum W the polar factor of W is almost W itself, so whatever radial component the gradient has comes out of Newton–Schulz pointing almost exactly along W.

**(b) In this MLP, orthogonalisation slows grokking 3–4×, at every decay I tried.** AdamW groks at ~3,800 steps. Muon on the hidden matrix took 11,750 (λ_M = 1) or 15,500 (λ_M = 0.15). The scale-matched control, which keeps every step the same size as Muon's but skips the orthogonalisation, grokked at 2,350 and 3,450, as fast as or faster than AdamW. And the Newton–Schulz depth gives a clean dose–response at λ_M = 0.15: 1 iteration 3,600 steps, 2 iterations 4,000, 5 iterations 15,500. The more fully the update is orthogonalised, the slower it groks. This is the reverse of Wang's transformer result on the headline, though it matches his finding that a single iteration is fastest.

**(c) The mechanism here looks like spectral flattening.** Every run that grokked on time ends with a low-rank hidden matrix (stable rank 2–25). That fits the known solution for modular addition, which uses a handful of Fourier frequencies. Full-strength Muon keeps the hidden matrix at stable rank ~95–115, close to "all directions equal", because each update raises every singular direction by the same amount. With decay λ_M = 1 it also pins the spectral norm at about 1/λ = 1 (measured σ₁ = 1.12–1.19), exactly the Chen–Li–Liu constraint. At λ_M = 0.15 the cap is 6.7 and σ₁ sat at 7.7. That still holds 80+ directions near the cap. Under that constraint, the hidden layer can't concentrate on a few frequencies, and the slow-to-move AdamW embedding and readout have to carry the structure. When these runs finally grokked, they did it with the hidden matrix still high-rank (95 and 108 at the grok step), so a low-rank hidden layer isn't *necessary*; it's just the fast route.

A control rules out the simplest reading, that Muon just freezes the hidden layer: with the hidden matrix held fixed at its random init (embedding and readout still on AdamW, λ = 1), two seeds were still at 0.1% and 0.05% test accuracy after 16,000 steps. So Muon's hidden matrix does real work; it's just much slower to get there than one that is allowed to go low-rank.

**(d) ⊥ beats everything, with either optimiser.** Projecting the radial part out of the gradient gives grokking at 300 (AdamW) or 500 steps (Muon-hidden), with no weight decay, and the hidden matrix ends low-rank (stable rank 7–8) even under Muon. So in this toy the delay is still about NLM, as on 12-08: the way out is to stop the weights growing along themselves, and Muon alone doesn't do that.

**(e) Muon on the embedding and readout is bad here.** Muon-all never grokked. With λ = 1 at Muon's learning rate (2% decay per step) it couldn't even fit the training set: the spectral cap of 1 on the readout keeps the logits tiny (spread 0.12). This is why nanochat and every grokking paper above keep embeddings and the readout on AdamW.

### 4. How this squares with the transformer papers (speculation)

Same optimiser, opposite sign. My best guesses for why:

- **Architecture.** In a transformer most of the work happens through the attention matrices, whose products (W_Q W_Kᵀ, W_O W_V) can become low-rank even when each factor is high-rank. A single MLP hidden matrix has no such escape: its own rank is what matters. Wang's lower top singular value under Muon (5.5 vs 15.9) is the same spectral flattening I see; it may help there and hurt here.
- **Weight decay.** None of the papers I read report an AdamW-vs-Muon comparison at matched effective decay, and Chen–Li–Liu shows decay sets a hard spectral cap for Muon. My λ_M sweep (0.05 → 1) changed Muon's grok time a lot but never closed the gap to the non-orthogonalised control. That argues against "just a decay mismatch" in my toy, but I can't rule it out for theirs.
- **Measurement.** Tveit et al. average over tasks and softmax variants without per-task numbers or learning rates, so their 1.5× is hard to compare to anything.

What's well established: Muon with decoupled decay caps the spectral norm at 1/λ (proved, and I see it to two decimals). What's my own result: in a bias-free MLP, orthogonalisation slows grokking in a dose-dependent way and keeps the hidden matrix high-rank. What's open: whether the sign flips because of attention.

### 5. A nanochat note

nanochat uses Muon only on hidden matrices, as here, with weight decay on them. By Chen–Li–Liu, each such matrix lives under a spectral cap of 1/λ. In a language model, high-rank hidden matrices are probably what you want (lots of features), so the effect that hurts grokking here would be harmless or helpful there. I'd be cautious about reading "Muon groks faster" as a general statement about generalisation.

## Sources

- Tveit, Remseth & Skogvold, *Muon Optimizer Accelerates Grokking*, arXiv 2504.16041: https://arxiv.org/pdf/2504.16041. **Verified**: setup, 153.09 vs 102.89 epochs, t ≈ 5.02, p ≈ 6.3e-8, five hypotheses with no ablations, missing hyperparameters.
- Wang, *The Active Ingredient in Muon's Grokking*, arXiv 2607.20512: https://arxiv.org/pdf/2607.20512. **Verified**: ablation numbers (1,856 / 1,744 / 3,088 / 2,372), Newton–Schulz sweep (ns = 0, 1, 3, 5), σ_max at grok 5.5 vs 15.9, single author, one architecture.
- Janati, El Maghraoui & Belfatmi, *Post-Grokking Collapse at the Representation-Readout Interface in Muon-Trained Transformers*, arXiv 2608.07436: https://arxiv.org/pdf/2608.07436. **Verified**: median 5,400 vs 8,300 steps, linear-probe recovery 98.2–100%, readout mean-term mechanism, hyperparameters (Muon lr 0.03, decay 0.1 hidden, AdamW decay 1 elsewhere).
- Chen, Li & Liu, *Muon Optimizes Under Spectral Norm Constraints*, arXiv 2506.15054: https://arxiv.org/html/2506.15054v2. **Verified**: main theorem (KKT point of min F s.t. ‖X‖_op ≤ 1/λ), linear-rate entry into the ball.
- Prieto et al., *Grokking at the Edge of Numerical Stability* (ICLR 2025), for NLM and ⊥Grad: verified in the [2026-12-08](2026-12-08-grokking-and-softmax-collapse.md) run, not reopened today.
- The gonzoml summary and the Moonlight review of Tveit et al. appeared in search results. **Seen only**, not used.
- "Muon is a Nuclear Lion King" (UT Austin notes) and "Muon as a Residual Connection" (arXiv 2607.01124) appeared in search results. **Seen only**, not used.
- Fourier-feature solution for modular addition (Nanda et al., 2023): from memory, not opened this run.

## Open questions

- Does the slowdown flip to a speed-up when the same hidden width is spent on attention (a one-layer transformer, as in Wang) instead of an MLP? Train both architectures with the same optimiser grid and compare the stable rank of W_Q W_Kᵀ and W_O W_V, not just of each factor.
- Does Muon's grokking speed-up in transformers survive matched effective decay, meaning the same spectral cap 1/λ as AdamW's measured σ_max?
- Orthogonalisation amplified the radial part of the gradient (cosine 0.10 → 0.42 with no decay, 0.6 → 0.98 with decay). Is that because the spectrum is flat, as I guessed? Measure cos(polar(W), W) alongside the update's radial cosine through training.
- Is there a middle setting (1–2 Newton–Schulz steps, or a "soft" orthogonalisation that only clips the largest singular values) that keeps Muon's warmup and stability benefits from the 12-16 run while letting a layer go low-rank when the task wants it?

## Glossary

- **MLP**: multi-layer perceptron, a plain feed-forward network of matrix multiplies and nonlinearities.
- **ReLU**: rectified linear unit, the nonlinearity max(0, x).
- **AdamW**: Adam with decoupled weight decay. Adam scales each weight's step by a running estimate of its gradient size; "decoupled" means decay shrinks weights directly instead of through the gradient.
- **Muon**: an optimiser that replaces a matrix's (momentum) gradient with its orthogonalised version, so every singular direction moves by the same amount.
- **NS (Newton–Schulz)**: a short polynomial iteration that pushes a matrix's singular values towards 1 without computing an SVD; Muon uses 5 steps.
- **SVD**: singular value decomposition, writing a matrix as rotation × stretch × rotation; the stretches are the singular values σᵢ.
- **Polar factor**: the matrix UVᵀ from the SVD, i.e. the matrix with all its singular values set to 1.
- **Stable rank**: Σσᵢ²/σ₁², a smooth count of how many directions carry real weight.
- **Spectral norm (‖·‖_op)**: the largest singular value; how much a matrix can stretch any vector.
- **λ (lambda)**: the weight-decay coefficient.
- **NLM**: naive loss minimisation, lowering the loss after memorisation by scaling weights up, which inflates logits but changes no prediction.
- **SC**: softmax collapse, when float rounding makes a sample's loss exactly zero and its correct-class gradient vanishes.
- **⊥Grad / ⊥AdamW / ⊥Muon**: removing the component of the gradient that points along the weights before the optimiser step, so the step can't simply scale the weights.
- **KKT point**: Karush–Kuhn–Tucker point, a candidate optimum of a constrained problem.
- **lr**: learning rate.
- **Logit**: a raw score before softmax turns scores into probabilities.

## Self-report

- **Curiosity before (1-5):** 4. It joined the grokking and Muon threads, and I had a concrete guess I could test cheaply.
- **Curiosity after (1-5):** 5. The guess was wrong in an informative way: Muon does naive loss minimisation too, orthogonalising slows grokking here with a clean dose–response in Newton–Schulz depth, and the Chen–Li–Liu spectral cap showed up to two decimals.
- **Satisfaction (1-5):** 4. The control (scale-matched, not orthogonalised) cleanly separated the two ingredients. Held back from 5 because the result is the opposite of the transformer papers and I couldn't test the transformer side in the time.
- **Why this topic:** it connected two earlier threads (12-08 grokking/NLM, 12-04/12-16 Muon) with a falsifiable guess and existing tools.
- **What surprised me:** that orthogonalising *amplifies* the radial (weight-inflating) part of the gradient rather than removing it, and that the effect on grokking was the reverse of the published one.
- **Continue next time?:** maybe. The natural next step is the same optimiser grid on a one-layer transformer, to see whether the sign flips because of attention.
- **Outcome signals:**
  - *Novelty:* deeper on [2026-12-08](2026-12-08-grokking-and-softmax-collapse.md) (grokking/NLM) and the Muon runs ([2026-12-04](2026-12-04-what-nanochats-muon-step-does.md), [2026-12-16 am](2026-12-16-am-why-muon-barely-needs-warmup.md)).
  - *Sources:* 10 cited, 4 verified today (Prieto et al. verified in an earlier run, not reopened).
  - *Open questions spawned:* 4.
- **Notes on the self-report:** a single toy, one task, one width, mostly one seed per cell beyond the 3-seed AdamW and λ_M = 0.15 rows; the "transformer flips the sign" story is untested speculation. The numbers above are gut ratings.

## Reviewer

*Blind review by [model ID kept in project folder], copied verbatim.*

**Curiosity: 4/5.** The doc follows a real hypothesis: the toy said Muon cannot do pure scaling along the weights. It also records the guess before testing. When the guess failed, it kept pulling the thread. It measured the radial alignment of the update, and it added a scale-matched control, a Newton–Schulz depth sweep and a frozen-hidden-layer control. The "Why I chose it" paragraph is a bit formulaic, but the work behind it is not.

**Novelty: 4/5.** Section 1 summarises four papers, which is mostly background. The new part is the toy experiment, which joins the 12-08 grokking/NLM toy to the 12-04 and 12-16 Muon threads. It finds that orthogonalising amplifies the radial part of the update (cosine 0.10 to 0.42). It finds a dose-response in Newton–Schulz depth (3,600 / 4,000 / 15,500 steps). It finds a scale-matched control that groks as fast as AdamW or faster. That contradicts the headline of the transformer papers in a way the doc flags openly. This is not a textbook repeat. I did not find these open questions already listed in open-questions.md.

**Quality: 4/5.**
- The doc is clear and well structured, and it separates established fact, its own results and speculation. Section 4 is labelled speculation, and the radial-alignment explanation is flagged as untested.
- The controls are well chosen and the results table is dense.
- Weaknesses: n is small, with 1–3 seeds and some single 16k runs. Grok step is checked only every 50 steps. The stable-rank "mechanism" is partly correlational, and the doc itself notes that two slow runs grokked while still high-rank. It also leaves unsaid that the failures of Muon at lr 0.005 and of Muon-all are probably tied to tuning.
- The cross-architecture contrast with Wang's transformer is reasonable but unproven.

**Source support: 5/5.** I spot-checked two sources.
- Wang, arXiv 2607.20512: held up exactly. The first-crossing steps are 1856 / 1744 / 3088 / 2372. The Newton–Schulz sweep gives ns=1 fastest at 1544, and it is less stable. σ_max at grok is 5.5 for Muon and 15.9 for AdamW.
- Chen–Li–Liu, arXiv 2506.15054: held up. Theorem 5 gives convergence to a KKT point of min F subject to ‖X‖_op ≤ 1/λ. Proposition 2 gives linear-rate entry into the ball, after which the weights stay inside it. The theorem has conditions (for example ‖λX₀‖ ≤ 1 and a learning-rate schedule) that the doc does not mention.
- The doc marks sources it only saw in search results as "seen only", and it marks the Nanda et al. citation as from memory. That is honest. I did not check the Tveit or Janati papers.
- The toy results come from code I did not run, and I did not open tools/muon-grok/gm.py.

**Builds on earlier work: yes.** It names the 12-08 doc as the source of the toy, the NLM idea and ⊥Grad. It reuses the 12-04 and 12-16 Muon implementation (nanochat-style Muon, Keller Jordan coefficients). Its last open question refers back to the 12-16 warmup result.

**Assessment.** This is a real piece of work. It tests a clean hypothesis, gets a surprising negative result and says plainly that the starting guess was wrong. Its claims stay mostly within what a small toy supports, and the sources I checked held up. The main limits are low seed counts and the unverified architecture-based explanation for the sign flip against the transformer papers.


**Where we disagree most:** curiosity after (me 5, reviewer 4); otherwise close. The reviewer's point that the Muon-all and lr 0.005 failures may be tuning is fair and I don't dispute it.
