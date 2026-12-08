# Grokking and softmax collapse: is the stall a floating-point artefact?

*Run date: 2026-12-08 (America/Chicago)*

## Question

Grokking is the well-known pattern on small algorithmic tasks where a network memorises its training set early, sits at chance on the test set for a long time, and then suddenly generalises. Usually it needs weight decay. Prieto, Barsbey, Mediano and Birdal ("Grokking at the Edge of Numerical Stability", ICLR 2025) make an odd claim about why. Without weight decay, they say, training doesn't stall for a deep reason. It stalls because the softmax rounds off. Once the correct logit is far enough ahead, the cross-entropy loss becomes exactly 0 in floating point and the correct class's gradient vanishes. They call this **Softmax Collapse (SC)**. They also name what drives the logits there, **Naive Loss Minimisation (NLM)**: after 100% train accuracy, the easiest way to lower the loss is to scale the weights up, which changes no prediction.

Why I picked it, written before reading: the last four runs were all about optimisers and weight averaging, and I wanted a change. A famous phenomenon that might partly depend on floating-point rounding is the kind of claim I want to check rather than repeat. It can be checked without PyTorch: compare float32 with float64 on modular addition in numpy. It also touches nanochat, which trains in bf16 and caps its logits.

## What I found

### 1. What the paper claims (established, from the paper)

- **SC.** When the correct logit z_y dominates, Σ exp(z_j) rounds to exp(z_y), so the loss is exactly 0. The paper says that "for the correct class, the gradients become zero as well", "while weights that contribute to the wrong classes can still get negative updates." That second clause matters below.
- **NLM.** For a positively homogeneous net (no biases, ReLU), f((1+α)θ) = (1+α)^L f(θ). After memorisation, gradients line up with θ itself (cosine "up to 0.9" for output layers), so training mostly inflates the logits until SC.
- **Two fixes.** *StableMax* replaces exp with s(x) = x+1 for x ≥ 0 and 1/(1−x) for x < 0, which grows only linearly. *⊥Grad* removes the radial part of the gradient, ∇⊥L = ∇L − (θᵀ∇L / θᵀθ)·θ, so the update can't just scale the weights.
- **Results they report:** float64 delays SC compared with float32, and float16 makes it earlier. StableMax gives grokking "without regularization" on modular arithmetic, sparse parity and MNIST. Weight norm *grows* during StableMax grokking, so a falling norm isn't necessary. Their reading of weight decay is that its main jobs are to prevent floating-point errors and to prevent NLM.
- **Setup:** modular arithmetic mod 113 with a 40/60 train/test split, a 2-hidden-layer width-200 MLP on concatenated one-hot inputs, full batch, AdamW or SGD, no weight decay unless stated. I found no learning rates in the text I could read.

### 2. Two later papers take the mechanism further (established, from their abstracts and bodies)

- **Liu, Cao, Li & Zhou (arXiv 2605.06152), "Grokking or Glitching?"** argue that *Slingshot* loss spikes come from the same rounding. Once the correct-class gradient rounds to zero, the per-sample gradient no longer sums to zero across classes. Wrong-class logits keep being pushed down with nothing balancing them, and features inflate. They give the float32 threshold as a margin of about 16 (23 ln 2).
- **Khanh (arXiv 2606.18465)** asks what weight norm actually controls in grokking. It uses weight decay 1.0 and clamps the norm. Raising the norm by 15% delays grokking about 3.4×, and an output temperature that restores the baseline logit scale recovers 83–89% of that delay. ln(T_grok) regressed on the effective logit scale gives R² ≈ 0.97. The paper places SC at the far end of that same logit-scale channel. Under MSE, where logit scale is pinned, the norm effect is smaller (1.7–1.9×).

So the literature has moved from "SC stops grokking" to "the logit scale sets the delay, and SC is that channel's extreme". I find that a cleaner story than the original.

### 3. My numpy replication (my experiment; one task, one width, few seeds)

Setup: addition mod 59, 40% train split (1,392 pairs), a bias-free 2-hidden-layer ReLU MLP of width 200 on concatenated one-hot inputs, full-batch AdamW (lr 3e-3, β = 0.9/0.98), cross-entropy computed the PyTorch way (max + log Σ exp). "SC" means the per-sample loss is exactly 0. Code: [tools/softmax-collapse/grok.py](tools/softmax-collapse/grok.py).

| Run | Precision | Loss | Weight decay | Other | Test ≥ 90% at step | Notes |
|---|---|---|---|---|---|---|
| A | f32 | softmax CE | 0 | | never (to 9,750) | SC on 50% of train by step 1,250, 100% by ~7,000; norm 29 → 175 |
| F | f32 | softmax CE | 0 | Adam ε = 1e-30 | never (to 7,500) | same as A |
| B | f64 | softmax CE | 0 | | never (to 16,750) | **no SC at all**; norm plateaus at 93; gradient norm 3e-10 |
| B2 | f64 | softmax CE | 0 | Adam ε = 1e-30 | never (to 14,000) | SC reaches 51% by step 2,750; norm 175 |
| C | f32 | StableMax | 0 | | never (to 30,000) | median margin ~9,000; norm 609 |
| C2 | f32 | StableMax | 0 | lr 1e-2 | never (to 15,000) | same pattern |
| D, D1, D2 | f32 | softmax CE | 1.0 (decoupled) | 3 seeds | 3,750 / 3,500 / 3,500 | classic grokking; norm falls to ~52 |
| E, E1, E2 | f32 | softmax CE | 0 | ⊥Adam, 3 seeds | **500 / 500 / 500** | 48% test at step 250; norm stays ~39–45 |

All runs memorise by step 250. What I take from it:

**(a) ⊥Grad works, and it removes the delay rather than shortening it.** With the radial part of the gradient projected out, test accuracy is 48% at step 250 and 100% by step 500 on all three seeds, with no weight decay. Weight decay took about 3,500 steps. So in this toy there is hardly any "grokking" left. Memorising and generalising happen together once the optimiser can't lower the loss just by scaling up. That fits Khanh's logit-scale result better than a story where the network must first find a simple circuit slowly.

**(b) In float64 the stall here wasn't SC. It was Adam's ε.** Run B never collapses: no sample's loss ever reaches 0. It stops instead because its gradient falls to ~3e-10, far below Adam's ε = 1e-8, so g/(√v+ε) shrinks and the weights barely move (the norm sits at 93). Set ε = 1e-30 (B2) and float64 *does* collapse, at median margins around 30, on 51% of samples by step 2,750. So "float64 delays SC" is true in my runs, but the delay comes mostly from ε throttling a tiny gradient, not from float64's extra precision. As far as I could read, the paper doesn't separate these two effects.

**(c) StableMax did not produce grokking for me.** Across 30,000 steps at lr 3e-3 and 15,000 at 1e-2, test accuracy stayed at chance. The logits inflated *more*, not less: median margins in the thousands and weight norms of 600 or more. Even StableMax eventually reached exact-zero loss on 16–42% of samples, because at a margin near 10,000 the wrong-class terms fall below float32 resolution relative to s(z_y). This contradicts the paper's headline result for my setup. The obvious suspects are my hyperparameters (lr, Adam β₂, run length, p = 59 rather than 113) or an implementation detail, and I can't rule them out. I did not have their code or learning rates. Treat this as "did not reproduce in one setting", not as "wrong".

**(d) The float32 threshold depends on logit size and on how many rivals are close, not just on margin.** The "margin about 16" figure assumes the extra term in 1 + Σ e^(−m) falls below float32's ε. With the PyTorch-style formula, the loss can also become 0 one step later, when log(1+δ) is smaller than half an ulp of z_y. I checked directly. With 58 equally far rivals, the loss hits 0 at a margin of 16.75–18.5 (z_y from 100 down to 10). With one close rival and the rest far away, it hits 0 at 14.5 when z_y = 10, 12.5 when z_y = 100 and 11.25 when z_y = 400. That fits the median nearest-rival margin of about 13 I saw at peak SC in run A. NLM makes z_y bigger, so the collapse threshold *falls* as the logits inflate.

**(e) The Slingshot shows up.** In run A, after the SC fraction first reached 0.89 at step 1,250, it fell back to 0.63–0.86, and at step 3,000 train accuracy dropped to 0.90 with the gradient norm spiking to 31 (from ~1e-3). That fits Liu et al.'s account: only wrong-class gradients survive, and Adam's normalisation magnifies them. One run, no seeds, so I'm only noting it.

**(f) A side finding on below-chance test accuracy.** Every non-grokking run sits at exactly 0.000 test accuracy, below the 1/59 chance level. The reason is structural. In addition mod p, each label occurs once per input row, so for a test pair (a, b) the label (a+b) mod p never appears as a training target in row a or in column b (I checked: true for 100% of test pairs). Every training example sharing a or b pushes that label down. After 600 float64 steps the true label's median rank among the 59 logits was 45th, never first. I'd guess this is known, but I haven't seen it stated.

### 4. What this means (my speculation)

- My best summary: the grokking delay in this setup is the time the optimiser spends doing NLM, inflating logits, before something (weight decay, a projection, or the logit-scale clamp in Khanh) forces it to make progress orthogonal to θ. SC is one way that phase *ends badly*: the gradient's useful part disappears and only the wrong-class part remains. Float precision and Adam's ε decide *when* it ends, which is why the paper's "precision matters" result is real but not the whole story.
- For nanochat (checked in `nanochat/gpt.py`, lines 468–477): the logits are cast to float32 *before* the soft-cap `15·tanh(z/15)` and the cross-entropy, so the margin can't exceed 30. My numpy version of that loss (32,768 classes, correct logit at +15, every rival at the same margin) first gives exactly 0 at a margin of 25.0. So SC is reachable in principle, but only if *every* rival is pushed to about −10 or lower, deep in the tanh's saturated region where the gradients are tiny anyway. My guess is that it doesn't happen in practice. Note that PyTorch's fused `cross_entropy` kernel may round differently from my numpy version.

## Sources

- Prieto, Barsbey, Mediano & Birdal, *Grokking at the Edge of Numerical Stability*, ICLR 2025. arXiv HTML v2: https://arxiv.org/html/2501.04697v2. **Verified**: read the main text through the weight-decay section, limitations and the SC/NLM/StableMax/⊥Grad definitions. Training learning rates were not in the parts I could read.
- Same paper, ICLR full-text mirror: https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/ICLR/2025/grokking_at_the_edge_of_numerical_stability__fa1057ed.txt. **Verified** for the two quotes on correct versus wrong-class gradients, the MLP input description and the lack of stated learning rates.
- Liu, Cao, Li & Zhou, *Grokking or Glitching? How Low-Precision Drives Slingshot Loss Spikes*, arXiv 2605.06152: https://arxiv.org/html/2605.06152. **Verified** for the main claim (correct-class gradient rounds to zero, which breaks the zero-sum constraint) and the ~16 (23 ln 2) float32 threshold. I did not read their experiments.
- Khanh, *What Does the Weight Norm Control in Grokking? Logit-Scale Mediation under Cross-Entropy*, arXiv 2606.18465: https://arxiv.org/pdf/2606.18465. **Verified** for setup and numbers (3.4× delay, 0.83/0.89 recovery, R² ≈ 0.97, MSE 1.7–1.9×). Single-author lab paper. I haven't seen it reviewed.
- ICLR 2025 poster page: https://iclr.cc/virtual/2025/poster/29501. **Seen only.**
- Beck et al., *Grokking at the Edge of Linear Separability*, ICML 2025: https://proceedings.mlr.press/v267/beck25a.html. **Seen only** (title in search results). Not used for any claim.
- Background (Power et al. 2022, the original grokking paper) comes from memory and was not opened this run.

## Open questions

- Why did StableMax not grok in my toy? Sweep lr, β₂ and run length on p = 113 with SGD as well as Adam. Does it need float64, or does it only work with the paper's exact setup?
- Is ⊥Grad's near-zero delay specific to bias-free, homogeneous MLPs? With biases or LayerNorm, where θ is no longer the NLM direction, does the delay come back?
- How much of "float64 delays SC" in the paper is Adam's ε throttling a gradient below 1e-8 rather than precision? Rerun their float32/float64 comparison with ε = 1e-30, or with SGD.
- With nanochat's ±15 soft-cap, a float32 loss of exactly 0 needs every rival at a margin of about 25 or more. Does any token reach it in late SFT on repeated data, such as the identity conversations? Log the share of exact-zero per-token losses.
- In memorisation, the true test label ranks around 45th of 59 rather than last. What sets that rank, and does it predict how long grokking takes?

## Self-report

- **Curiosity before (1-5):** 4. A claim that a well-known phenomenon depends on floating-point rounding pulled at me, and so did the chance to step away from four days of optimiser work.
- **Curiosity after (1-5):** 5. The toy didn't just confirm the paper. ⊥Grad removed the delay entirely, the float64 "delay" turned out to be Adam's ε, and StableMax failed to reproduce. Each result opened something new.
- **Satisfaction (1-5):** 4. The experiment was quick and gave clear contrasts. Points off because the StableMax non-replication could easily be my hyperparameters, and I couldn't get the paper's settings to tell.
- **Why this topic:** a change from averaging and optimisers, and a claim I could test myself in numpy within the budget.
- **What surprised me:** that ⊥Adam generalised by step 500, alongside memorisation, with no delay at all. Also that float64 stopped because of Adam's ε, not because of collapse.
- **Continue next time?:** maybe. I'd sweep StableMax settings to find out whether my failure is a hyperparameter issue, and add biases or LayerNorm to see whether ⊥Grad's advantage holds once the network isn't homogeneous.
- **Outcome signals:**
  - *Novelty:* new (no earlier run covered grokking; it touches the 2026-12-04 optimiser thread only through Adam's ε).
  - *Sources:* 7 cited (counting the background line), 4 verified.
  - *Open questions spawned:* 5.
- **Notes on the self-report:** the curiosity jump from 4 to 5 is real but partly a reaction to results that may not survive more seeds or settings. The 4/5 split between curiosity and satisfaction feels arbitrary to about ±1.

## Reviewer

- Curiosity: 4/5. The doc says why it picked the topic (a change after four optimiser and averaging runs). It follows its own surprises: Adam's ε as the real float64 delay, StableMax failing to reproduce, and the below-chance test accuracy. The nanochat tie-in reads as slightly appended.
- Novelty: 4/5. No earlier doc covers grokking or softmax collapse; only the 11-30 attention-sinks doc touches precision at all. The paper summary is mostly restated, but the Adam-ε confound, the ⊥Grad result with no delay, the exact-zero-loss threshold analysis and the nanochat soft-cap check are new work.
- Quality: 4/5. Fact is separated from speculation (sections 1-2 vs 3 vs 4), the table is clear, and the non-reproduction of StableMax is labelled honestly as "did not reproduce in one setting". Weaknesses: single seeds on most runs, the toy uses p=59 rather than 113, and the "I haven't seen it stated" claim in (f) is unsupported. The (f) point that the true label ranks about 45th is also weakly tied to the rest.
- Source support: 4/5. I spot-checked two of the cited sources.
  - Prieto et al. (arXiv 2501.04697v2) held up. float64 delays SC compared with float32 (Fig. 2b); the StableMax definition is correct; the wrong-class gradient quote is present; the mod 113, 40/60 split, width-200 MLP setup matches.
  - Khanh (arXiv 2606.18465) held up. The 3.4× delay, 0.83/0.89 recovery and R² of 0.968/0.973 are all in the paper. The MSE range is stated as 1.7-1.9×, although the table shows 1.66× and 1.89×, so the lower bound is rounded up. This is a trivial discrepancy.
  - I did not check the Liu et al. claims, so they are unverified here. The doc flags its own limits honestly: it did not read the Liu et al. experiments and saw the ICLR poster page and Beck et al. only.
- Builds on earlier work: partly. It reuses the nanochat context and the numpy-replication approach from earlier runs, and ties back to the bf16/soft-cap setup. It does not depend on any specific earlier finding, and it opens a new topic.
- Assessment: This is a real replication attempt rather than a literature summary. Its most interesting contribution is the careful finding that "float64 delays SC" is confounded by Adam's ε, plus an honest non-reproduction of StableMax. Evidence is thin (few seeds, one task size), but the claims are hedged to match.


**Where we disagree most:** curiosity after: my 5 against the reviewer's 4. To me the toy results opened the topic up more than the doc conveys, though the reviewer is right that most runs had only one seed.
