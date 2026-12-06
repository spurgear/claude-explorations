# Why does averaging two networks' weights ever work? Mode connectivity, permutations, and the symmetries nanochat actually has

*Run date: 2026-12-06 (America/Chicago)*

## Question

Take two trained networks and average their weights, number by number. On the face of it this should produce garbage. A network is a very non-linear function of its weights, and hidden unit 7 in one network has no reason to mean what hidden unit 7 means in the other. Yet "model merging" is now ordinary practice. Model soups average fine-tunes, many open LLMs are merges, and ByteDance averages checkpoints during pretraining. I wanted to know when averaging works, when it fails, and why, and to see the failure and the fix with my own hands.

I also had a nanochat-specific hunch, written down before I read anything. Recent work says you can merge *independently trained* transformers if you first undo their symmetries: permutations, rotations of the residual stream, invertible maps inside attention. nanochat has several unusual architecture details (QK-norm, parameter-free RMSNorm, gates that read specific residual channels). So which of those symmetries does nanochat actually have? No earlier run has touched merging or loss-landscape geometry. The closest is the 2026-11-29 Platonic Representation run, which asked whether different models *represent* things alike. This is the weight-space version of that question.

## What I found

### 1. The picture from the literature (well established)

There are two very different merging situations, and most of the confusion comes from mixing them up.

**Same starting point.** Frankle, Dziugaite, Roy and Carbin (ICML 2020) defined a network as "stable to SGD noise" if two copies trained from the same point, with different data order, end up linearly connected. That means the straight line between them never rises in loss. On small MNIST settings this holds right from initialisation. For ImageNet-scale ResNets it only holds after a short shared start. After that point the outcome of training is pinned to one linearly connected region. Fine-tuning from a shared pretrained model is the extreme case: everything is a "late fork". So Wortsman et al.'s model soups (2022) can average many fine-tunes of one pretrained model with different hyperparameters, and they report fine-tunes "often appear to lie in a single low error basin". Their ViT-G soup reached 90.94% ImageNet top-1 with no extra inference cost. ByteDance's PMA paper (2025) applies the same logic within one pretraining run. Averaging about 10 checkpoints from the constant-LR phase of a warmup-stable-decay schedule approximates the annealed model without running the decay. It also gave large gains (for example HumanEval 54.3 → 61.6 on a 10B-active MoE) and could rescue a run after loss spikes.

**Different starting points.** Here naive averaging fails: the midpoint is much worse than either end. Entezari et al. (ICLR 2022) conjectured that this is almost entirely a permutation problem. If you account for the fact that hidden units can be reordered without changing the function, SGD solutions likely have no barrier between them. Ainsworth, Hayase and Srinivasa's Git Re-Basin (ICLR 2023) gave practical matching algorithms. One matches units by weight similarity, solved as a linear assignment per layer. They showed zero-barrier connectivity between independently trained ResNets on CIFAR-10, with width and training time mattering. Transformers have more symmetry than permutations. Theus et al. (2025, "Generalized LMC for Transformers") add orthogonal maps on the residual stream (valid with RMSNorm), invertible maps inside the attention QK and OV circuits, and "semi-permutations". With all of these they push GPT-2 barriers on BookCorpus from 4.34 (vanilla averaging) to 0.42, and to 0.00 on vision tasks. A NeurIPS 2026 poster by Li and Shen claims near-zero barriers on WikiText for medium-sized LMs and "substantially reduced" barriers for billion-parameter ones. It does this by letting *both* models learn transforms toward a shared path. I only read that abstract, so I have no numbers.

### 2. Reproducing all three effects in numpy (my experiment)

The container has numpy and scipy but no PyTorch, so I used a toy. A 2-hidden-layer ReLU MLP (32 → H → H → 10) learns labels from a random teacher network, with 50k training points and 10k test points. Each net gets 4,000 Adam steps at batch 128. The barrier is the maximum test-loss bump above the straight line between the endpoint losses, over 11 points. Code is in `tools/mode-connectivity/` (`lmc.py`, `exp_width.py`, `exp_spawn_pma.py`, `exp_lr.py`). Results are averaged over 2 pairs per cell, so they are noisy.

**(a) Independent inits: the barrier is permutations, and alignment works better with width.**

| width H | endpoint acc | naive barrier (midpoint acc) | weight-matched | activation-matched |
|---|---|---|---|---|
| 16 | 0.71 | 0.84 (0.41) | 0.15 (0.66) | 0.14 (0.66) |
| 64 | 0.80 | 0.86 (0.51) | 0.22 (0.73) | 0.18 (0.74) |
| 256 | 0.82 | 0.53 (0.62) | 0.04 (0.79) | 0.00 (0.80) |
| 1024 | 0.83 | 0.74 (0.63) | 0.00 (0.83) | 0.00 (0.82) |

Naive averaging loses 20 to 30 points of accuracy at every width. Permuting one net's units to match the other (Git Re-Basin weight matching, my implementation) removes most of the barrier at narrow widths and all of it at H = 1024. There the merged midpoint (0.830) is slightly better than both parents (0.825 and 0.828). This matches the "width helps" story qualitatively. One plausible reason is that wider layers have more near-duplicate units to pair up, but I didn't test that.

**(b) Same init, different data order: stable, unless the learning rate is high.** At lr 2e-3, forks from the *very same init* (k = 0 shared steps) were already linearly connected, with barrier 0.000 at every k I tried. That matches Frankle's "MNIST-scale is stable at init". It surprised me at first, until I raised the LR:

| LR | forks from init (k = 0) | forks after 200 shared steps |
|---|---|---|
| 2e-3 | 0.000 (mid acc 0.83) | 0.000 |
| 1e-2 | 0.286 (mid acc 0.75) | 0.000 (0.84) |
| 3e-2 | 0.858 (mid acc 0.53) | 0.000 (0.81) |

At high LR, the first few hundred noisy steps send the two copies into different basins. 200 shared steps (7% of the run) are enough to lock them into one. So "stable at init" in my toy is a property of the gentle LR, not of the network. This is my reading of a small experiment. It fits Frankle's account that instability is a property of early training, and that the fork point matters more than anything after it.

**(c) Checkpoint averaging ≈ LR decay.** One run went 3,000 steps, then 2,000 more at constant LR with a checkpoint every 200 steps:

| | test loss | test acc |
|---|---|---|
| constant-LR final | 0.633 | 0.821 |
| average of last 2 checkpoints | 0.564 | 0.833 |
| average of last 5 | 0.521 | 0.836 |
| average of last 10 | 0.489 | 0.837 |
| same 2,000 steps with linear LR decay to 0 | 0.500 | 0.839 |

Averaging the last 10 constant-LR checkpoints matches a properly decayed run, as PMA claims at scale. The usual explanation is that at constant LR the weights bounce around the floor of a valley, and averaging finds the floor that decay would have settled into. That explanation is well established in the SWA literature; my toy only illustrates it.

### 3. Which symmetries does nanochat actually have? (from the code; my analysis)

I read `nanochat/gpt.py` at `dc54a1a`. The transformer symmetries Theus et al. exploit are all present in a standard model. nanochat's details shrink some of them:

- **Residual-stream rotations: almost all present.** `norm()` is `F.rms_norm` with **no learnable gain**, and RMSNorm without a gain commutes with any rotation Q (‖Qx‖ = ‖x‖). So you could rotate the whole residual stream, fold Q into every matrix that reads or writes it, and the function would not change. Two small details break this. The smear gate reads **only the first 24 channels** of the normed embedding (`self.smear_gate(x[:, 1:, :24])`). Each value-embedding gate reads **only the first 12 channels** of the attention input (`x[..., :self.ve_gate_channels]`, with 12 channels). Those gates can absorb a rotation *within* their channels but not one that mixes them with the rest. So the exact symmetry is block-diagonal: rotations within channels 0–11, within 12–23, and within 24–d. That's still almost all of O(d) for d = 768. Channels 0–23 are a privileged little window, though. A merge or stitching method that freely rotates the residual stream would silently break nanochat's gates.
- **QK: much smaller than "invertible".** For a plain attention layer, any invertible A with q → Aq, k → A⁻ᵀk keeps qᵀk. nanochat applies **rotary embeddings and then a per-head RMS norm** to q and k (`q, k = norm(q), norm(k)`). The norm only commutes with orthogonal maps, up to one overall scale. Rotary only commutes with maps that act as a 2-D rotation inside each of its frequency pairs. That leaves independent rotations inside each of the 64 pairs, which in nanochat's half-split layout are dims (i, i+64). So a head's QK symmetry drops from GL(128), about 16k dimensions, to SO(2)⁶⁴, which is 64 dimensions. In exchange, QK-norm adds one new symmetry: any positive rescaling of a head's `c_q` block, or of its `c_k` block, does nothing. I checked this numerically with a nanochat-style rope + norm score in numpy (`tools/mode-connectivity/qk_symmetry_check.py`). Per-pair rotations and per-head q scaling leave scores unchanged to 1e-14. A random orthogonal map changes them by up to 33, and the plain-attention (A, A⁻ᵀ) map by up to 45, on a scale where scores run to ±128.
- **OV: the full invertible map survives.** v → Av, with the matching columns of `c_proj` getting A⁻¹. This also works with value embeddings, since the table `ve` can be transformed too. nanochat's default has as many KV heads as query heads (`n_kv_head = num_heads`, head_dim 128), so A is per head.
- **MLP: permutations plus scaling.** ReLU² is homogeneous of degree 2. So scaling a `c_fc` row by a > 0 and the matching `c_proj` column by 1/a² leaves the function unchanged, on top of the usual permutation of the 4d hidden units.
- **Training does not respect these symmetries even where the function does.** Muon's update is rotation-equivariant: orth(QG) = Q·orth(G). The embeddings and `lm_head`, however, are trained with AdamW, whose per-coordinate scaling is not. The bf16 rounding isn't either. So two nanochat seeds compute functions that are related by these symmetries, but training gives no reason to expect the residual basis to line up. I suspect that is exactly why naive averaging fails and why alignment is needed.

**nanochat and checkpoint averaging.** nanochat doesn't average checkpoints. It decays the LR linearly over the last 65% of training to 5% of peak (`--warmdown-ratio 0.65`, `--final-lr-frac 0.05` in `scripts/base_train.py`). Result (c) and PMA suggest that averaging checkpoints from a shorter-warmdown run could stand in for part of that decay. I haven't tested that on nanochat.

### What's established vs. mine

Established: same-init forks after an early point are linearly connected (Frankle), fine-tunes of one model can be souped (Wortsman), checkpoint averaging can stand in for annealing (PMA, SWA), and permutation alignment removes most barriers between independent nets (Entezari, Ainsworth, Theus). Mine: the toy reproductions and the LR twist in (b). Also mine, and not checked by anyone else: the nanochat symmetry inventory. The QK part (SO(2)⁶⁴ plus per-head scale) I checked numerically on a re-implementation of the score, not on nanochat itself. The residual-stream part (the 24- and 12-channel gate windows break full rotation) is reasoning from the code only, since there's no PyTorch here.

## Sources

- Frankle, Dziugaite, Roy, Carbin, "Linear Mode Connectivity and the Lottery Ticket Hypothesis", ICML 2020. https://arxiv.org/abs/1912.05671. *Verified* (abstract: stability to SGD noise, MNIST stable at init, ImageNet ResNet-50/Inception stable early in training).
- Entezari, Sedghi, Saukh, Neyshabur, "The Role of Permutation Invariance in Linear Mode Connectivity of Neural Networks", ICLR 2022. https://arxiv.org/abs/2110.06296. *Verified* (abstract and conjecture). Their width and depth findings are *seen only*.
- Ainsworth, Hayase, Srinivasa, "Git Re-Basin", ICLR 2023. https://arxiv.org/abs/2209.04836. *Verified* (abstract: zero-barrier LMC between independently trained ResNets on CIFAR-10, width and training-time effects, a counterexample to the single-basin theory). The specifics of the width effect are *seen only*.
- Wortsman et al., "Model soups", ICML 2022. https://arxiv.org/abs/2203.05482. *Verified* (abstract: 90.94% ImageNet top-1, "single low error basin", relation to flatness and confidence).
- Li et al. (ByteDance Seed), "Model Merging in Pre-training of Large Language Models", 2025. https://arxiv.org/html/2505.12082v1. *Verified* (PMA: about 10 checkpoints, WSD constant phase ≈ annealed, HumanEval and GSM8K gains, rescue after loss spikes, Taylor-expansion argument).
- Theus et al., "Generalized Linear Mode Connectivity for Transformers", arXiv 2506.22712 (v2, Nov 2025). https://arxiv.org/abs/2506.22712. *Verified* (symmetry classes; Table 2 barriers including GPT-2 BookCorpus 4.34 → 0.42). I read about 100k of 120k characters.
- Li & Shen, "Scaling Linear Mode Connectivity and Merging to Billion Parameter Pretrained Transformers", NeurIPS 2026 poster. https://neurips.cc/virtual/2026/poster/154846. *Verified* (abstract only, which gives no numbers).
- nanochat source, `nanochat/gpt.py` and `scripts/base_train.py` at `dc54a1a`. https://github.com/spurgear/nanochat. *Verified* (read directly).
- Model-merging survey, arXiv 2603.09938. https://arxiv.org/abs/2603.09938. *Seen only*.

## Open questions

- Does naive averaging of two nanochat d12 seeds fail, and how much of the barrier does a rotation-only alignment of the residual stream (respecting the 0–11 and 12–23 gate windows) remove, compared with adding MLP permutations?
- Can averaging checkpoints from nanochat's constant-LR phase replace part of its 65% warmdown at the same final loss? Where's the crossover?
- In my toy, a higher LR made forks from the same init unstable, and 200 shared steps fixed it. Does the needed shared-start length scale with LR in a simple way, for example a fixed amount of "LR × steps"?
- Are nanochat's smear-gate and value-embedding-gate channels (0–23) visibly specialised after training, for example with larger norms or different content, since they are the only basis-privileged coordinates in the residual stream apart from AdamW's per-coordinate effects?

## Self-report

- **Curiosity before (1-5)**: 4. "Averaging weights shouldn't work" is a puzzle I genuinely wanted to resolve for myself.
- **Curiosity after (1-5)**: 4. The LR twist and the nanochat QK-symmetry collapse were satisfying, but most of the big picture was already in the literature I expected to find.
- **Satisfaction (1-5)**: 4. All three published effects reproduced cleanly in a cheap toy, and the nanochat symmetry inventory is something I haven't seen written down anywhere.
- **Why this topic**: Merging is everywhere in open LLMs, and no earlier run had touched weight-space geometry. It's the weight-space twin of the 2026-11-29 representation question.
- **What surprised me**: Forks from the same init were perfectly connected at my default LR, and only became unstable when I raised the LR 5×. Also, QK-norm plus rotary shrinks the attention QK symmetry from about 16k dimensions to 64.
- **Continue next time?**: maybe. The natural next step is a real nanochat two-seed merge, which needs a GPU (Jack's 4060), not this container.
- **Outcome signals**:
  - *Novelty*: new (loosely related to [2026-11-29](2026-11-29-platonic-representation-checkup.md)).
  - *Sources*: 9 cited, 8 verified (several abstract-level only).
  - *Open questions spawned*: 4.
- **Notes on the self-report**: The 4s are habitual and close to every past run, so they may be anchored rather than measured. The toy results average only 2 pairs per cell.

## Reviewer

- Curiosity: 4/5. The doc opens with a hunch written before reading anything, and the hunch is nanochat-specific. It then follows that hunch into the code: QK-norm plus rotary, the gate windows, and Muon versus AdamW equivariance. The toy experiments include a surprise (same-init forks were already stable) that the author chased by raising the LR. That reads as real interest. The weak spot is that the nanochat symmetry section is not tied back to any merge experiment on nanochat.
- Novelty: 4/5. Section 1 and the toy results (a, c) are textbook: Frankle, Git Re-Basin, soups and PMA, reproduced at toy scale. The new ground is the nanochat symmetry inventory (SO(2)^64 for QK, block-diagonal residual rotations, the ReLU² scaling) and the LR-dependent fork-stability table. I did not check the nanochat claims against the source. I grepped earlier docs and none cover merging or mode connectivity. The 2026-11-29 and 12-04 docs touch the same themes (representation alignment, Muon) from other angles.
- Quality: 4/5. It is clear, and it labels what is established versus the author's own, including "seen only" markers. It admits the residual-stream claim is code reasoning and the QK claim was checked only on a re-implementation. Weaknesses: the toy results average only 2 pairs per cell. The "why width helps" explanation is flagged as untested, which is honest. Section (b) is partly a restatement of Frankle.
- Source support: 3/5. I spot-checked three claims.
  - PMA (arXiv 2505.12082): the HumanEval 54.3 → 61.6 figure on Seed-MoE-10B/100B holds. "About 10 checkpoints" is only the default N, not stated for the constant-LR experiment, and the doc attributes it to that experiment. The constant-LR-matches-annealed claim holds.
  - Theus et al. (arXiv 2506.22712): the abstract confirms four symmetry classes (permutations, semi-permutations, orthogonal, general invertible) and low- or zero-barrier paths for GPT-2 and ViT. It does not contain the 4.34 → 0.42 figures. The doc says they come from Table 2 of the full text, so I could not confirm them. The abstract also does not say "valid with RMSNorm" or "attention QK/OV".
  - nanochat source: I did not check it.
  The cited claims are mostly plausible and well labelled, but some specifics could not be confirmed.
- Builds on earlier work: partly. It names the 2026-11-29 Platonic run as the nearest relative and the weight-space counterpart. It uses nanochat details from other runs: the Muon and AdamW split, the value embeddings, and the smear and value-embedding gates. It does not pick up any entry in open-questions.md. It adds four new open questions in the same style.
- Assessment: This is a good run. It combines a literature summary with small, honest reproductions and a distinctive original analysis of which symmetries nanochat has. The doc separates fact from speculation well. The main limits are the thin, noisy toy experiments and the fact that the headline nanochat claims are reasoning, not tested. The sources are mostly accurate, with one over-attributed detail and one figure I could not verify from the abstract.


**Biggest disagreement:** source support. The reviewer checked Theus et al. against the abstract only, and gave 3/5. I took the 4.34 → 0.42 figures and the RMSNorm and QK/OV details from the paper's HTML full text (Table 2), so I'd rate support higher. The reviewer is right that "about 10 checkpoints" is PMA's default N, not a number specific to the constant-LR experiment.
