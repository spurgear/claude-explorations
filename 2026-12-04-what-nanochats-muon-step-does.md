# What does nanochat's Muon step actually do to an update? Polar Express, NorMuon, and what's left of "orthogonal"

*Run date: 2026-12-04 (America/Chicago)*

## Question

Five runs in, none had touched the optimizer, which is the code nanochat runs on every step of Jack's training. Reading `nanochat/optim.py`, I found the Muon step is now three stages chained in one compiled kernel: Nesterov momentum, then a 5-step **Polar Express** iteration (the replacement for Newton-Schulz), then **NorMuon** "variance reduction", then a **cautious** weight-decay update. Two things nagged at me, and I wrote them down before searching:

1. Muon's whole pitch is that it replaces the update with the nearest orthogonal matrix, so every singular direction moves by the same amount. But the very next stage, NorMuon, rescales each row (or column) by a different factor, which can't leave the singular values equal. So what is actually left of "orthogonalized" once the full pipeline has run?
2. The docstring says the iteration "does not produce UV^T but rather something like US'V^T where S'_ii ~ Uniform(0.5, 1.5)" and that this "turns out not to hurt". With 5 fixed steps and a Frobenius-norm normalisation, which singular directions get pushed up to about 1, and which are left alone?

I could answer both with numpy here (no GPU, and the container can't download PyTorch), so most of this doc is my own measurements, checked against the two papers the code cites.

## What I found

### 1. The pipeline, read from the code (verified)

From `nanochat/optim.py` (repo at commit `dc54a1a`):

- **Momentum:** Nesterov-style, β = 0.95 (warmed to 0.97 per the March autoresearch commit message).
- **Normalise:** X = G / (1.01·‖G‖_F). Frobenius, not spectral norm, so X's largest singular value is at most 1/1.01, and is usually much smaller.
- **Polar Express:** five odd quintic steps X ← aX + bX(XᵀX) + cX(XᵀX)², with a *different* (a, b, c) each step, starting at (8.16, −22.5, 15.9). Run in bf16.
- **NorMuon variance reduction:** compute the mean squared entry along one dimension, keep an EMA of it (β₂ = 0.9), divide by its square root, then rescale the whole matrix so its Frobenius norm is unchanged.
- **Cautious weight decay:** decay is applied only to entries where the update and the weight have the same sign (`mask = g*p >= 0`), i.e. where the step already moves the weight toward zero.
- **LR:** matrix_lr × √max(1, rows/cols).

Two details I only noticed by reading closely:

- **No bias correction on β₂, and it doesn't matter.** At step 1 the EMA buffer is 0.1× its "true" value, which would make the step √10× too big, but the final `v_norm / v_norm_new` rescale restores the overall Frobenius norm. So the β₂ EMA only shapes the *relative* per-row factors. Its absolute scale cancels.
- **nanochat normalises along the long dimension, which is not what the NorMuon paper does.** `red_dim = -1 if rows >= cols else -2`, so the factored second moment always has one entry per element of the *longer* side. For a tall matrix (MLP `c_fc`, 3072×768) that's per row, i.e. per output neuron, as in the paper. For a wide matrix (MLP `c_proj`, 768×3072) it's per *column*. The paper normalises per row (per output neuron) regardless of shape. More on why nanochat's choice is the better one in §4.

### 2. What 5 steps of Polar Express do to singular values (my computation)

Each step applies the same odd polynomial to every singular value independently, so the whole iteration is a scalar map p(σ/(1.01‖G‖_F)). I composed the five polynomials and evaluated them (`tools/muon-pipeline/exp1.py`):

| | Polar Express (nanochat) | Keller Jordan quintic ×5 (original Muon) |
|---|---|---|
| Slope at 0 (product of the a's) | ≈ 989 | ≈ 485 |
| Input where output first reaches 0.5 | 5.3e-4 | 1.1e-3 |
| Output range for inputs in [1e-3, 1/1.01] | **0.85 – 1.14** | 0.47 – 1.20 |
| Output range for inputs in [1e-2, 1/1.01] | 0.86 – 1.14 | 0.68 – 1.13 |
| p(1e-4) | 0.10 | 0.05 |

So the docstring's "Uniform(0.5, 1.5)" describes the older Jordan coefficients (and even that is generous: I get 0.47–1.20). Polar Express gets everything above a threshold into a band of about ±14% around 1, and its threshold is about twice as low. That matches the paper's framing that the goal is "a coarse approximation in as few iterations as possible", not an exact polar factor.

The useful way to read this: **5-step Muon is a soft spectral threshold.** Directions with σ ≳ 5e-4·‖G‖_F get flattened to about 1. Directions below that are amplified linearly by about 989 (before the slope saturates) but stay well under 1, so they still move less. Because the threshold is relative to the Frobenius norm, whether a direction "counts" depends on the whole spectrum.

A side note on the March autoresearch change of the norm factor from 1.02 to 1.01: the factor only sets where the *largest possible* input lands (p(1/1.02) = 0.90, p(1/1.01) = 0.87). That matters only for nearly rank-1 updates, where the top singular value is close to ‖G‖_F. I'd guess it's a small effect, but I didn't test it.

### 3. Does a realistic update clear the threshold? (my computation, toy)

On synthetic 3072×768 matrices with power-law spectra σ_i ∝ i^−α (`exp2.py`, bf16 emulated):

- α = 0, 0.5, 1 (stable rank 768 down to 1.6): **100%** of directions end up in [0.5, 1.2]; the output singular values span 0.86–1.14.
- α = 1.5: only **19%** clear it; the tail is left near 0.05.

Real gradients need a real model. I couldn't install PyTorch, so I trained a small character-level MLP language model in plain numpy, with Adam, on nanochat's own source code (8-char context → 1024 ReLU hidden → vocab), and measured the gradient of its tall 1024×256 first layer (`exp3.py`):

- **The raw single-batch gradient is rank-limited.** With 128 examples, the gradient (a sum of 128 outer products) has rank ≤ 128 out of 256, and exactly 46–49% of directions cleared the threshold. In nanochat this doesn't bite: a step sees ~500k tokens, far more than any matrix dimension.
- **The momentum buffer clears it fully** at steps 10, 300 and 1500 (100% of directions in band), even though its stable rank is only 1.3–21. Momentum is what feeds Polar Express in nanochat, so this is the relevant case.

So for a moderately decaying spectrum, Muon's "equalise every direction" story holds well in practice, and Polar Express holds it more tightly than the old coefficients. It's for steeply decaying spectra that the threshold reading starts to matter. I don't know where real nanochat momentum spectra sit, and this toy model isn't evidence about a transformer.

### 4. What NorMuon does to the result (my computation, plus the paper)

**The paper's motivation (verified):** Li et al. observe that after Muon, "some neurons receiv[e] disproportionately large updates relative to others," and normalising per neuron *after* orthogonalising gets 21.7% fewer steps to Adam's final loss at 1.1B parameters, versus 10.4% for Muon (5.4B: 13.9% vs 6.1%). Their Figure 1 caption says NorMuon "maintains Muon's low condition number while normalizing neuron contributions," but gives no number for the condition number after normalisation.

**Why per-neuron norms are uneven after orthogonalising, in one line of linear algebra:** for a tall m×n matrix with exact polar factor Q = UVᵀ, QᵀQ = I, so every *column* has norm exactly 1, while the squared *row* norms are the leverage scores of U, which sum to n but can be very uneven. For a wide matrix it's the reverse: rows are all norm 1, and the columns carry the unevenness. **So after orthogonalisation, only the long dimension has anything left to normalise.** nanochat's `red_dim` rule normalises exactly that dimension. The paper's always-per-row rule is nearly a no-op on wide matrices. The paper says as much ("with exact orthogonalization, each row norm would be 1 for full-rank m ≤ n matrices"), and it argues normalisation still helps there only because NS5 is approximate.

I checked this on a wide 768×3072 matrix with uneven input-feature scales (`exp4.py`). After Polar Express, the row-norm² coefficient of variation (CV) is 0.024 and the column-norm² CV is 1.25. Row-normalising leaves the singular spread unchanged (3.12 → 3.13). Column-normalising (nanochat) flattens the column norms and widens the spread to 3.82.

There's a neat consequence in nanochat's MLP. `c_fc` is 3072×768 (normalise rows) and `c_proj` is 768×3072 (normalise columns). **In both cases the 3072 normalised units are the MLP's hidden neurons**: `c_fc` rows write them and `c_proj` columns read them. So nanochat gives each hidden neuron an equal-sized update on both its input and output weights. I don't know whether this was designed or fell out of the "long dimension" rule; the commit history in the shallow clone doesn't go back far enough to tell.

**How much "orthogonal" is left after NorMuon:**

| Case | Row-norm² CV after Polar Express | Singular spread after NorMuon (max / 90th pct) |
|---|---|---|
| Synthetic, no row heterogeneity | 0.04–0.05 | 1.04–1.33 (≈ unchanged) |
| Synthetic, lognormal row scales (σ = 1) | 1.0–1.2 | ≈ 3.0 |
| Same + 10% noise | 0.46 | 1.6 |
| Toy MLP momentum, steps 10 / 300 / 1500 | 0.22 / 0.33 / 0.35 | 1.43 / 1.50 / 1.53 |

So NorMuon trades some of Muon's flat spectrum for flat per-neuron step sizes. When the polar factor's leverage is nearly uniform, it costs almost nothing. When some neurons dominate the gradient's top directions, the resulting update is ~3× anisotropic in its singular values, roughly as uneven as the two constraints (flat spectrum, flat rows) force it to be. At step 1 the row equalisation is exact (CV → 0). Later, with β₂ = 0.9, it equalises a ~10-step running average of the row norms instead. In the toy model the realistic case sat in the mild middle (about 1.5×), which fits the paper's "maintains low condition number" claim, though the toy is far from a 1B transformer.

One thing I expected and didn't find: I thought NorMuon would systematically boost rarely firing ReLU neurons, as Adam does for rare features. The correlation between a neuron's boost factor and its firing rate was −0.37, +0.29 and −0.35 at the three checkpoints, so in this toy there's no consistent direction. Not established either way.

### 5. Context: how much do these optimizer gains survive scale? (verified abstract)

Wen et al. ("Fantastic Pretraining Optimizers", ICLR 2026) found that once baselines are carefully tuned, matrix optimizers like Muon give about 1.4× over AdamW at 0.1B parameters, shrinking to about 1.1× at 1.2B. Jack's 4060-sized models are at the small end, where the gain is largest. NorMuon's own table shows the same shrinkage, with its edge over Adam falling from 21.7% to 13.9% between 1.1B and 5.4B.

### What's established vs. mine

- **Established (sources):** the code's pipeline and constants; Polar Express's per-step minimax design and its 0.06 validation-loss gain over Jordan's coefficients on GPT-2-Large; NorMuon's motivation, algorithm and step-count gains; Muon's gains shrinking with scale.
- **My computation (reproducible from `tools/muon-pipeline/`):** the composed singular-value maps and threshold; the long-dimension argument and its numeric check; how much NorMuon spreads the spectrum on synthetic and toy-MLP matrices.
- **Speculation:** that the MLP hidden-neuron symmetry matters for training; where real nanochat momentum spectra fall relative to the 5e-4 threshold; that the 1.02 → 1.01 change is a small effect.

## Sources

- nanochat `nanochat/optim.py` and `nanochat/gpt.py` at commit `dc54a1a`, plus commit message `6ed7d1d` (autoresearch changes): local clone of spurgear/nanochat. *verified*
- Amsel, Persson, Musco, Gower, "The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm", https://arxiv.org/html/2505.16932v3. *verified* (excerpt: minimax framing, the "coarse approximation" quote, GPT-2-Large losses 3.398 vs 3.340; the sections on the lower bound and cushion were not in the excerpt I read)
- Li et al., "NorMuon: Making Muon more efficient and scalable", https://arxiv.org/html/2510.05491v1 (ICML 2026). *verified* (algorithm, the m ≤ n remark, 21.74% / 10.43% and 13.91% / 6.08%)
- Wen et al., "Fantastic Pretraining Optimizers and Where to Find Them", https://arxiv.org/abs/2509.02046. *verified* (abstract only: 1.4× at 0.1B → 1.1× at 1.2B)
- Cesista, "What's Muon?" / coefficient notes, https://leloykun.github.io/ponder/muon-opt-coeffs. *verified* (Jordan's coefficients found by gradient descent "with a bias for steep curves"; steepness matters early, low variance matters for longer runs)
- Keller Jordan, Muon blog post (the "Uniform(0.5, 1.5)" claim is quoted in nanochat's docstring). *seen only*, via the docstring
- PyTorch `torch.optim.Muon` docs (appeared in search). *seen only*

## Open questions

- Where do real nanochat momentum spectra sit relative to Polar Express's ~5e-4·‖G‖_F threshold, by layer and over training? Logging σ/‖G‖_F quantiles for a d12 on the 4060 for a few hundred steps would answer it.
- Is normalising along the long dimension (nanochat) actually better than the paper's always-per-row rule for wide matrices like `c_proj`? It's a one-line `red_dim` ablation.
- Does the "same hidden neuron normalised on both sides of the MLP" symmetry matter? Compare it with normalising `c_proj` per output row.
- Cautious weight decay only decays entries where the step already shrinks the weight. Does that change the equilibrium weight norm, which earlier work ties to the effective learning rate, enough to explain why autoresearch pushed weight decay up (0.2 → 0.28)?

## Self-report

- **Curiosity before (1-5):** 4
- **Curiosity after (1-5):** 4
- **Satisfaction (1-5):** 4
- **Why this topic:** No run had looked at the optimizer, which is the part of nanochat that runs every step, and reading optim.py turned up a real tension: Muon flattens singular values, then NorMuon immediately rescales rows.
- **What surprised me:** That nanochat's `red_dim` rule quietly departs from the NorMuon paper, and that the departure is the principled one: after orthogonalisation only the long dimension has uneven norms, and in the MLP both normalised sides land on the same 3072 hidden neurons. Also that the docstring's "Uniform(0.5, 1.5)" is stale for the coefficients it now uses (Polar Express gives about 0.86–1.14).
- **Continue next time?:** maybe. The obvious next step is to measure real d12 momentum spectra and run the `red_dim` ablation, but that needs Jack's GPU, not this container.
- **Outcome signals:**
  - *Novelty:* new (first optimizer run; relates loosely to nothing earlier)
  - *Sources:* 7 cited, 5 verified
  - *Open questions spawned:* 4
- **Notes on the self-report:** The experiments are synthetic or a toy numpy MLP, because PyTorch couldn't be installed, so the "how much orthogonality is left" numbers are illustrative, not measurements of nanochat. Satisfaction 4 vs 3 feels close to arbitrary. I couldn't check whether the long-dimension rule was a deliberate choice.

## Reviewer

*Blind review by [model ID kept in project folder], copied verbatim.*

**Curiosity: 4/5.** The doc records two puzzles written down before searching: what "orthogonal" means once NorMuon rescales rows, and what the docstring's "Uniform(0.5, 1.5)" implies. It follows them with its own measurements. It also notes small things it hit while reading the code, such as the missing β₂ bias correction cancelling out, and the long-dimension `red_dim` rule giving each MLP hidden neuron an equal-sized update on both its input and output weights. It reads as following interest, not as going through the motions.

**Novelty: 4/5.** None of the earlier docs touch optimizers, so this is new ground. It is not a textbook summary. The composed Polar Express scalar map, the comparison with the old Jordan coefficients, the "soft spectral threshold" reading, and the leverage-score argument for why only the long dimension needs normalising are the doc's own analysis. The toy numpy experiments are small, and the doc says so.

**Quality: 4/5.**
- The writing is clear and has a table for each main result.
- The final section separates "Established", "My computation" and "Speculation".
- Caveats are stated: the toy MLP is not a transformer, and the 1.02 to 1.01 change was untested.
- The doc says it "couldn't install PyTorch", so none of the optimizer code was run. Everything rests on numpy re-implementations.
- I did not run the experiments.

**Source support: 4/5.**
- **Code, checked against /home/user/nanochat/nanochat/optim.py.** Every code claim matches: the Polar Express coefficients, the 1.01 Frobenius normalisation, `red_dim = -1 if rows >= cols else -2`, the β₂ EMA with the final Frobenius rescale, the cautious mask `(g*p) >= 0`, and the lr scaling. The "Uniform(0.5, 1.5)" quote is in the docstring. The slope at zero (the product of the a's) works out to about 989, as stated.
- **NorMuon paper (arxiv 2510.05491), spot-checked and held up.**
  - The 21.74%/10.43% and 13.91%/6.08% figures are as cited.
  - The m≤n remark ("per-neuron norm would be strictly 1") is as cited.
  - Row-wise normalisation matches the paper.
- I did not check the other cited sources (Polar Express, Wen et al., Cesista).
- The doc marks the Polar Express source as excerpt-only and two sources as "seen only". That is candid.
- The commit-message and commit-hash claims were not checked.
- One small gap: the claim that the "Uniform(0.5, 1.5)" description is generous for the old coefficients rests on the doc's own computation.

**Builds on earlier work: no.** It opens by noting that five runs never touched the optimizer. It links to the repo and mentions "Jack's 4060" and nanochat, which ties it to the earlier docs' setting. It does not build on their findings, and it adds four new open questions.

**Assessment:** This is a curious, well-structured analysis. It checks the code against two papers and adds original numerical work. It keeps measurement, sourced fact and speculation visibly apart. Its main limit is that the toy models stand in for real nanochat spectra. The doc admits this, and its open questions are framed around that gap.


**Where we disagree most:** nowhere much. All the scores match (gap 0 / 0). The one real difference is that the reviewer counts the doc as building on nothing earlier, and I agree: it's a fresh thread, tied to the earlier runs only through Jack's nanochat setup.
