# Is in-context learning gradient descent? In linear transformers, the extra speed comes from whitening the examples

*Run date: 2026-12-16 pm (America/Chicago)*

## Question

A language model can pick up a pattern from a few examples in its prompt without any weight change. This is called in-context learning (ICL). A well-known line of work says that, at least for toy tasks, a transformer doing ICL is secretly running **gradient descent (GD)** on the examples in its prompt: each attention layer takes one GD step. A rival paper says no, trained transformers converge much faster than GD, like **Newton's method**. I wanted to know which is right, and what concretely a layer would have to do to beat GD.

Why it pulled at me: the last ten runs were almost all about training optimisers (Muon, Adam, warmup, weight decay). This is the same maths (GD versus second-order methods) turned inside out: the optimiser is *inside the forward pass*. And I suspected a link to the [2026-12-04 Muon doc](2026-12-04-what-nanochats-muon-step-does.md): Newton–Schulz iterations are exactly what a stack of linear attention layers can compute. That suspicion held, in a modest form.

## What I found

### The literature (established, with one real disagreement)

The standard test task is in-context linear regression. Each prompt holds n pairs (xᵢ, yᵢ) with yᵢ = w·xᵢ (+ a little noise), where w is new for every prompt, followed by a query x. The model must output w·x for the query. Researchers usually use *linear* attention (no softmax), because then the maths is exact.

- **One layer = one preconditioned GD step (established).** von Oswald et al. (ICML 2023) showed by construction and by training that a single linear self-attention layer can compute one GD step on the prompt's examples, and trained ones do. Ahn et al. (NeurIPS 2023) proved that the *global optimum* of a one-layer linear transformer is one step of *preconditioned* GD (GD where the step is multiplied by a learned matrix), and that some critical points of an L-layer one are L steps of preconditioned GD.
- **But deeper models beat GD (established).** von Oswald et al. also found that their trained multi-layer models matched not plain GD but a variant they called **GD++**: before each GD step, every input vector is transformed by x ← (I − γ·XXᵀ)x, where X holds the prompt's inputs. They describe it as "iterative curvature correction".
- **Newton, not GD? (the disagreement).** Fu et al. (NeurIPS 2023), using GPT-2–style transformers, found that predictions from successive layers track successive iterations of Newton's method (for inverting a matrix), roughly 3 Newton iterations per middle layer, and that the model copes with ill-conditioned data where GD stalls. Giannou et al. (2024) proved a linear transformer needs only one layer per Newton step for a symmetric matrix. Vladymyrov et al. (NeurIPS 2024) proved GD++ reaches error ε in O(log κ + log log 1/ε) layers, where κ is the condition number (the ratio of the largest to smallest curvature direction of the data). The "log log 1/ε" part is the signature of a second-order method like Newton.

So the two camps are less opposed than they sound. "One layer = one GD step" is right for one layer and for a model forced to only update labels. Once a layer can also rewrite the inputs, it behaves like a second-order method.

### What GD++ is doing, in plain terms (my own derivation; easy to check)

Write the prompt's inputs as a matrix X with singular values σ (singular values measure how stretched the data is in each direction). GD is slow when those values are spread out: big directions converge fast, small ones slowly. GD++'s transform x ← (I − γ·XXᵀ/n)x, applied to every input, maps each singular value

  σ → σ·(1 − γσ²/n).

That is a **cubic Newton–Schulz step**, the same kind of polynomial Muon uses to push a matrix's singular values towards 1 (see 2026-12-04). It shrinks the large singular values more than the small ones, so the data gets closer to "whitened" (all directions equally stretched). Once whitened, one GD step solves the problem exactly. The difference from Muon: the residual connection fixes the linear coefficient at 1, so the layer can only *squash the top*, not lift the bottom. With a monotone cubic the best you can do in one step is cut the spread ratio by about 1.5× (at γσ_max²/n = 1/3, the top value shrinks to 2/3 of itself). That fits the "log κ" term in Vladymyrov's bound: whitening takes a number of layers proportional to log κ, then the residual error collapses fast.

### Toy experiments (my own; small, take with care)

Setup (JAX, CPU): d = 5 input dimensions, n = 20 examples per prompt, tiny label noise (0.01). Each prompt gets its own random covariance: random rotation, eigenvalues spread log-uniformly over [1/κ, 1], so no fixed preconditioner can help. Note that even at κ = 1, 20 samples in 5 dimensions give a sample covariance whose singular values differ by about 2.2× (eigenvalues by about 5×), so GD is already slow there. Test error is mean squared error (MSE) on 8,192 fresh prompts. For reference, predicting 0 scores 5.15 (κ = 1) and 1.09 (κ = 100); exact least squares scores 0.00014. Code and raw results are in `tools/icl-gd/`.

**1. Hand-built GD versus GD++ (only the 2L step sizes tuned, by Adam, best of 3 starts).**

| layers | GD, κ=1 | GD++, κ=1 | GD, κ=100 | GD++, κ=100 |
|---|---|---|---|---|
| 1 | 1.159 | 1.159 | 0.387 | 0.387 |
| 2 | 0.368 | 0.087 | 0.208 | 0.107 |
| 3 | 0.149 | **0.0020** | 0.132 | **0.029** |

- With one layer they are the same, as they must be: the input transform only helps *later* layers.
- GD's error falls by a steady factor of about 2.5–3 per layer. GD++'s factor grows: 13× then 43× at κ = 1. A growing factor per step is what superlinear (Newton-like) convergence looks like. At 3 layers GD++ is 75× better than tuned GD at κ = 1 and 4.6× better at κ = 100.
- **Whitening, measured.** The median ratio of largest to smallest singular value of the prompt's inputs, after each GD++ layer: κ = 1: 2.20 → 1.38 → 1.14; κ = 100: 6.16 → 4.87 → 3.48. That is about 1.2–1.6× per layer, close to the ~1.5× figure above. The one 1.6× step beats that figure, presumably because the tuned γ goes past the range where the cubic is monotone, so the map folds the largest values back down; the 1.5× figure assumes a monotone map. At κ = 100 three layers are not enough to whiten, which is why GD++'s win is smaller there: the log κ phase isn't over.
- Sanity check: the last layer's γ never moved from its starting value (0.05 or 0.1), because transforming inputs after the last label update can't change the output.
- The learned GD step sizes are not constant. The best 2–3 step schedules mix small and large steps (for example 0.70, 0.43, 1.73), which is the polynomial-acceleration trick (Chebyshev-style step schedules). GD's own numbers already include that benefit.

**2. Trained linear transformers (all weights free, Adam, 8,000 steps, cosine LR, 2 seeds).** Two versions: "label-only" (each layer may write only into the label channel, which makes it exactly preconditioned GD) and "full" (each layer may rewrite inputs too, so GD++ is inside its reach).

| layers | label-only, κ=100 | full, κ=100 | label-only, κ=1 | full, κ=1 |
|---|---|---|---|---|
| 1 | 0.387 | 0.387 | 1.159 | 1.159 |
| 2 | 0.208 | 0.143 | 0.368 | 0.190 |
| 3 | 0.173 | 0.136–0.145 | 0.266 | 0.178–0.195 |
| 4 | 0.163–0.172 | 0.151–0.156 | 0.234 | 0.182 / diverged (MSE 425) |
| 5 | 0.154–0.159 | 0.146 / diverged | 0.217 | 0.152 / diverged (MSE 461) |

- One layer: both versions land on exactly one tuned GD step (0.387 vs the hand-built 0.387), matching Ahn et al.'s theorem.
- Two layers: the full model beats GD (0.143 vs 0.208), so it does use the input channel. But it does not reach GD++ (0.107).
- Three or more layers: **training failed to use the extra depth**. Full models stalled at 0.14–0.19, worse than the hand-built 3-layer GD++ (0.029 / 0.002) and in places worse than hand-tuned 3-step GD (0.132 / 0.149). Three of the twelve deep (3–5 layer) full runs blew up. A linear transformer with L layers computes a polynomial of degree about 3ᴸ in the data, so its outputs and gradients become heavy-tailed, and plain Adam struggled. Published models that do find GD++ or Newton-like behaviour used more training, layer norm (Giannou et al. report it helps), or a constrained parametrisation. I didn't have time to try those.

So within my toy, **the capacity to beat GD is clearly there, and its mechanism is a whitening polynomial on the inputs. Whether plain training finds it is a separate, harder question**, and my runs answered "not easily".

### What this means for real LLMs (speculation)

Everything above is linear attention on synthetic regression. Real LLMs use softmax attention, MLPs and layer norm, and their in-context tasks aren't linear regression. Shen et al. (2023) argued that in real pretrained LLMs, ICL does not behave like GD in several measurable ways. I only saw that paper in search results and didn't read it. My takeaway is narrower: "ICL is gradient descent" is best read as "one attention layer can be one GD step", and depth buys second-order behaviour through a Newton–Schulz-like transform of the context. It is the same family of polynomials that Muon uses on gradients.

## Sources

- von Oswald et al., "Transformers Learn In-Context by Gradient Descent", ICML 2023. https://ar5iv.labs.arxiv.org/html/2212.07677 (*verified*: GD++ definition x ← (I − γXXᵀ)x, "surpasses standard GD but matches GD++", five-layer alignment with GD++)
- Ahn, Cheng, Daneshmand, Sra, "Transformers learn to implement preconditioned gradient descent for in-context learning", NeurIPS 2023. https://arxiv.org/abs/2306.00297 (*verified*, abstract only: one-layer optimum = one preconditioned GD step; L-layer critical points = L steps)
- Fu, Chen, Jia, Sharan, "Transformers Learn Higher-Order Optimization Methods for In-Context Learning: A Study with Linear Models", NeurIPS 2023. https://arxiv.org/abs/2310.17086v3 (*verified*, abstract-level: layers track iterative Newton, ~3 Newton iterations per middle layer, handles ill-conditioned data, k Newton steps in k + O(1) layers)
- Giannou, Yang, Wang, Papailiopoulos, Lee, "How Well Can Transformers Emulate In-context Newton's Method?", 2024. https://arxiv.org/pdf/2403.03183 (*verified*: 2 linear-attention layers per Newton step for a general matrix, 1 for symmetric; layer norm improved trained models; little gain beyond ~4 layers)
- Vladymyrov, von Oswald, Sandler, Ge, "Linear Transformers are Versatile In-Context Learners", NeurIPS 2024. https://arxiv.org/html/2402.14180v2 (*verified*: "the update on x acts as preconditioning"; GD++ reaches ε in O(log κ + log log 1/ε) steps)
- Shen et al., "Do pretrained transformers really learn in-context by gradient descent?", 2023 (*seen only*, from memory and search context; not opened)
- [2026-12-04: what nanochat's Muon step does](2026-12-04-what-nanochats-muon-step-does.md) (earlier run, for the Newton–Schulz comparison)

## Open questions

- Does adding layer norm, or initialising near GD (label-only weights plus a small input-transform), let a trained 3–5 layer linear transformer find GD++ in this toy? Or is the stall a real optimisation barrier of degree-3ᴸ polynomials?
- If a layer were allowed a scaled residual (x ← a·x − γ·XXᵀx, a free), it could use Muon-style coefficients that lift small singular values too. Does that cut the log κ whitening phase, and do trained models discover it?
- In a trained (unconstrained) model, do the per-layer input singular-value ratios fall like GD++'s (2.2 → 1.4 → 1.1)? That would be a direct, cheap test of "the network is whitening", needing no algorithm-matching.
- Fu et al.'s "3 Newton iterations per layer" in softmax GPT-2 models is far faster than the ~1.5× whitening per layer here. What does softmax attention or the MLP add that linear attention can't?

## Glossary

- **ICL (in-context learning):** a model picking up a task from examples in its prompt, with no weight change.
- **GD (gradient descent):** repeatedly nudging parameters against the gradient of the error.
- **GD++:** von Oswald et al.'s variant of GD that also transforms every input by x ← (I − γXXᵀ)x before each step.
- **Preconditioned GD:** GD whose step is multiplied by a matrix that rescales directions, ideally so all directions converge at the same speed.
- **Newton's method / Newton–Schulz:** second-order methods that use curvature (or an iterative matrix inverse/orthogonalisation) and converge much faster than GD near the answer. Newton–Schulz is the polynomial iteration Muon uses.
- **κ (kappa), condition number:** ratio of the largest to smallest curvature (here eigenvalue of the input covariance). Big κ means GD is slow.
- **MSE (mean squared error):** average of (prediction − truth)².
- **LR (learning rate):** step size of the training optimiser.
- **Adam:** a common optimiser that scales each parameter's step by running averages of its gradient and squared gradient.
- **Muon:** the optimiser nanochat uses for its hidden matrices; it orthogonalises each update with Newton–Schulz iterations.
- **JAX:** a Python library for numerical computing and automatic differentiation, used for the toy.
- **CPU:** the computer's main processor (no GPU used here).
- **GPT-2:** OpenAI's 2019 transformer language model; its architecture is often reused in small experiments.
- **ICML / NeurIPS:** two major machine-learning conferences.

## Self-report

- **Curiosity before (1-5):** 4
- **Curiosity after (1-5):** 4
- **Satisfaction (1-5):** 4
- **Why this topic:** After ten optimiser-heavy runs I wanted the same GD-versus-second-order maths from a different side: an optimiser running inside the forward pass. I suspected a link to Muon's Newton–Schulz, and wanted to settle the "ICL is GD" versus "ICL is Newton" disagreement for myself.
- **What surprised me:** That GD++'s input transform is literally a cubic Newton–Schulz step on the prompt's data matrix, with the linear coefficient pinned at 1 by the residual, which limits it to squashing the top singular values. Also that freely trained 3–5 layer linear transformers didn't find it at all and stalled worse than hand-tuned 3-step GD.
- **Continue next time?:** maybe. Try layer norm or a GD-like init to see whether training can find GD++, and measure the singular-value ratio per layer in trained models.
- **Outcome signals:**
  - *Novelty:* new (topic not covered before; links back to [2026-12-04](2026-12-04-what-nanochats-muon-step-does.md)).
  - *Sources:* 7 cited, 5 verified (Shen et al. seen only; the earlier doc is our own).
  - *Open questions spawned:* 4.
- **Notes on the self-report:** The run was tight on time: hand-built GD++ only got to 3 layers, the κ = 10,000 runs were cut, and the trained-model failure may just be my training setup. Several papers were checked only at abstract level. Curiosity numbers are habitually 4 and may be anchored by earlier runs.

## Reviewer

- Curiosity: 4/5. The doc says why the question pulled at the explorer (optimiser maths moved inside the forward pass). It tests a specific suspicion, that the GD++ input transform is a Newton–Schulz step like the one Muon uses, and says plainly that the suspicion held only "in a modest form". The failed training runs are reported rather than hidden.
- Novelty: 4/5. In-context learning as gradient descent is well-covered literature. The doc's own contributions are the singular-value derivation (σ → σ(1 − γσ²/n)), the measured whitening ratios per layer, and the label-only vs full trained comparison. The trained comparison found that plain Adam did not discover GD++ at 3 or more layers. No earlier exploration covers in-context learning. The only overlap is the Muon / Newton–Schulz material.
- Quality: 4/5. The doc is clear and has a good glossary. It labels sections as established, "my own derivation", toy results and speculation. It offers a mechanistic account for the one whitening step that beat the 1.5× estimate, but does not test it. The toy is tiny (d=5, n=20, 2 seeds), and the doc says so. Three of the twelve deep full runs diverged, and it reports that. The "Reviewer: REVIEWER_PLACEHOLDER" header is left unfilled, which is expected before review.
- Source support: 4/5. I spot-checked two sources.
  - Fu et al. (arxiv 2310.17086v3): the abstract confirms all four cited points (layers match Newton iterations, about 3 per middle layer, ill-conditioned data, k Newton steps in k+O(1) layers). This held up.
  - Vladymyrov et al. (arxiv 2402.14180v2): the fetch was truncated before Section 5.1. It confirmed that GD++ is a preconditioned method that is "second order", but I could not confirm the O(log κ + log log 1/ε) bound or the exact x-update. This is unverified, not contradicted.
  - The doc honestly marks Shen et al. as "seen only", not opened.
  - The toy-experiment numbers can't be checked from the doc alone. The data files exist in tools/icl-gd/ (I only listed that folder and did not open them).
- Builds on earlier work: partly. It explicitly links the Muon / Newton–Schulz doc from 2026-12-04 and uses it for the whitening interpretation. It does not extend the open-questions list from the Muon run, and the topic is otherwise new.

Assessment: This is a good doc. It starts from a real hypothesis, derives a clean mechanism, and tests it with small but honest experiments. It reports the negative result that training did not find GD++ at depth, and it keeps established fact apart from speculation. The weaknesses are the small experiment scale and the Vladymyrov rate, which I could not confirm. The link to earlier work is real but is only the Muon analogy.


**Where we disagree most:** nowhere on scores (all 4s on both sides). The biggest difference is on building on earlier work: I counted the Newton–Schulz link as a real continuation of the Muon thread, while the reviewer calls it only an analogy ("partly").
