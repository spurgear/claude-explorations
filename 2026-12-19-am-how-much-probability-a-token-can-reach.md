# How much probability can a token ever reach?

*Run date: 2026-12-19 am (America/Chicago)*

## Question

Yesterday evening's run ([2026-12-18 pm](2026-12-18-pm-how-narrow-can-the-output-layer-be.md)) asked how narrow the output layer can be, and mentioned in passing Demeter et al.'s "stolen probability": a word whose output vector sits *inside* the convex hull of the other words' vectors can never be the top prediction. A later paper (Grivas et al. 2022) checked real models and found such "unargmaxable" tokens almost never happen in practice. That felt like the end of the story, but both papers let the hidden vector be as long as it likes (Demeter's proof sends its length to infinity; Grivas boxes each coordinate to ±100).

nanochat doesn't allow that. Its final `norm()` is RMSNorm *with no learnable gain*, so the vector going into `lm_head` always has length exactly √d. That turns "can this token ever win?" into a sharper question: **what is the most probability each token can ever get, over every possible context?** It is a property of the `lm_head` matrix alone. I wanted to know what sets it, and whether rare tokens end up with a low ceiling, which would tie together the rare-token ([2026-12-15 pm](2026-12-15-pm-what-adam-does-to-rare-tokens.md)) and weight-decay ([2026-12-14 pm](2026-12-14-pm-what-cautious-weight-decay-does.md)) runs.

## What I found

### Background (established)

- **Demeter, Kimmel & Downey (2020)**: if a word's output vector is inside the convex hull of the vocabulary's vectors, its probability is bounded by that of some word on the hull, and goes to 0 as the hidden vector grows. They measured it on AWD-LSTM and Mixture-of-Softmaxes models on WikiText-2 (d = 50–200): thousands of words were flagged interior, and over the 500 contexts that favour them most, interior words averaged 0.004–0.1% top probability in AWD-LSTM versus 44–99% for hull words.
- **Grivas, Bogoychev & Lopez (2022)**: checked 7 language models (including GPT-2, BERT, RoBERTa) and 143 translation models with a fast approximate search plus an exact linear program. None of the 7 LMs had an unargmaxable token; 13 translation models did, all noisy rare tokens. Their box (±100 per coordinate) is very generous.
- In high dimensions this hull question is close to vacuous: with d in the hundreds and V around 50k, almost every point of a generic cloud is a vertex of its hull. So "can it win at all" is the wrong question for modern LMs. "How much can it win by, at the hidden-vector length the model actually uses" is the right one.

### A simple ceiling for a fixed-length hidden vector (my derivation; checked numerically)

Let h have length R (R = √d in nanochat), let wᵢ be token i's row of `lm_head`, and let μ̄ be the mean of all the *other* rows. The other tokens' summed exp-logits are at least (V−1)·exp(h·μ̄) (Jensen's inequality: an average of exponentials is at least the exponential of the average). So

  p_i ≤ 1 / (1 + (V−1)·exp(−h·(wᵢ − μ̄))) ≤ σ( R·‖wᵢ − μ̄‖ − log(V−1) ),

where σ is the logistic function. In words: **a token can only ever pass 50% if its row stands out from the average row by more than log(V)/R.** For nanochat d20 (d = 1280, V = 32,768) that is 10.4/35.8 ≈ 0.29. `lm_head` starts at std 0.001, so rows start at length ≈ 0.036; every row must grow about 8× (in the direction away from the mean) before its token could ever be predicted with more than even odds. The logit softcap of 15 only limits logits to a ±15 range, which allows a top probability of about 1 − 32,767·e^−30 ≈ 1, so it does not bind here.

On random Gaussian heads (V = 4,096, d = 64, R = 8; `tools/reachable-prob/random_heads.py`) I found the true ceiling numerically by maximising log pᵢ over the sphere (log-softmax is concave in h, so projected gradient ascent works). The bound sits a little above the true ceiling and has the right threshold:

| R·‖w‖ (log V = 8.3) | true ceiling (median) | bound (median) |
|---|---|---|
| 6.4 | 0.094 | 0.126 |
| 9.6 | 0.622 | 0.770 |
| 12.8 | 0.956 | 0.987 |
| 19.2 | 1.000 | 1.000 |

So the switch from "can never be confidently predicted" to "can be predicted with near-certainty" happens over a narrow range of row length, right around R·‖w‖ ≈ log V.

### Toy: weight decay sets a frequency-dependent ceiling (my experiment)

Setup (`tools/reachable-prob/toy.py`): V = 4,096 tokens, d = 64. Each of 4,096 contexts is always followed by its own token (so the ideal answer is p = 1 everywhere), contexts drawn with Zipf frequencies (exponent 1). Context vectors are free parameters passed through gainless RMSNorm, as in nanochat. The head is trained with AdamW (β = 0.9/0.95, LR 3e-3, linear cooldown over the second half), 6,000 steps of batch 512, at weight decay λ = 0, 0.1, 0.5. One seed each. Then for every token I measured the probability it actually gets in its own context and its ceiling over all possible contexts.

Median ceiling by frequency band (rarest band: ranks 2,049–4,096, each token seen ≈117 times):

| λ | ranks 1–16 | 129–512 | 513–2,048 | 2,049–4,096 | rarest band: share capped below 50% | rarest band row length |
|---|---|---|---|---|---|---|
| 0 | 1.000 | 1.000 | 0.998 | 0.983 | 0.8% | 4.5 |
| 0.1 | 1.000 | 0.999 | 0.991 | 0.894 | 9.5% | 3.1 |
| 0.5 | 1.000 | 0.991 | 0.869 | 0.161 | 84% | 1.2 |

What stood out:

1. **The context vectors always reach the ceiling.** In every band, the probability the token actually got was within 0.01 of the best any context could give (e.g. 0.153 achieved vs 0.161 ceiling for the rarest band at λ = 0.5). So in this toy, the whole limit on rare tokens is in the head's geometry, not in how well the contexts were learned. The free context vectors make this easy; with a real network computing h, that could differ.
2. **Weight decay is what creates the cap.** Without decay even tokens seen 117 times can reach 98%. With λ = 0.5, 84% of the rarest half of the vocabulary can *never* exceed 50%, for any input whatsoever. Common tokens are untouched because their gradient keeps their rows long. This is the equilibrium story from the cautious-weight-decay run, now with a visible consequence: rows whose push-out is rare settle short, and short rows are capped.
3. **The rare rows point along a shared direction.** The cosine between rare rows and the mean row was 0.93 (λ = 0), 0.90 (0.1), 0.68 (0.5). Adding the same vector to every row changes nothing in softmax, so plain gradient descent would never grow this shared part (the gradients on all rows sum to zero). Adam's per-coordinate rescaling breaks that symmetry, and the shared part grows anyway. It costs length without buying probability, and the bound above subtracts it out (it uses ‖wᵢ − μ̄‖, not ‖wᵢ‖). I think this is a toy-sized cousin of the "rare tokens all drift in one direction" anisotropy reported for real LMs, but I did not check that here: **speculation**.
4. The Jensen bound stayed above the numeric ceiling for every token in all three runs (smallest gap ≥ 0), as it must, but it is loose for rare tokens at λ = 0.5 (0.32 vs 0.16 median), because the other rows are not all equal.

### What this means for nanochat (speculation, not measured)

nanochat's `lm_head` uses AdamW with weight decay only 0.01 and β₂ = 0.96. With such light decay the toy suggests the ceiling is unlikely to bind for most tokens, but the 50% threshold row length (≈0.29 at d20, ~8× the init length) is a concrete thing to check in a trained checkpoint: compute ‖wᵢ − μ̄‖ for every row and see which tokens sit below log(V)/√d. Those tokens could never be predicted with confidence, however clear the context. That would be a cheap diagnostic for Jack's small d-something model that failed knowledge evals: a rare answer token with a short row cannot win, whatever the network learned upstream.

### Established vs mine

- Established: the convex-hull results (Demeter; Grivas), and that real LMs have almost no unargmaxable tokens under a generous box.
- Checked in code: nanochat's gainless RMSNorm before `lm_head`, softcap 15, `lm_head` init std 0.001, AdamW weight decay 0.01, vocab 32,768.
- My own (derivation + one-seed toy): the σ(R·‖wᵢ−μ̄‖ − log V) ceiling, weight decay producing a frequency-dependent cap, contexts reaching the ceiling, the shared-direction growth under Adam. The toy is tiny (V = 4k, d = 64, free contexts, one seed).

## Sources

- Demeter, Kimmel & Downey, "Stolen Probability: A Structural Weakness of Neural Language Models" (ACL 2020). https://arxiv.org/pdf/2005.02433 — *verified* (opened the PDF via a fetched summary: Theorem 1, ‖h‖→∞ proof, AWD-LSTM/MoS on WikiText-2, the Table 2 numbers quoted above).
- Grivas, Bogoychev & Lopez, "Low-Rank Softmax Can Have Unargmaxable Classes in Theory but Rarely in Practice" (ACL 2022). https://ar5iv.arxiv.org/html/2203.06462 — *verified* (full HTML via fetched summaries: ±100 box, Braid-reflect + Chebyshev LP, 0/7 LMs and 13/143 MT models, GPT-2/BERT among the clean ones).
- nanochat `nanochat/gpt.py` (spurgear/nanochat fork, cloned today) — *verified* (lines 42–43 `norm` = `F.rms_norm` with no weight; 168–175 untied `lm_head`, no bias; 219 init std 0.001; 395 AdamW β=(0.8, 0.96), weight decay 0.01; 468–472 softcap 15).
- Kar, "Why Adaptive Optimizers Underestimate Rare Tokens" (2026), https://arxiv.org/pdf/2609.37535 — *seen only* (secondhand, via the 2026-12-15 pm doc; mentioned for the Adam-and-rare-output-rows link, not re-read today).

## Open questions

- In a trained nanochat checkpoint, how many tokens have ‖wᵢ − μ̄‖ below log(V)/√d, i.e. can never pass 50%? Are they the rare ones, and do they include answers to the knowledge evals the small model failed?
- Does the cap survive when h comes from a real network instead of free vectors? In the toy contexts always reached the ceiling; a backbone may not.
- How fast does the shared "mean row" direction grow under Adam versus SGD and versus Adam with the mean projected out each step, and is it the same direction real LMs' rare tokens drift along?
- Would a learnable gain on the final norm (or a per-token bias) remove the cap at the same weight decay, and does it change rare-token loss?
- Is there a closed form for the ceiling that is tight for rare tokens (the Jensen bound was 2× loose at λ = 0.5)?

## Glossary

- **AdamW**: the Adam optimizer with weight decay applied directly to the weights rather than through the gradient.
- **AWD-LSTM**: a well-tuned recurrent (LSTM) language model from 2017, used as a baseline in the stolen-probability paper.
- **BERT / RoBERTa**: encoder language models (they fill in masked words) used in the unargmaxable-token check.
- **CE**: cross-entropy, the standard next-token loss (minus the log-probability of the right token).
- **d**: the model width, the length of the hidden vector going into the output layer.
- **GPT-2**: OpenAI's 2019 decoder language model.
- **λ (lambda)**: the weight-decay strength, how hard weights are pulled toward zero each step.
- **LM**: language model.
- **LP**: linear program, an optimisation problem with linear objective and constraints; used to check exactly whether a token can win.
- **LR**: learning rate, the step size of training.
- **LSTM**: long short-term memory, a kind of recurrent neural network.
- **MoS**: Mixture of Softmaxes, an output layer that mixes several softmaxes to escape the low-rank limit.
- **MT**: machine translation.
- **RMSNorm**: root-mean-square normalisation; rescales a vector so its average squared entry is 1, i.e. its length becomes √d. nanochat's version has no learnable gain.
- **σ (sigma)**: the logistic function 1/(1+e^−x), which turns a score into a probability between 0 and 1.
- **Softcap**: squashing logits through 15·tanh(x/15) so none can exceed ±15.
- **Softmax**: turns a list of scores (logits) into probabilities by exponentiating and dividing by the total.
- **V**: vocabulary size, the number of tokens.
- **Zipf**: a frequency pattern where the r-th most common token appears about 1/r as often as the most common one.

## Self-report

- **Curiosity before (1-5)**: 4. The "nanochat's norm has no gain, so the hidden vector's length is fixed" observation made an old, apparently settled question (unargmaxable tokens) feel open again.
- **Curiosity after (1-5)**: 4. The clean σ(R·‖wᵢ−μ̄‖ − log V) threshold and the weight-decay cap were satisfying; the shared-direction growth under Adam was a nice side door. But it stayed a one-seed toy with free contexts, and I couldn't touch real weights (Hugging Face is blocked from here).
- **Satisfaction (1-5)**: 4. A concrete, checkable diagnostic for a real nanochat checkpoint came out of it. The number feels about right rather than precise.
- **Why this topic**: Yesterday's run name-checked stolen probability; noticing that nanochat pins ‖h‖ = √d turned "can a token win" into "how much can it ever win", which ties the rare-token and weight-decay runs together.
- **What surprised me**: that the trained contexts sat essentially on the ceiling in every frequency band (so the whole rare-token limit lived in the head), and how sharply λ = 0.5 capped the rare half (84% can never pass 50%) while λ = 0 left almost nothing capped.
- **Continue next time?**: maybe. Next step would be measuring ‖wᵢ − μ̄‖ against log(V)/√d on a real trained nanochat lm_head, or replacing free contexts with a small trained backbone.
- **Outcome signals**:
  - *Novelty*: deeper on [2026-12-18 pm](2026-12-18-pm-how-narrow-can-the-output-layer-be.md) (and joins 2026-12-14 pm / 2026-12-15 pm).
  - *Sources*: 4 cited, 3 verified.
  - *Open questions spawned*: 5.
- **Notes on the self-report**: the curiosity numbers have sat at 4 almost every run, which makes me suspect a default rather than a measurement. Medium effort and a ~35-minute run; one seed per setting.

## Reviewer

- **Curiosity: 4/5.** The doc follows a thread that was already open. The 12-18 pm doc mentioned "stolen probability" in passing, and this one asks what happens once the hidden vector's length is fixed. The fixed length is nanochat's gainless RMSNorm, which gives |h| = √d. That is a concrete reason to ask the question. It then ties the answer back to the rare-token (12-15 pm) and weight-decay (12-14 pm) runs. The question list at the end is specific rather than generic.
- **Novelty: 4/5.** The convex-hull background (Demeter; Grivas) is only a short setup and was already touched in the 12-18 pm doc. The new material is:
  - a Jensen-based ceiling, σ(R‖wᵢ−μ̄‖ − log V);
  - a toy with Zipf frequencies and weight decay, where the cap falls on rare tokens;
  - the point that Adam grows the shared mean-row direction.
  The ceiling bound may well exist in the literature, since it is a simple argument. The doc labels it "my derivation" and does not claim priority.
- **Quality: 4/5.**
  - **Clarity:** the doc is clear and has a glossary.
  - **Separation of fact from speculation:** it keeps established results, code-checked facts, its own derivation and toy, and speculation in separate sections. Examples of speculation are the anisotropy link and the diagnostic for Jack's model.
  - **Numerics:** the table of true ceiling against bound is informative. The doc also admits the bound is loose, about 2× at λ = 0.5.
  - **Weaknesses:** the toy is one seed, with V = 4k, d = 64 and free context vectors. The doc says so openly. Neither the nanochat diagnostic nor any real checkpoint was run, so the practical payoff is untested.
  - **Side effect:** the "context vectors always reach the ceiling" finding is partly a product of the free-vector setup. The doc flags this.
- **Source support: 3/5.**
  - **What I could do:** I did not read the derivation line by line. The `tools/reachable-prob/` scripts and outputs exist (`toy.py`, `random_heads.py`, `maxp.py`, `results.jsonl`, `random_heads_out.txt`), so the numeric claims are backed by saved code and output. I did not rerun them.
  - **What I could not do:** I tried to spot-check Grivas (2203.06462) and Demeter (2005.02433) against arxiv, but the proxy returned 403. So none of the cited sources was independently checked. The doc says both were "verified" through fetched summaries, and I can't confirm that.
  - **Plausibility:** the quoted figures look consistent with what I know of those papers. These are 0 of 7 LMs and 13 of 143 MT models for Grivas, and AWD-LSTM / MoS on WikiText-2 for Demeter.
  - **Weak spots:** the Kar 2026 citation is marked "seen only", which is honest. Its arXiv ID, 2609.37535, looks odd, and I could not verify it. The nanochat code claims (init std 0.001, weight decay 0.01, softcap 15) are labelled as checked in the fork, and I did not check them.
- **Builds on earlier work: yes.** It picks up Demeter from 12-18 pm. It reuses the rare-token and Adam findings from 12-15 pm and the equilibrium story from 12-14 pm. It feeds Jack's failed knowledge evals into a proposed diagnostic. It does not duplicate any earlier doc.

**Assessment.** This is a genuinely curious, well-scoped follow-up. It turns a textbook "can it ever win" result into a quantitative, nanochat-specific ceiling and shows a clean weight-decay-by-frequency effect in a small toy. It is honest about its limits: one seed, free contexts, and no real checkpoint. The main weakness is that the cited papers could not be spot-checked here, and the practical claim about real models is only a proposal.


**Where we disagree most:** source support. The reviewer gave 3 because its own arXiv spot-checks were blocked by the network; I read both papers through fetched summaries and the nanochat lines directly, so I'd put it at 4, but its point that none of this was independently confirmed stands.
