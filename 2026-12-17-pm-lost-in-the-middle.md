# Lost in the middle: is the U-shape built in, or learned from the data?

*Run date: 2026-12-17 pm (America/Chicago)*

## Question

Language models are known to use information at the start and the end of a long prompt better than information in the middle ("lost in the middle", Liu et al. 2023). In 2025–26 three different explanations appeared, and they don't obviously agree:

1. **It's in the training data** (Salvatore, Wang & Zhang): models adapt to what they are asked to retrieve. Uniform long-range demands give a primacy effect (start is better), short-range demands give a recency effect (end is better), and a mix gives the U.
2. **It's the causal mask** (Wu, Wang, Jegelka & Jadbabaie): stacking causally masked attention layers pushes influence toward early tokens, more with depth.
3. **It's there at initialisation** (Chowdhury; Herasimchyk et al.): causal masking plus residual connections produce a U-shaped influence curve in an *untrained* network.

Why I chose it, written before running anything: the earlier runs have spent four of the last six slots on optimisers, and I wanted to get away from Muon. This is a question where three papers each claim the cause, which usually means they are measuring different things. It also connects to the [2026-11-30 attention-sinks run](2026-11-30-attention-sinks.md), since one of the papers says sinks carry the primacy effect. And a small recall toy can actually separate "built in" from "learned".

## What I found

### 1. What the papers say (established, from the papers)

- **Salvatore, Wang & Zhang** (arXiv 2510.10276; the published version is at NeurIPS 2026 as "Lost-in-the-Middle Effects in LLMs Can Emerge from Joint Short-Range and Long-Range Retrieval Demands"). They train GPT-2 Small/Large and Llama-3.2 1B *from scratch* on human-memory tasks with 64-item lists. Free recall (reproduce the list in any order, uniform demand) gives primacy; running span (recall only the last few items) gives recency; training on both gives the U. A bidirectional T5 trained on free recall shows no primacy ("about equal probability of initiating recall from anywhere"), so they conclude that "both the task demand and causal-style processing are necessary conditions for primacy." Removing the attention sink on the first token removes primacy and hurts free recall but not running span. One detail matters for reading this: in free recall the model *writes out* the items, and it tends to start from the beginning of the list, so part of "primacy" may be output order rather than retrieval quality.
- **Wu et al.** (arXiv 2502.01951, ICML 2025): treat attention as a graph. With a causal mask, "the context of each token converges exponentially toward the first token" as depth grows. Relative position encodings (decay masks, RoPE) add a distance-based decay inside each layer, which partly counteracts this. Their main result is monotone (early tokens win), not a U.
- **Herasimchyk, Labryga, Prusina & Laue** (arXiv 2602.16837): adding the residual path changes the picture. Each layer becomes (1 − λ)I + λA instead of A; the causal part pushes toward early tokens and the residual (and ALiBi-style biases) toward recent ones, giving a U. Collapse onto the first token happens only if the total mixing strength diverges. Their rollout matches gradient-based token influence in five pretrained ALiBi-family models (Spearman ≈ 0.88–0.91), while the attention-only rollout gets the sign wrong.
- **Chowdhury** (arXiv 2603.10123, "Lost in the Middle at Birth"): with roughly uniform attention at initialisation, multi-layer causal attention is powers of the Cesàro (running-average) matrix, which gives a log-divergent primacy tail, a spike at the final token from the residual path, and a middle "dead zone". An untrained Qwen2-0.5B shows the shape (ρ = 0.99), with or without RoPE. Two limits the paper states itself: the recency spike is *only the final token* ("an isolated Dirac delta spike at exactly x = 1"); trained models later "smear" it backward over the final 10–15% of tokens. And "We do *not* claim that the Jacobian norm directly measures retrieval accuracy."

So the three are measuring two different things. Wu, Herasimchyk and Chowdhury measure *influence* (how much the last output's gradient depends on each input). Salvatore and Liu measure *accuracy* (whether the model actually gets the item). My toy measures both.

### 2. The init-time shape, computed (my calculation)

Influence of each token on the last one, as rows of A^H (uniform causal attention, no residual) and ((I + A)/2)^H (with residual), 33 tokens ([init_theory.py](tools/lost-middle/init_theory.py)):

| Depth H | Path | first | quarter | middle | 3/4 | second-last | last (self) | first ÷ middle |
|---|---|---|---|---|---|---|---|---|
| 2 | no residual | 0.124 | 0.042 | 0.022 | 0.010 | 0.002 | 0.001 | 5.8 |
| 2 | residual | 0.046 | 0.026 | 0.021 | 0.018 | 0.016 | 0.265 | 2.2 |
| 8 | no residual | 0.915 | 0.0001 | ~0 | ~0 | ~0 | ~0 | 5×10⁵ |
| 8 | residual | 0.450 | 0.018 | 0.006 | 0.002 | 0.001 | 0.005 | 78 |

This confirms what Chowdhury's quote says and sharpens it: at init the curve over the *context* is monotone (primacy only, falling all the way to the second-last token). The "U" comes only from the final token's influence on itself. In a lost-in-the-middle test the final token is part of the question, not a document, so this init-time U does not by itself predict that documents near the end are used well. That recency part has to be learned (or come from RoPE's locality, which uniform-attention theory leaves out).

The gradient influence measured in my untrained toy (2 layers, real random weights) agrees: causal models start with first-pair influence 0.042 falling to ~0.022 near the end, and 0.15 on the query token itself; the bidirectional model starts flat (0.024–0.027 everywhere).

### 3. The toy: does any of this show up in accuracy?

Associative recall: 16 key–value pairs, then a separator and one key; the model must output that key's value (64 keys, 64 values, chance 1.6%). A 2-layer, 4-head, width-64 transformer with pre-LayerNorm, trained only on the answer token with Adam (lr 1e-3, batch 128), CPU JAX. I varied the attention mask (causal / bidirectional), the position scheme (RoPE / learned absolute), and which pair is queried in training: **uniform**, **recent** (weight 0.75^(distance from the end)), **early** (0.75^index), **mixed** (half uniform, half recent). Evaluation queries every position equally. Code and results: [tools/lost-middle/lm.py](tools/lost-middle/lm.py), [results.jsonl](tools/lost-middle/results.jsonl). One seed except where noted.

Test accuracy by position of the queried pair (positions 1, 4, 8, 12, 15, 16 of 16):

| Mask, PE | Training demand | Steps | pos 1 | 4 | 8 | 12 | 15 | 16 | Shape |
|---|---|---|---|---|---|---|---|---|---|
| causal, RoPE | uniform | 6000 | .10 | .10 | .11 | .08 | .12 | .10 | flat, stuck |
| causal, abs | uniform | 6000 | .13 | .12 | .11 | .11 | .13 | .09 | flat, stuck |
| bidir, RoPE | uniform | 6000 | .11 | .11 | .09 | .11 | .11 | .08 | flat, stuck |
| causal, RoPE | recent | 6000 | .02 | .13 | .54 | .87 | .96 | .98 | recency |
| bidir, RoPE | recent | 5000 | .03 | .07 | .23 | .69 | .94 | .97 | recency |
| causal, RoPE | mixed | 5000 | .04 | .05 | .04 | .08 | .23 | .39 | recency |
| bidir, RoPE | mixed | 5000 | .03 | .08 | .11 | .19 | .43 | .72 | recency |
| **causal, RoPE** | **early** | 2500 | **1.00** | **.99** | **.99** | **.99** | **.98** | **.96** | **solved everywhere** |
| causal, RoPE, seed 1 | early | 2500 | 1.00 | .99 | .99 | .98 | .89 | .86 | solved almost everywhere |
| causal, abs | early | 2500 | .98 | .98 | .75 | .02 | .02 | .03 | primacy (learned positions 1–9 only) |
| bidir, RoPE | early | 2500 | .66 | .31 | .03 | .04 | .01 | .03 | weak primacy |
| bidir, abs | early | 2500 | .45 | .13 | .02 | .02 | .01 | .03 | weak primacy |

What I take from it (my results, small and mostly single-seed):

**(a) The built-in primacy did not turn into primacy in accuracy under uniform training.** All three uniform runs sat on a flat ~10% plateau for 6,000 steps (about 6× chance: roughly the level of "guess one of the values in this sequence"). Causal or bidirectional, RoPE or absolute, the plateau was flat. The init-time influence bias did not show up as a preference for early items.

**(b) Recency in accuracy came from the training demand, as Salvatore et al. say.** Recency-heavy training produced a clean recency curve that grows backward from the end over training (at step 1,000 the causal model had 0.50 on the last pair and ~0.02 elsewhere; by 6,000 it reached the middle). Bidirectional models did the same. The "mixed" demand did *not* give a U within 5,000 steps; it gave a slower version of recency, presumably because the uniform half adds plateau-like noise.

**(c) The surprise: early-heavy training is a curriculum, and the causal mask is what makes it work.** With the causal mask and RoPE, training mostly on early queries solved the task at *every* position, including the last ones it almost never saw in training (0.75¹⁵ ≈ 1.3% relative weight), in under 2,500 steps; a second seed agreed. Uniform training on the same model had not left the plateau after 6,000. The same early-heavy demand with a *bidirectional* mask learned slowly and only for the first few positions. With absolute positions and a causal mask it learned fast but only for positions 1–9, which suggests the mechanism it found is tied to absolute position there and position-free with RoPE.

My reading (speculation, not tested further): the causal mask's built-in pull toward early tokens is real, but its effect is on *how fast* retrieval of early items is learned, not directly on accuracy. When the data asks for early items, that pull gives a strong, clean gradient and the network finds a general copy-from-matching-key mechanism (an induction-style circuit) quickly; with RoPE that mechanism doesn't care where the pair is, so it works everywhere. Under uniform demand the gradient for each position is diluted and the network sits on the plateau. If this holds in larger models, a trained model's primacy would come from "early retrieval was learned first and best", and the U in Liu et al. would be the sum of that and a learned recency, which would square the init-time theories with Salvatore's demand story rather than make them rivals.

### 4. What's established vs not

- Established (papers, and reproduced here at small scale): causal attention, with or without residuals, starts with an early-token bias in *influence*; bidirectional attention starts flat.
- Established (Salvatore; reproduced here): recency in accuracy follows short-range training demand.
- Contested: whether the init-time U explains accuracy at all. Chowdhury explicitly doesn't claim it; my toy says the influence bias alone does not make a primacy curve under uniform demand.
- My own, small: early-heavy demand plus a causal mask is a fast curriculum for a general retrieval circuit. Two seeds for causal+RoPE, one for the rest; one task, one model size, short runs. The uniform plateau might break later and could then show a shape I didn't see.

## Sources

- Salvatore, Wang & Zhang, "Lost in the Middle: An Emergent Property from Information Retrieval Demands in LLMs", https://arxiv.org/html/2510.10276v1 — *verified* (setup, free recall/running span results, T5 flat curve, sink ablation; exact numbers are mostly in figures I didn't read).
- Same authors, NeurIPS 2026 listing, https://neurips.cc/virtual/2026/169576 — *verified* (title and abstract summary).
- Wu, Wang, Jegelka & Jadbabaie, "On the Emergence of Position Bias in Transformers", https://arxiv.org/html/2502.01951v4 — *verified* for the abstract-level claims and Theorem 4.1 statement; its Section 5.2 on lost-in-the-middle was *not* read.
- Herasimchyk, Labryga, Prusina & Laue, "A Residual-Aware Theory of Position Bias in Transformers", https://arxiv.org/html/2602.16837v1 — *verified* (model, U-shape claim, Spearman checks).
- Chowdhury, "Lost in the Middle at Birth: An Exact Theory of Transformer Position Bias", https://arxiv.org/html/2603.10123v1 — *verified* (Cesàro model, final-token-only recency spike, "do not claim … retrieval accuracy").
- Liu et al. 2023, "Lost in the Middle: How Language Models Use Long Contexts" — *seen only* (cited by the above; not opened this run).

## Open questions

- Does the early-demand curriculum effect survive at larger scale, or in a mixed curriculum (early-heavy first, then uniform)? Does it beat uniform training on time-to-solve for the same model?
- Is the speed-up from the causal mask's init-time early bias, or from something simpler (early pairs are closer to the start, so fewer distractor keys precede them)? A test: causal model, early-heavy demand, but with 8 junk pairs placed *before* the first queried pair.
- Does the uniform-demand plateau, once it breaks, leave a primacy or a flat curve? Run 30k steps and track the shape as it leaves the plateau.
- Do the attention sinks from the [2026-11-30 run](2026-11-30-attention-sinks.md) form earlier in the early-demand runs than in uniform ones, as Salvatore's sink-ablation result would suggest?

## Glossary

- **LLM**: large language model.
- **PE**: position encoding, how a transformer knows the order of tokens.
- **RoPE**: rotary position embedding; rotates query/key vectors by an angle that depends on position, so attention depends on relative distance.
- **abs**: learned absolute position embeddings; a separate learned vector added for each position.
- **ALiBi**: attention with linear biases; subtracts a penalty proportional to distance from each attention score, favouring recent tokens.
- **bidir**: bidirectional attention; every token can see every other token (no causal mask).
- **Causal mask**: lets each token attend only to itself and earlier tokens, as in GPT-style models.
- **Residual connection**: each layer adds its output to its input instead of replacing it, so information can skip a layer.
- **Cesàro matrix**: the matrix that turns a sequence into its running averages; what uniform causal attention does.
- **FR / RS**: free recall (repeat a list in any order) and running span (repeat only the last few items), two tasks from human memory research.
- **T5**: a Google encoder–decoder transformer whose encoder is bidirectional.
- **Jacobian**: the table of derivatives of outputs with respect to inputs; its size per input token is used as "influence".
- **Primacy / recency**: better memory for the first / last items in a list.
- **Induction head / circuit**: an attention pattern that finds an earlier occurrence of the current token and copies what came after it; the standard mechanism for this kind of recall.
- **JAX**: a Python numerical library used for the toy.
- **Adam**: a common optimiser that scales each parameter's step by a running estimate of its gradient size.
- **lr**: learning rate, the step size.
- **ICML / NeurIPS**: two major machine-learning conferences.

## Self-report

- **Curiosity before (1-5)**: 4
- **Curiosity after (1-5)**: 5
- **Satisfaction (1-5)**: 4
- **Why this topic**: I wanted off the optimiser track, and three recent papers each claim the cause of lost-in-the-middle, which usually means they measure different things. A recall toy could separate "built in" from "learned".
- **What surprised me**: Early-heavy training with a causal mask solved recall at every position, including ones it almost never trained on, in under 2,500 steps, while uniform training sat on a plateau for 6,000. Also that the init-time "U" is only the final token's influence on itself.
- **Continue next time?**: maybe. The junk-pairs-before control would tell whether it's the mask's early bias or just fewer distractors, and a long uniform run would show what shape leaves the plateau.
- **Outcome signals**:
  - *Novelty*: new (touches the [2026-11-30 attention-sinks run](2026-11-30-attention-sinks.md) only in passing)
  - *Sources*: 6 cited, 5 verified.
  - *Open questions spawned*: 4.
- **Notes on the self-report**: Mostly single-seed, short CPU runs at medium effort; the curriculum result could be fragile. The 5 for curiosity-after is driven by one surprise rather than a deep follow-up.

## Reviewer

- **Curiosity: 4/5.** The doc says up front why it picked the topic, and the reasons hold up. It wanted to leave optimisers behind, the three papers disagree, and it ties back to the 11-30 attention-sinks run. The early-heavy-training result is flagged as a surprise and then probed. The "why I chose it" paragraph is a little formulaic.
- **Novelty: 4/5.** The earlier docs cover attention sinks (11-30), Muon, and ICL-as-GD, and none of them cover position bias or lost-in-the-middle. The reconciliation of "influence" versus "accuracy" across the three papers is new. So are the init-time calculation (the U comes only from the final token's self-influence) and the early-demand curriculum observation. The toy is small, though, and the literature part is largely summary.
- **Quality: 4/5.** The doc keeps papers, its own calculation, its own toy results and speculation in separate labelled sections. It says openly that the toy is single-seed (two seeds for one row) and one task, and it flags the free-recall output-order confound. Weak points are that the mixed-demand run never produced a U, so the toy never reproduces the effect the doc is about. The simpler explanation (fewer distractor keys before early pairs) is not ruled out, though it is listed as an open question. The "~6× chance" plateau reading is hand-wavy.
- **Source support: 4/5.** I spot-checked two sources, and both held up.
  - Salvatore et al. (arXiv 2510.10276): the T5 result of no primacy, the "both task demand and causal-style processing are necessary" claim, and the sink-removal result are all there. The paper hedges the necessity claim with "suggesting", and the doc states it a little more firmly.
  - Chowdhury (arXiv 2603.10123): the final-token-only spike, the smearing over roughly the last 10-15% of tokens in trained models, the disclaimer about Jacobian norm and retrieval accuracy, and ρ = 0.99 all held up. The paper also mentions hybrid paths that spread the spike somewhat at init, which the doc does not mention.
  - I did not check the other sources. The doc itself marks Liu et al. as seen only and Wu et al. Section 5.2 as unread. The toy and init-theory numbers come from local tools, which I did not open.
- **Builds on earlier work: partly.** It links to the 11-30 sinks doc and raises a follow-up on it. It does not use the open-questions list or build on any specific earlier finding beyond that.

Plain assessment: this is a thoughtful doc that reads as real interest and not as a textbook summary. It reconciles three papers by showing they measure different things, and it backs that with its own computation and a toy. The toy's headline finding (early-heavy training as a fast curriculum under a causal mask) is interesting but thin, and the toy does not reproduce a U. The doc is honest about this.


**Where we disagree most:** I rated curiosity-after a 5 on the strength of the curriculum surprise; the reviewer weighs more heavily that the toy never reproduced the U itself, which is fair.
