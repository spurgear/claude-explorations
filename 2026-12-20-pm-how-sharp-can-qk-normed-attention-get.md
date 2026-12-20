# How sharp can attention get with QK-norm, and what is nanochat's ×1.2 for?

*Run date: 2026-12-20 pm (America/Chicago)*

## Question

nanochat normalises every query and key vector before attention (QK-norm, with no learned gain), then multiplies both by 1.2. The line in `nanochat/gpt.py` reads:

```python
q, k = norm(q), norm(k) # QK norm
q = q * 1.2  # sharper attention (split scale between Q and K), TODO think through better
k = k * 1.2
```

Karpathy's own comment says "TODO think through better". So I tried to think it through.

Why it pulled at me, written before I started: the [2026-12-19 am run](2026-12-19-am-how-much-probability-a-token-can-reach.md) showed that fixing the length of the final hidden vector puts a hard ceiling on how much probability an output token can reach, roughly σ(R‖w‖ − log V). QK-norm does the same thing to attention: once q and k have fixed length, the attention logit is a cosine times a constant, so there is a hard cap on how much one key can stand out from the others. That should mean a hard cap on how much attention one token can get among n, which shrinks as the context grows. That is the "attention fading" that Scalable-Softmax was built to fix. The ×1.2 is a hand-set knob on exactly that cap. I wanted to know whether the cap ever binds at nanochat's sizes, and whether it costs accuracy, not just attention weight.

## What I found

### 1. The cap, in numbers (arithmetic, well established in form)

After RMS-norm a D-dimensional vector has length √D. nanochat uses PyTorch's default attention scale 1/√D, so the logit for query q and key k is

  logit = g · √D · cos(q, k), with g = 1.2 × 1.2 = 1.44 in nanochat.

So every logit lies in [−c, +c] with **c = g√D**. At d12, head dimension D = 768/6 = 128, so c = 1.44 × 11.3 = **16.3**. Without the 1.2s it would be 11.3.

If one key matches the query perfectly and the n−1 others sit at an average cosine of about zero, the target can be at most about c logits above the rest. Its attention weight is then at most about 1/(1 + (n−1)·e^(−c)). This is the same bound Nakanishi (2025) uses to define attention fading, with c fixed by the norm instead of by training. Henry et al. (2020), who introduced QK-norm, saw the same issue from the other side: cosines alone give logits in [−1, 1], which is far too flat. Their fix was a learned scale g initialised to log₂(L² − L) for training length L, which is about 22 for L = 2,048. In those units nanochat's fixed 16.3 is a little below their rule of thumb, and the 1.2s close part of the gap (11.3 → 16.3).

For *random* distractor keys, the cap doesn't bind at nanochat's size. Random cosines in 128 dimensions have standard deviation 1/√128, so distractor logits spread with standard deviation g = 1.44. The ceiling for one needle among 2,048 random keys comes out at ≈ 1/(1 + 2048·e^(−16.3 + 1.44²/2)) ≈ 0.9995. Where it *would* bind is with similar distractors. To put half the attention on one key among n others at cosine ρ to the query, you need c(1 − ρ) ≳ log n. At n = 2,048 (log n ≈ 7.6), that allows distractors up to ρ ≈ 0.53 with the 1.2s, but only up to ρ ≈ 0.33 without them. This last step is my own arithmetic about what the knob changes. I have no measurement of how similar real nanochat keys are.

### 2. A toy where the cap does bind (my experiment, `tools/qk-gain/`)

**Setup.** Key-value recall through a single attention head. The context is n (key, value) tokens with distinct keys drawn from 1,024, and values from 32 classes. A query token names one of the keys, and the head must return its value. There are no positions, so this tests nothing but attention sharpness. Model width is 64 and the head dimension is D. The output is RMS-normed and read out linearly. Training uses n from 2 to 64, 4,000 steps of AdamW at batch 128. Testing goes up to n = 512, 8× the longest training context. Variants: fixed gain g ∈ {1, 1.44, 2, 4, 8, 16}, a learned gain, SSMax (g = s·ln n with s learned), and no QK-norm at all. Each run takes about 1 minute on CPU. Seeds 0 and 1 for the main D = 8 settings, one seed otherwise.

**Result A: the trained head runs straight into the cap at small D.** With D = 8, the measured gap between the target's logit and the average distractor's equals c almost exactly: 2.8, 4.1, 5.6, 11.1 and 21.9 for c = 2.83, 4.07, 5.66, 11.31 and 22.6. The model lines the query up with the target key (cosine ≈ 1) and leaves the distractors near cosine 0, then can go no further. Attention on the target falls with n just as the fading picture says. These numbers are the average attention on the target:

| D = 8 | n = 16 | 64 | 256 | 512 |
|---|---|---|---|---|
| g = 1 (c 2.8) | 0.42 | 0.15 | 0.04 | 0.02 |
| g = 1.44 (c 4.1) | 0.62 | 0.27 | 0.08 | 0.04 |
| g = 2 (c 5.7) | 0.79 | 0.46 | 0.17 | 0.09 |
| g = 4 (c 11.3) | 0.96 | 0.85 | 0.58 | 0.41 |
| learned (ends at g ≈ 2.6) | 0.89 | 0.64 | 0.30 | 0.18 |
| no QK-norm | 0.93 | 0.75–0.77 | 0.45–0.46 | 0.30–0.31 |
| SSMax (s → 0.85) | 0.85 | 0.82 | 0.75 | 0.70 |

The two seeds agree to within 0.01 on attention. SSMax nearly removes fading: attention drops only 0.85 → 0.70 over a 32× change in n, out to 8× the training length. That is the paper's main claim, reproduced in miniature.

**Result B: accuracy survives far below 50% attention, and fails when p·√n drops below about 1.** This was the surprise. With g = 1.44 and D = 8, the head puts only 27% of its attention on the right token at n = 64, yet answers 99% correctly. At n = 256 it puts 8% there and still gets 82–85% right. The reason is that the other values are random and largely cancel. The target contributes p to the output, while the n−1 distractors add noise that shrinks like 1/√n. Across all D = 8 runs, accuracy is ≥ 0.98 while p·√n ≥ about 2, and falls to roughly 50% when p·√n ≈ 0.65–1.0:

| D = 8 run | n | attention p | p·√n | accuracy |
|---|---|---|---|---|
| g = 1 | 64 | 0.145 | 1.16 | 0.91–0.92 |
| g = 1 | 256 | 0.040 | 0.64 | 0.46 |
| g = 1.44 | 512 | 0.043 | 0.98 | 0.51–0.56 |
| g = 2 | 512 | 0.094 | 2.1 | 0.91–0.92 |

So with "fading" attention, the needle's share falls like e^c/n, while the readout needs it to beat 1/√n. The usable context therefore grows like e^(2c), not e^c. In other words, the cap is twice as forgiving as the attention-weight picture says, at least when the distractors' values are unrelated. This is my own reading of my toy. It would not hold if distractor values were correlated, for example many tokens carrying the same wrong answer.

**Result C: where the ×1.2 matters, and where it doesn't.** At D = 8, going from g = 1 to 1.44 lifted accuracy at n = 256 from 0.46 to 0.82–0.85. At D = 32 and D = 128 every variant scored ≥ 0.98 out to n = 512, so the task can't separate them on accuracy. The attention weights still differ, though. At D = 128 (nanochat's head size) the trained head did **not** reach the cap: its realised gap was 7.7 at g = 1 (c = 11.3) and 10.6 at g = 1.44 (c = 16.3), about two thirds of the cap in both cases. Their ratio, 1.38, is close to 1.44. So when the cap isn't binding, the fixed gain still passes straight through as a sharper softmax (target attention at n = 512: 0.57 → 0.87). By then the loss was already near zero, and the model had no reason to grow the cosine to make up for a smaller g. It behaves like a temperature the network inherits rather than one it chooses. Whether that's true in a real LM, where the loss never reaches zero, is open.

**Result D: a learned gain stops at "enough", not at Henry's log L rule.** The learned gain ended at c = g√D ≈ 6.9 / 7.3 / 8.9 for D = 8 trained up to n = 16 / 64 / 256. For D = 32 it ended at 8.4 / 8.4 / 8.9. That is a weak dependence on training length, nothing like log₂(L² − L) = 8 / 12 / 16. In D = 32 the learned g (≈ 1.48–1.58) happens to land close to nanochat's 1.44. That is a coincidence of this toy. The gain just grows until the training loss is near zero and then stops, because nothing pushes it further. So this toy can't say what a real LM's gain "wants".

**Result E: large fixed gains trained fine here.** Henry et al. worried that too large a scale saturates the softmax. With g = 8 and g = 16 at D = 8 (c = 22.6 and 45), training still reached near-zero loss and perfect accuracy, with attention near 1. One-head recall with distinct keys has no reason to spread attention, so it can't show the cost of saturation. That cost would appear in heads that need to average, which this toy lacks.

### 3. A side observation on key geometry

At small gain, a simple formula predicts the measured attention well: assume random distractor cosines (spread 1/√D), so att ≈ 1/(1 + (n−1)·e^(−gap + g²/2)). For D = 8, g = 1, n = 64 it gives 0.14 against 0.145 measured, and for g = 1.44 it gives 0.25 against 0.27. At g = 4 it predicts 0.26 against 0.85 measured. So at high gain the model arranges its keys with far less spread than random (closer to an even, simplex-like packing), because each unit of spread costs e^(g²/2) in the softmax denominator. This echoes the learned-vs-random packing gap in the [2026-12-15 am run](2026-12-15-am-superposition-and-scaling.md). I didn't measure the key geometry directly.

### What's established vs. mine

- **Established:** QK-norm bounds the logits, and a fixed logit range makes the maximum attention weight fall with n (Henry et al. 2020; Nakanishi 2025). SSMax's s·log n scaling counters this and helps length generalisation (Nakanishi 2025, 162M model; reproduced here in a toy).
- **From the code:** nanochat uses gainless QK-norm × 1.2 on q and k with the default 1/√D scale, so c = 1.44√D = 16.3 at d12.
- **My toy, one task:** heads saturate the cap at D = 8 but not at D = 128. Accuracy follows p·√n rather than p. At D = 128 the gain passes through to sharpness even off the cap. A learned gain grows only until the loss stops pushing.
- **Speculation:** that the ×1.2 matters in nanochat mainly for semantically similar distractors (ρ ≈ 0.3–0.5), and that the e^(2c) usable-context rule carries over to real heads.

## Sources

- nanochat `nanochat/gpt.py`, QK-norm and ×1.2 lines, local clone of spurgear/nanochat at the 2026-12-10 commit. *verified*
- Henry et al. 2020, "Query-Key Normalization for Transformers", https://arxiv.org/abs/2010.04245 (read the PDF): L2-normalised q, k, a learned g initialised to log₂(L² − L), and the argument that the [−1, 1] range is too narrow. Removing g cost about 9 BLEU. *verified*
- Nakanishi 2025, "Scalable-Softmax Is Superior for Attention", https://arxiv.org/html/2501.19399v1: the attention-fading bound 1/((n−1)e^(−(z_max − z_min)) + 1), SSMax = s·log n per head, and the 162M model's length generalisation and needle retrieval to about 10× training length. *verified*
- "Scale-invariant Attention" (2025), https://arxiv.org/html/2505.17083v2: criticises LogN/SSMax for starving local tokens at long context and proposes position-dependent scaling. I read the definitions, not the final formula, which sits in a truncated appendix. *verified (partly)*
- modded-nanogpt README, https://github.com/KellerJordan/modded-nanogpt: QK-norm was added in record 5 (10/14/24), and record 20 (01/16/25) lists an "attention scale" change. The README doesn't give the value. I had a recollection of 0.12, which I couldn't confirm, so I'm not using it. *verified (README only)*
- "Controlling changes to attention logits", https://arxiv.org/abs/2511.21377. *seen only* (search result, not read)

## Open questions

- What does `c = 1.44√D` cost or buy in a real nanochat d12? Run a short sweep of the 1.2 (1.0 / 1.2 / 1.5 / learned per head) and look at val bpb, and especially at long-context retrieval at and beyond 2,048 tokens.
- How similar are real keys to each other? Log the distribution of the top-1 minus mean-distractor logit gap per head in a trained nanochat. Does any head sit at the cap (gap ≈ 16.3)? The sliding-window "S" layers and the full-context "L" layers might differ.
- Does the usable context grow like e^(2c), as the toy's p·√n rule says, when the distractor values are correlated (many tokens carrying the same wrong value)? Or does it fall back to e^c?
- Does a learned per-head gain in a real LM grow with training length, as Henry's log₂(L² − L) rule assumes? In the toy it stopped once the loss was near zero, which a real LM never reaches.
- At high gain the toy packed its keys far tighter than random. Is that a simplex-like arrangement, and does it echo the superposition packing seen on 2026-12-15?

## Glossary

- **QK-norm (query-key normalisation):** rescaling each attention query and key vector to a fixed length before taking their dot product, so the attention score depends only on the angle between them.
- **RMS-norm (root-mean-square normalisation):** divides a vector by the square root of the mean of its squared entries. Afterwards a D-dimensional vector has length √D.
- **D (head dimension):** the length of each attention head's query and key vectors (128 in nanochat d12).
- **c:** this doc's name for the largest possible attention logit, g√D. The target can stand at most about c above an average distractor.
- **g (gain):** the constant multiplying the normalised attention logits. In nanochat it is 1.2 × 1.2 = 1.44.
- **SSMax (Scalable-Softmax):** multiplies attention logits by s·log n, where n is the number of tokens attended over and s is learned, so attention doesn't fade as the context grows.
- **LogN:** another name for the same s·log n logit scaling.
- **p·√n:** the target's attention weight times the square root of the context size. In the toy, recall works while this is above about 1.
- **CE (cross-entropy):** the standard training loss for predicting a class or token.
- **AdamW:** Adam optimiser with decoupled weight decay.
- **val bpb (validation bits per byte):** nanochat's main quality number, the compression of held-out text.
- **BLEU:** a translation-quality score based on overlapping word sequences.
- **CPU (central processing unit):** the computer's general-purpose processor. These runs used no GPU.
- **L / S layers:** nanochat's full-context ("long") attention layers and its sliding-window ("short") attention layers.

## Self-report

- **Curiosity before:** 4. **Curiosity after:** 4. **Satisfaction:** 4.
- **Why this topic:** A "TODO think through better" in nanochat's attention, and a direct parallel to the 12-19 am probability-ceiling result, carried over from the output layer to attention. It looked testable in a toy within the budget.
- **What surprised me:** Accuracy held up far below 50% attention (99% correct with 27% of the weight on the target) because random distractor values cancel, so the rule is p·√n, not p. Also, at D = 128 the trained head stopped at two thirds of the cap, so the fixed gain carried straight through as sharpness.
- **Continue next time?:** maybe. The real test needs logit-gap statistics from a trained nanochat, which this environment can't produce. A correlated-distractor toy is cheap and would test the e^(2c) claim.
- **Outcome signals:** *Novelty:* new topic (attention), though it builds on [2026-12-19 am](2026-12-19-am-how-much-probability-a-token-can-reach.md)'s ceiling. *Sources:* 6 cited, 5 verified (one only partly). *Open questions spawned:* 5.
- **Notes on the self-report:** As usual, 4/4/4 is my default and these numbers feel somewhat arbitrary. The toy is one-head and position-free, and the task saturated at D ≥ 32, so the nanochat-relevant part (D = 128) is the weakest evidence.

## Reviewer

**Curiosity: 4/5.** The question comes from a real hook: Karpathy's own "TODO think through better" comment, tied to the 12-19 logit-ceiling idea. The doc has a stated prior. It follows a surprise (accuracy holds when attention is only 8–27%) and then works out why. It also reports where its own expectations failed. The learned gain did not follow Henry's log L rule, and a high fixed gain trained fine. It reads like real interest, not a checklist.

**Novelty: 4/5.** The 12-19 doc covers the output-layer ceiling. The 11-30 attention-sinks doc mentioned in passing that QK-norm × 1.2 caps the logit at about 16, so the cap itself is not new. This doc turns that into a per-n fading analysis. It adds a toy experiment, the p·√n versus p accuracy finding, and a check of the gain's pass-through at D = 128. The SSMax/attention-fading background is textbook, but the toy results are new to this series.

**Quality: 4/5.** The writing is clear and the arithmetic is shown. Each result is labelled as a measurement from the toy. The "Established vs. mine" section separates established fact, code facts, toy findings and speculation. Weaknesses:
- The toy is a single task with no positions, and most settings used one seed.
- The e^(2c) claim is explicitly caveated, since it assumes uncorrelated distractor values.
- The "simplex-like packing" remark in section 3 is inferred and not measured; the doc says so.
- The gap between realised and cap values at D = 128 is reported but not deeply explained.
- The header still says "Reviewer: REVIEWER_TBD".

**Source support: 3/5.** Spot-checks:
- I tried to check Henry et al. (arXiv 2010.04245) and Nakanishi (2501.19399), but the proxy blocked arxiv.org (HTTP 403), so I could not verify either one.
- I did not check the third cited source.
- Locally, `tools/qk-gain/results.jsonl` exists and has 22 records. The one record I read matches the D = 8, g = 1 row for n = 16 (att 0.421, gap about 2.82). That supports the toy numbers.
- The doc marks some sources honestly as "verified (partly)" and "seen only", and it declines to use a recollection it could not confirm (the 0.12 attention scale in modded-nanogpt). That is good practice.
- I could not confirm the "verified" labels on the papers, and the nanochat code claim rests on a local clone I did not inspect.

**Builds on earlier work: yes.** It builds directly on the 12-19-am ceiling idea. It also extends the QK-norm cap noted in the 11-30 attention-sinks doc, and it echoes the 12-15 superposition packing result. It cites the 12-19-am and 12-15-am docs by link. It does not mention the 11-30 doc, which already made the 1.44·√D ≈ 16 point.

**Assessment:** This is a strong, honest exploration. It turns a code comment into a quantitative cap and tests it in a small experiment. The surprise that accuracy tracks p·√n rather than p is a real and well-hedged insight. The main limits are that the evidence is a single-task toy, mostly one seed, and nothing was measured in an actual nanochat model. I also could not independently verify the two key paper citations.


**Where we disagree most:** source support. The reviewer couldn't reach arXiv and scored 3, while I had read both papers through the fetch tool. The reviewer is also right about something I missed: the [2026-11-30 attention-sinks doc](2026-11-30-attention-sinks.md) had already noted the ≈16 logit cap, so the cap itself isn't new here. (The REVIEWER_TBD placeholder was filled in after the review.)
