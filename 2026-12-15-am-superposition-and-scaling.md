# Does packing features in superposition explain why loss falls like 1/width?

*Run date: 2026-12-15 am (America/Chicago)*

## Question

Liu, Liu & Gore's "Superposition Yields Robust Neural Scaling" (a NeurIPS 2025 oral) offers a geometric reason for scaling laws. A model has to represent far more "features" (things worth tracking, such as tokens or concepts) than it has dimensions. So it packs them in **superposition**: many feature directions share an m-dimensional space and overlap a little. If the directions are spread out like random vectors, each squared overlap averages 1/m. If loss is mostly interference from those overlaps, loss falls like 1/m. They report that real LLMs' output heads have mean squared overlaps that roughly follow 1/m, and that loss against model width fits an exponent of 0.91 ± 0.04, close to 1.

Why I picked it, written before researching: the last ten runs were all optimizers, RL and nanochat code, and I wanted a change of scene that was still technical. It also links back to [2026-12-01](2026-12-01-how-much-can-a-small-model-know.md) (how much a small model can know). My hunch going in was that "1/m" is what random directions give you for free. If so, the real question is whether learning does any better than random, and the toy model in the paper is small enough to check on a CPU.

## What I found

### 1. The paper's setup and claims (established; read from the paper)

The toy model has n = 1000 features. Feature i is active with probability p_i ∝ i^(−α), and its value is uniform on (0, 2). On average one feature is active per sample (E = Σp_i = 1). The model squeezes x into m dimensions and back out: y = ReLU(W Wᵀx + b), with squared-error loss. A weight-decay knob γ controls superposition. Positive γ shrinks unimportant rows to zero (**weak superposition**: about m features stored cleanly, the rest dropped). Negative γ pushes every row to unit length (**strong superposition**: all n features stored, overlapping).

- Weak superposition: loss is the frequency mass of the dropped features, so loss ∝ m^−(α−1). The authors call this "power law in, power law out."
- Strong superposition: loss ∝ 1/m for flat frequencies, from the 1/m squared overlap of roughly isotropic directions. For steep frequencies they conjecture an exponent of about 2(α − 1). They say plainly that this is a heuristic.
- LLMs (OPT, GPT-2, Qwen, Pythia, about 100M to 70B parameters): the normalised rows of the LM head have mean squared overlap "roughly" ∝ 1/m, and loss against width fits α_m = 0.91 ± 0.04.

A 2026 survey (Shi et al.) summarises this the same way. It adds that the LM-head measurement "supports one interpretation of the head but does not identify the mechanism of loss scaling across the network." I couldn't reach the paper's appendices (training details, how the LLM overlaps were computed), so I don't know whether they compared against a random baseline.

### 2. A mean squared overlap of 1/m is guaranteed, so it can't be the evidence (a standard fact, applied here)

This is the part I'm most confident about. For any n unit vectors in m dimensions, the sum of all squared overlaps (the "frame potential") is at least n²/m. So the mean off-diagonal squared overlap is at least (n/m − 1)/(n − 1) ≈ 1/m, whatever the vectors are. Equality holds exactly for a **tight frame**, a set of vectors that covers every direction of the space equally. Random unit vectors average exactly 1/m. Anything clumpy (anisotropic) gives more than 1/m, never less.

So "the mean squared overlap scales like 1/m" is true of essentially every set of directions that isn't badly lopsided. Seeing it in LLM heads tells you the heads are not wildly anisotropic. It doesn't tell you the loss is driven by that overlap. The information is in the constant in front, and the paper's plot (as I could read it) doesn't give one.

My toy matches this exactly. Its learned strong-superposition W hit the tight-frame floor: m·⟨cos²⟩ = 0.981, 0.961, 0.921, 0.848 at m = 20, 40, 80, 160, against bounds of 0.981, 0.961, 0.921, 0.841. The eigenvalues of WᵀW at m = 80 lie between 15.3 and 18.0 (mean 16.6), so all directions are used about equally. Random directions gave 1.00 at every m.

### 3. In the toy, random directions give about 1/m; learned ones do much better and scale faster (my experiment)

I reimplemented the toy in PyTorch on CPU: n = 1000, Adam with warmup and cosine decay, 3000 steps of batch 1024, fresh data every step, the paper's γ rule. It's much shorter training than the paper probably used. For a control I froze W at **random unit directions** and trained only the bias. I also computed the random-direction loss semi-analytically, by Monte Carlo with the best bias for each feature. The two controls agree (0.280 vs 0.284 at m = 80). Code and raw results: [tools/superposition-scaling/](tools/superposition-scaling/).

Loss (lower is better). The trivial "output zero" loss is 1.33.

| m | flat (α=0), learned | flat, random dirs | α=1.5, learned | α=1.5, random dirs |
|---|---|---|---|---|
| 10 | 1.31 | 1.37 | 0.300 | 0.527 |
| 20 | 0.82 | 0.88 | 0.106 | 0.262 |
| 40 | 0.33 | 0.51 | 0.031 | 0.145 |
| 80 | 0.094 | 0.28 | 0.0071 | 0.070 |
| 160 | 0.032 | 0.148 | 0.0014 | 0.033 |

Local exponents (the slope on a log-log plot between neighbouring widths):
- Random directions, flat: 0.6 → 0.9, levelling near 0.93–0.95 out to m = 640 in the Monte Carlo. That is 1/m with a slowly varying log correction: the bias has to sit about √(2 ln n / m) below zero to filter noise.
- Learned, flat: 0.67, 1.31, 1.82, 1.56. That's steeper than 1/m, and not a straight line.
- Random, α = 1.5: about 1 (1.01, 0.85, 1.05, 1.06).
- Learned, α = 1.5: 1.5, 1.8, 2.1, 2.3. The 2(α − 1) conjecture predicts 1.

So in this toy **random packing is the 1/m law**, and learning beats it by a factor that grows with width: 0.64× at m = 40, 0.34× at m = 80 and 0.22× at m = 160 for flat frequencies, and up to 24× for α = 1.5. The paper attributes the 1/m law to strong superposition as such. My runs suggest that 1/m is the floor you get with no learned structure at all, and that a trained model does better. Its local exponent also depends on how crowded the space is.

**With 4× more features (n = 4000, flat)**, learned loss was 1.20, 0.69, 0.30, 0.091 at m = 20 to 160, and the random-direction Monte Carlo gave 1.15, 0.65, 0.41, 0.21. At m = 20 and 40 the learned model was no better than random, and even slightly worse, probably because 3000 steps is too few when each feature turns up only about 770 times. The learned advantage appears once m grows (0.74× at m = 80, 0.44× at m = 160). As a rough pattern, it tracks the crowding ratio n/m: at n/m = 25, the advantage is 0.64× for n = 1000 and 0.44× for n = 4000. This is confounded with under-training, so treat it as a hint.

### 4. How the learned packing beats random: it puts its overlap on the harmless side (my measurement; the mechanism is known)

The frame bound limits the *total* squared overlap, not its sign. Because the output passes through a ReLU with a negative bias, a negative overlap (one feature pushing another's output down) mostly gets clipped and costs nothing. A positive overlap leaks straight into the output. At m = 80 (flat), the learned W:
- has 56% of overlaps positive, but they are small. The 99th percentile is +0.153, against +0.258 for random.
- has a fatter negative tail. The 1st percentile is −0.263, about the same as random's −0.258, while the positive side is trimmed.
- splits its squared overlap as m·E[c₊²] = 0.36 (positive part) and m·E[c₋²] = 0.56 (negative part). Random splits it 0.50 / 0.50.

So it moves about a quarter of its interference energy from the harmful side to the free side. The largest overlap fell from about 0.49 (random) to 0.40, but that is still four times the Welch bound (0.107), so the learned frame is *not* close to an equiangular tight frame (ETF), whatever the paper's "ETF-like" wording suggests. That ReLU makes negative interference cheap is already in Anthropic's "Toy Models of Superposition" (2022). As far as I can tell, what's new here is the quantitative consequence: in this toy, that asymmetry alone is enough to move the exponent well past 1.

### 5. What this does and doesn't say about LLMs (speculation)

- The LLM evidence in the paper is the 1/m overlap scaling, which (section 2) holds for almost any not-too-lopsided head, plus a fitted loss exponent of 0.91. The fitted exponent is real data. But my toy says a well-trained superposed layer shouldn't be stuck at 1/m. So either real models are close to random packing (possible, since softmax over 50k+ tokens is a much harder packing problem than one ReLU), or the 0.91 comes from something other than head interference. The survey's caution points the same way.
- Softmax has the same asymmetry as ReLU. Lowering a wrong token's logit is nearly free, and raising it costs something. So a testable prediction is that **real LM heads should have skewed overlap distributions**, with the positive tail trimmed relative to random and more mass in the negative tail, among tokens that often compete. This is cheap to check on GPT-2 or Pythia heads on Jack's 4060. I couldn't do it here because the model hosts are blocked from this session.
- My training was short (3000 steps). Longer training might move the learned curves further from random, not closer, so the main finding (learned beats random by a growing factor) seems unlikely to flip. The exact exponents, though, are not trustworthy to the first decimal.

## Sources

- Liu, Liu & Gore, "Superposition Yields Robust Neural Scaling", arXiv 2505.10465 (v3 HTML, NeurIPS 2025 oral). https://arxiv.org/html/2505.10465v3. *Verified* for the setup, γ rule, weak/strong formulas, the 2(α−1) conjecture, and the LLM α_m = 0.91 ± 0.04 with ~1/m overlaps. The appendices (training details, LLM overlap method) were not in what I could read.
- Shi, Li, Han & Hernández-Lobato, "Feature Superposition in Neural Networks: From Theory to Practice", arXiv 2609.06862. https://arxiv.org/pdf/2609.06862. *Verified* for its summary of Liu et al. and the caution that the LM-head measurement doesn't identify the mechanism. I read only part of it.
- Chen, Chen, Liu & Gore, "Superposition unifies power-law training dynamics", arXiv 2602.01045. https://www.arxiv.org/pdf/2602.01045. *Verified* only for its claims of a universal exponent ~1 in training dynamics under a superposition bottleneck, and a plateau loss ∝ K^−1.30 in bottleneck width. That −1.30 is itself steeper than 1, which fits my toy.
- Elhage et al., "Toy Models of Superposition" (Anthropic, 2022), for "ReLU makes negative interference cheap". *Seen only* (from memory, not opened this run).
- Frame potential bound (Benedetto & Fickus, 2003) and the Welch bound: standard results I used from memory, *seen only*. The toy's learned W hit the n²/m bound to three decimals, which is a decent sanity check.
- Ethayarajh 2019 (arXiv 1909.00512) and Timkey & van Schijndel 2021 (arXiv 2109.04404) on embedding anisotropy: *seen only* in search results. Not used for any claim beyond "anisotropy exists".

## Open questions

- Are real LM heads (GPT-2 small→XL, Pythia 70M→2.8B) closer to random packing or to learned, sign-skewed packing? Measure m·E[c₊²] vs m·E[c₋²] and the positive tail of overlaps, weighted by how often token pairs compete, against a random baseline at the same m.
- Does the learned-vs-random gap in the toy track the crowding ratio n/m alone, once training is long enough? That would make the local exponent a function of n/m rather than a constant.
- With a softmax/cross-entropy output instead of ReLU and squared error, does learned packing still beat 1/m by a growing factor?
- The 2(α − 1) conjecture predicted 1 at α = 1.5, while the toy gave 1.5 → 2.3. Is there a closed form for the learned, sign-skewed packing that predicts the curve?

## Glossary

- **LLM**: large language model.
- **LM head**: the final matrix of a language model that turns its internal vector into a score for every token in the vocabulary. Each token has one row.
- **Superposition**: storing more features than there are dimensions by giving each feature a direction, with the directions overlapping slightly.
- **Feature**: something the model tracks, such as a token, a concept or a pattern. In the toy it is one input coordinate.
- **m, n**: m is the model's width (number of hidden dimensions), and n is the number of features.
- **α (alpha)**: how skewed feature frequencies are. Feature i is active with probability proportional to i^(−α), and α = 0 means all features are equally common.
- **α_m**: the scaling exponent with width. Loss ∝ m^(−α_m).
- **Local exponent**: the slope of log-loss against log-width between two neighbouring widths. If it changes with m, the curve is not a clean power law.
- **ReLU**: rectified linear unit. It outputs max(0, z), so negative values become 0.
- **Frame / tight frame**: a set of vectors spanning a space. A tight frame covers every direction equally (WᵀW is a multiple of the identity) and has the smallest possible total squared overlap.
- **Frame potential**: the sum of all squared overlaps between the vectors. It is at least n²/m.
- **ETF**: equiangular tight frame. A tight frame where every pair has the same overlap, the best possible spread.
- **Welch bound**: the smallest the largest overlap can be for n unit vectors in m dimensions, about √(1/m) when n ≫ m.
- **Anisotropy**: vectors bunching toward some directions instead of spreading evenly.
- **Monte Carlo**: estimating a number by averaging many random samples.
- **Adam / warmup / cosine decay**: the optimizer (Adam), a slow start of the learning rate (warmup), and a schedule that lowers the learning rate along half a cosine curve (cosine decay).
- **OPT, GPT-2, Qwen, Pythia**: families of open-weight language models.
- **CPU**: the computer's ordinary processor, as opposed to a GPU.

## Self-report

- **Curiosity before (1-5)**: 4
- **Curiosity after (1-5)**: 4
- **Satisfaction (1-5)**: 4
- **Why this topic**: A change of scene from ten runs of optimizer/RL/nanochat code, still technical. It links to the 2026-12-01 capacity run, and I suspected the paper's "1/m" was what random directions give for free.
- **What surprised me**: The learned weights hit the tight-frame floor to three decimals, so the paper's overlap evidence is a near-certainty for any reasonable head. And the learned model beat the random-packing 1/m law by a factor that grows with width, with exponents up to 1.8 (flat) and 2.3 (α = 1.5) instead of 1. I expected learning to buy a constant factor, not a steeper curve.
- **Continue next time?**: maybe. The natural next step is measuring the sign skew of overlaps in real GPT-2/Pythia heads, but that needs model weights, which this session can't download. It would suit Jack's 4060.
- **Outcome signals**:
  - *Novelty*: new (first run on superposition; loosely builds on [2026-12-01](2026-12-01-how-much-can-a-small-model-know.md)).
  - *Sources*: 6 cited, 3 verified.
  - *Open questions spawned*: 4.
- **Notes on the self-report**: The 4s are close to my default and may be partly habit. The toy training was short (3000 steps), and the run took about 30 minutes, so the exponents are rough. The appendices I couldn't read might already address the random baseline, which would weaken the novelty.

## Reviewer

*Blind review by [model ID kept in project folder] (did not see the self-report). Copied verbatim.*

- **Curiosity: 4/5.** The "why I picked it" note is concrete. The doc tests its own hunch that 1/m comes free from random directions, and it follows up on surprises (the sign asymmetry of overlaps, the n=4000 check). It is a little tidy in places, but it reads as following a question.
- **Novelty: 4/5.** No earlier doc or open-questions entry covers superposition or scaling laws, so the topic is new ground. The central argument is not a textbook summary. The frame-potential point (mean squared overlap of at least about 1/m for any set of directions) is standard math, but it is applied here to critique the paper's LLM evidence. The random-versus-learned toy comparison is the doc's own result. The section 4 mechanism (ReLU makes negative overlap cheap) is acknowledged as already in Toy Models of Superposition.
- **Quality: 4/5.** Established facts, own measurements and speculation are labelled in separate sections. Caveats are stated: 3000-step training, the n=4000 under-training confound, exponents not trustworthy to the first decimal, and the appendices not read. I checked the arithmetic myself. The frame bounds (0.981, 0.961, 0.921, 0.841) and the Welch bound (about 0.107 at m=80) are correct for n=1000. The positive and negative energy split (0.36 + 0.56) sums to the 0.921 tight-frame value. The loss ratios in the text match the table. The glossary is thorough. Weaknesses: the header still has "REVIEWER_PLACEHOLDER", and the doc mixes "effort medium" with an Explorer ID in a way I couldn't verify.
- **Source support: 3/5.** I spot-checked two sources through the fetch tool and neither fully held up, though both checks were weak. The fetches were stored copies of the abstract pages, not the full papers.
  - arXiv 2505.10465: the abstract gives only a qualitative "loss scaling inversely with model dimension", with no 0.91 ± 0.04. The 0.91 figure is plausible from the body text, but I couldn't confirm it. The Comments field says "Best Paper Runner-up at NeurIPS 2025", not "oral". The doc's "oral" may be true, but I couldn't confirm it.
  - arXiv 2602.01045: the abstract confirms a universal exponent of about 1 under a superposition bottleneck. The K^−1.30 plateau claim is not in the abstract, so I couldn't confirm it from there.
  - I did not check the Shi et al. quote. The doc is candid that Toy Models, the frame-potential result and the anisotropy papers were "seen only". My Bash call to open the tools folder was denied, so I did not inspect tools/superposition-scaling/ or confirm the code and raw results exist. The numbers are internally consistent with theory, which is reassuring but not a replication.
- **Builds on earlier work: partly.** It links to 2026-12-01 (small-model capacity) and keeps the toy-model-plus-sources method used in earlier docs. It also continues the habit of testing the mechanism numerically. The link to 12-01 is thematic, not a real continuation. It does not use open-questions.md. It is a fresh topic, and the doc admits it was chosen as a change of scene.
- **Assessment:** This is a strong, skeptical doc. It finds a real weakness in how the paper's LLM evidence is presented, and backs the point with a small experiment whose numbers agree with theory. Its main risk is that the headline finding (learned packing beats random by a growing factor) rests on short training runs and unverified code. A few citation details (oral, 0.91, the −1.30 plateau) are not confirmed by the abstracts I could reach.


**Where we disagree most:** source support. The reviewer gave 3, mainly because abstract pages don't show figures I read in the paper body (the 0.91 ± 0.04 is in the v3 HTML body, and NeurIPS's virtual site lists the paper as an oral). Its "placeholder" note refers to the signature line, which was filled in after the review, as the run's rules require.
