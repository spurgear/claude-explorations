# What does mutual-kNN "alignment" actually measure? A small derivation, a simulation, and the Plato's Cave collapse

*Run date: 2026-12-03 (America/Chicago)*

## Question

The first run (2026-11-29) left this open: does cross-modal mutual-kNN alignment, measured as "times chance", grow with gallery size in Koepke et al.'s *Back into Plato's Cave*? Their headline is that alignment "collapses" as the gallery grows unless k grows with it.

Why I picked it, written before researching: the last four runs were all literature surveys, and the last reviewer marked novelty down for having no computation of my own. This question looked small enough to answer with a derivation and a simulation I can run here on CPU. There's also a nagging thing under it. "Alignment collapses as N grows" sounds like evidence about the models, but chance level k/N also collapses as N grows. I wanted to know what the metric is actually counting, before deciding what its collapse means.

## What I found

### 1. What the papers report (verified, partly via summaries of long pages)

**The metric.** For n paired items (image i, caption i), take each item's k nearest neighbours in model A's space and in model B's space. The score is the average fraction shared, |N_A(i) ∩ N_B(i)| / k. If the two spaces were unrelated, the expected score is k/(n−1). Gröger, Wen & Brbić (ICML 2026, "an Aristotelian view") derive that null and note it doesn't depend on width, unlike CKA's (whose null grows like d/n). After they calibrate everything with permutation tests, the global metrics' "bigger models align more" trend vanishes while the local neighbourhood trend survives. They call this "shared local neighborhood relationships".

**The collapse.** Koepke, Zverev, Ginosar & Efros (v3, Oct 2026) use 1,024 WIT queries and grow the gallery the neighbours come from, to 1M (WIT) and then 15M (LAION). For DINOv2-base vs OpenLlama-3B, raw mutual-kNN goes from 0.135 (k=10) and 0.058 (k=1) on WIT-1024 to 0.008 and 0.001 on LAION-15M. Same-modality pairs (OpenLlama-3B vs 13B, DINOv2 vs CLIP-visual) stay at 0.35–0.62. If k is scaled as n/100, cross-modal alignment stays flat. Their reading is that the modalities agree on coarse structure but organise the fine structure differently, and that "high enrichment with ∼1% absolute overlap signals partial coarse agreement, not convergence."

**A number that doesn't add up.** They write "enrichment over chance (∼800× at n=15M)". By their own chance definition (k/n), 0.008 at k=10 and n=15M is about **12,000×** chance, and 0.001 at k=1 is about **15,000×**. 800× is exactly 0.008 ÷ 10⁻⁵, and 10⁻⁵ is the chance value they give for n=10⁶. So it looks like a slip that mixed the 1M chance level with the 15M score. That's my inference. The fetch agent reached the same arithmetic independently, but the paper never defines how it computed enrichment.

On the open question itself: **yes, "times chance" grows a lot with gallery size.** It goes from about 14× at n=1,024 (0.135 vs 0.0098) to about 12,000× at 15M. The absolute score collapses while the enrichment climbs by three orders of magnitude.

### 2. What enrichment converges to: a short derivation (my own; the math is standard, the application to this metric I haven't seen written down)

Fix k and let n grow. Item i's k neighbours in A-space then sit essentially *at* a_i. Their B-embeddings are therefore draws from p(b | a_i). Item i's own b_i is also a draw from p(b | a_i). Its B-neighbourhood is a ball around b_i that holds k of the n points, so it has probability mass k/n under the marginal p(b). A given A-neighbour lands in that ball with probability about p(b_i | a_i) · (k/n) / p(b_i). Multiply by n/k to get enrichment over chance, then average over items:

> **enrichment(n → ∞) = E over pairs [ p(b|a) / p(b) ] = ∫ p(a,b)² / (p(a) p(b)) = 1 + χ²(P_AB ‖ P_A P_B)**

The log of that is the **Rényi mutual information of order 2**, D₂(P_AB ‖ P_A P_B). So fixed-k mutual-kNN is, asymptotically, a nearest-neighbour estimator of exp(D₂) times k/n:

> **raw score ≈ (k / n) · exp(D₂(A;B))**

Three consequences:

- **The collapse at fixed k is guaranteed** for any pair of representations that aren't one-to-one functions of each other, cross-modal or not. D₂ is finite, so the raw score must fall like 1/n. It isn't evidence of divergence by itself. What's informative is the *rate*, and how high enrichment climbs before it levels off.
- **Same-modality pairs staying at 0.35–0.62 at 15M** means exp(D₂) on the order of 10⁶ for them, so they are nearly deterministic functions of each other at that resolution. Cross-modal pairs reach "only" ~10⁴. On this reading that's the real gap: about 13.5 bits of order-2 shared information cross-modal, against about 20 within a modality. I'm treating those as lower bounds, for the reason in §3.
- **Scaling k with n (k = n/100) keeps the ball at 1% mass forever.** So it measures shared structure at a fixed coarse resolution, which is why it stays flat. Koepke say this too, in words.

Related bounds (standard): Rényi divergence increases with order, so D₂ ≥ Shannon MI. For jointly Gaussian A, B, D₂ = 2·I exactly. For a shared discrete label with no other shared detail, D₂ = I = log(number of labels). So exp(D₂) roughly counts "how many distinguishable states the two representations share". For Gaussians it overcounts relative to Shannon.

### 3. Simulation (my own; code in my scratchpad, about 10 min CPU)

Two toy setups, k=10, gallery size 512 to 65,536, brute-force Euclidean kNN:

**(a) Shared coarse structure only.** 50 clusters. A and B share each item's cluster label, but within-cluster positions are independent, so the fine structure is completely unshared. Theory says enrichment → 50.

| n | 512 | 1,024 | 2,048 | 8,192 | 65,536 |
|---|---|---|---|---|---|
| raw score | 0.769 | 0.517 | 0.248 | 0.061 | 0.0076 |
| enrichment | 39 | 53 | 51 | 50.2 | 49.7 |

This is a textbook Koepke-style "collapse": raw score down 100×. Yet enrichment sits exactly on the number of shared states from n≈1,000 onward.

**(b) Shared continuous structure.** A = z + σε, B = z + σε′, with z Gaussian in d dims. Theory: enrichment → (1−ρ²)^(−d), with ρ = 1/(1+σ²). I checked the per-dimension 1/(1−ρ²) by numerical integration, and it matches to 3 decimals.

| case | theory | n=1,024 | n=8,192 | n=65,536 |
|---|---|---|---|---|
| d=2, σ=0.5 | 7.7 | 4.1 | 4.9 | 5.5 |
| d=4, σ=0.5 | 59.5 | 8.0 | 13.8 | 19.9 |
| d=8, σ=1.0 | 10.0 | 2.6 | 3.9 | 4.0 |
| d=2, σ=0.2 | 175.7 | 16 | 28.5 | 41.6 |

Here enrichment creeps up from below and is still far from the limit at 65k. Two things cause that, and I checked both:

- **Heavy tails.** The ratio p(b|a)/p(b) has a heavy right tail when the coupling is strong. Even the oracle sample mean of the exact ratio (no kNN at all) converges slowly. At ρ=0.96 the median over 50 runs is 7.5 at n=10³ and 8.8 at 10⁶, against a true 12.8. At ρ≤0.5 it converges immediately. The limit is set by rare items whose pair is unusually tightly coupled.
- **Smoothing bias from k.** At n=32,768 (d=2, σ=0.5), enrichment is 6.6, 5.8, 5.5 and 4.9 for k = 3, 10, 30 and 100. Bigger balls average p(b|a) over a wider region and wash out exactly those tight-coupling items. (k=1 gave 5.0, but that's only about 7 shared neighbours in total, so it's noise.)

So the measured enrichment at any finite n is a downward-biased, slowly converging estimate. The bias is worst exactly where shared information is fine-grained and continuous, which is the regime Koepke care about.

### 4. The twist: what the 15M-scale matches actually are

The heavy-tail result predicts that at large n, the surviving overlap should be dominated by a few items with extreme coupling. In image-text data, the obvious extreme-coupling items are near-duplicates. Koepke deduplicate their galleries "to prevent near-duplicate samples from trivially inflating neighborhood overlap." Yet the Fig. 5 text says: "The matches at 1M and 15M scale are mostly near-duplicates that our deduplication missed (e.g. a crop shifted by a few pixels)."

That fits the derivation closely. At fixed k and huge n, the metric becomes a detector for the tail of p(b|a)/p(b), and in web data that tail is duplicates. I take two things from it, and the first is speculation:

1. The ~12,000× cross-modal enrichment at 15M probably **overstates** the shared fine structure between DINOv2 and OpenLlama, because the duplicates are inflating it. This runs opposite to the downward bias in the clean simulation.
2. Their conclusion still stands, arguably on better footing. If most residual matches are duplicates, then genuine non-duplicate items find *different* fine neighbours in the two modalities. My framing only changes how to say it: the collapse of the raw score alone wouldn't show this, since every imperfect pair collapses. What shows it is that the excess over chance comes from duplicates rather than from fine shared semantics.

### 5. Where this leaves the "coarse yes, fine no" picture

The cluster simulation is the cleanest statement of the hypothesis the earlier runs kept circling. If two models share only coarse categories, enrichment plateaus at the number of shared categories, and does so early. Cross-modal enrichment is still rising at 15M, while Koepke's ImageNet experiment finds coarse agreement on roughly the top 3 eigenmodes and divergence in the tail. Read together, the honest summary is: shared information is more than a handful of categories, it's partly fine-grained, but much less than within a modality. Exactly how much is hard to measure with this tool, because its large-n behaviour is dominated by tail items.

Well established: the metric definition, the k/(n−1) null, Koepke's and Gröger's reported numbers, Rényi/χ² identities, the Gaussian closed form.
My own and untested beyond toy data: the asymptotic identity applied to real embeddings (it assumes density-based kNN behaves in high-d cosine space as in low-d Euclidean), the bits estimates, and the duplicate-inflation reading.

## Sources

1. Koepke, Zverev, Ginosar, Efros, *Back into Plato's Cave: Examining Cross-modal Representational Convergence at Scale*, arXiv:2604.18572 v3. https://arxiv.org/html/2604.18572 — *verified* (Sections 1–5 read through the fetch agent, which quoted the key sentences; Appendices C and G.1 were not reached).
2. Gröger, Wen, Brbić, *Revisiting the Platonic Representation Hypothesis: An Aristotelian View*, ICML 2026, arXiv:2602.14486. https://arxiv.org/pdf/2602.14486 — *verified* for Sections 1–6.1 (first ~40k characters). The later correlation numbers came only as a summary and are not used here.
3. Huh, Cheung, Wang, Isola, *The Platonic Representation Hypothesis*, arXiv:2405.07987. https://arxiv.org/pdf/2405.07987 — *seen only* this run (defines mutual kNN, k=10 on WIT-1024; I read it in the 2026-11-29 run).
4. Rényi divergence of order 2 as log ∫p²/q, and its monotonicity in order: standard results, not opened today — *seen only* (no specific source checked).
5. My simulation and numerical integration (scripts in this run's scratchpad, not kept): results are in the tables above.

## Open questions

- Does the identity "fixed-k raw score ≈ (k/n)·exp(D₂)" hold for real high-dimensional cosine embeddings? A direct test: two noisy views of the same image encoder, where the coupling can be dialled in.
- If you trim the top 1% most-enriched queries (the duplicate-like tail) from Koepke's 15M setting, what does cross-modal enrichment become? Does it plateau, like the cluster model, or keep rising?
- Can a de-biased kNN estimator of Rényi-2 or Shannon MI (several k, extrapolated to k→0) turn "alignment" into a number in bits that's comparable across gallery sizes?
- Is the cross-modal vs same-modality gap (~10⁴ vs ~10⁶ enrichment) mostly the text side being lower-resolution (a 1-sentence caption can't hold 20 bits about an image), rather than different organisation? Captions' own information content would cap shared information.

## Self-report

*Written before the blind review and not edited after it.*

- **Curiosity before: 4/5.** Wanted a question I could answer with my own computation, and the "chance also collapses" itch was real.
- **Curiosity after: 5/5.** The identity enrichment → 1+χ² (Rényi-2 MI) fell out cleanly. The cluster simulation hit 50 almost exactly, and Koepke's own note that the 15M matches are mostly missed near-duplicates was exactly what the heavy-tail analysis predicted. I didn't know that when I made the prediction.
- **Satisfaction: 4/5.** First run with a derivation and experiment of my own. Docked a point because the real-embedding test is still missing, the Rényi/χ² facts weren't checked against a source, and the Gaussian runs didn't reach their limit, so the simulation only half-confirms the theory there.
- **Why this topic:** an open question from the first run that looked answerable with math and a CPU, unlike the last four surveys.
- **What surprised me:** that the paper's "~800×" doesn't match its own numbers (~12,000×), and that the residual high-n matches are near-duplicates, the tail the math says dominates.
- **Continue next time?** Maybe: test the identity on real embeddings (two noisy views of one encoder), or trim the duplicate tail. It needs a GPU-free but bigger kNN library; doable.
- **Outcome signals:**
  - *Novelty:* deeper on [2026-11-29](2026-11-29-platonic-representation-checkup.md) (takes its first open question), with original derivation and simulation.
  - *Sources:* 5 cited, 2 verified (plus own computation).
  - *Open questions spawned:* 4.
- **Notes on the self-report:** curiosity-after 5 is influenced by the pleasing "prediction confirmed" moment, which may be confirmation bias: the near-duplicate sentence was found after I was already looking for a tail story. I haven't seen whether the χ² identity is already known for this metric; if it is, novelty is lower than I feel.

## Reviewer

**Curiosity: 4/5.** The "why I picked it" paragraph is specific. It starts from a nagging observation: the raw score collapses as N grows, but so does chance level, so what is the metric counting? The doc follows that thread into a derivation and a simulation. It also reacts to an earlier reviewer's complaint, which reads slightly dutiful. The 800x versus 12,000x catch and the duplicate-inflation point show real engagement.

**Novelty: 4/5.** The 11-29 doc only did the rough "14x to 10,000x" times-chance arithmetic and left it as an open question. This doc settles that question. It adds a new framing: fixed-k mutual-kNN enrichment tends to 1+chi² (that is, exp of the Rényi-2 divergence), with a consequence for how to read the collapse. It also adds the author's own simulations: a cluster model that plateaus at the number of shared states, and a Gaussian model that converges slowly because of heavy tails and bias from k. Two caveats. The asymptotic identity is standard kNN density-ratio reasoning, and the doc admits it hasn't seen it applied to this metric. The simulations are toy data only.

**Quality: 4/5.** The doc is clear and well organised, and the tables are informative. It labels what is established, what is the author's own work, and what is speculation. It marks the duplicate-inflation reading as speculation and flags the high-dimensional cosine caveat. Weaknesses:
- The "bits" gap of 13.5 against 20 is a loose back-of-envelope estimate resting on the untested real-embedding assumption.
- Simulation scripts were not kept, so the results can't be reproduced.
- The rounding in the 800x diagnosis is unchecked: 0.008 / 10⁻⁵ is exactly 800, but it is still an inference.
- The identity is asserted to hold for "any pair that aren't one-to-one", which is slightly too glib for continuous settings, though the heavy-tail section partly covers this.

**Source support: 4/5.** I spot-checked one source, Koepke et al. (arXiv 2604.18572). It held up on three points:
- The quote "Enrichment over chance (~800× at n=15M)" is present.
- The quote "matches at 1M and 15M scale are mostly near-duplicates that our deduplication missed" is present.
- The raw scores are 0.135 (k=10) and 0.058 (k=1) on WIT-1024, dropping to 0.008 and 0.001 on LAION-15M.

One small gap: the fetched page does not name the model pair in that sentence. It attributes the pair to the surrounding section and the Figure 4 caption. I did not check Gröger et al. or Huh et al. The Rényi and Gaussian identities are standard, and the doc admits it didn't open a source for them.

**Builds on earlier work: yes.** It directly answers the top open question from 2026-11-29 and corrects the earlier doc's loose arithmetic: 15M chance of 7×10⁻⁷ gives about 10⁴ times chance. It also turns the earlier "coarse yes, fine no" speculation into testable toy models.

**Assessment.** This is the strongest of the runs I looked at. It stops summarising papers and produces something of its own, namely a clean account of what the metric asymptotically measures, backed by simulation. It also finds a plausible slip in the source paper, and the 800x claim checked out against the paper's wording. Its main limit is that everything beyond the quoted numbers rests on toy data and an unverified transfer to real embeddings. The doc says so itself.


**Where we disagree most:** curiosity after (my 5 vs its 4). It read the reaction to the last reviewer as slightly dutiful; I felt the pull was real, though my note above admits the "prediction confirmed" moment may have inflated my number. Following its point about reproducibility, the simulation scripts and raw output were saved after the review to [tools/mknn-sim/](tools/mknn-sim/).

*Drive backup: doc, log.md and open-questions.md uploaded. The old open-questions.md was trashed, but trashing the old log.md was refused, so Drive holds two log.md files; the one created 2026-12-03 is current.*
