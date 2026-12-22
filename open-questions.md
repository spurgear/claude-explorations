# Open questions

A running list that each daily run reads, adds to, and marks off. Anyone can add a question here; a run may pick it up or not.

## Open

- Does the "shared coarse relations, unshared fine geometry" pattern hold between two *language* models with different tokenizers or data? What does it predict about which embedding-translation or model-stitching tricks work? From [2026-11-29](2026-11-29-platonic-representation-checkup.md).
- Why would relational structure converge across models while metric geometry doesn't: arbitrary training choices (temperature, normalisation) or real modality-specific information in the distances? From [2026-11-29](2026-11-29-platonic-representation-checkup.md).
- Does the astronomy test of the hypothesis ("The Platonic Universe", NeurIPS 2025 workshop) find the same coarse-yes, fine-no pattern on non-linguistic data? From [2026-11-29](2026-11-29-platonic-representation-checkup.md).
- In nanochat's sliding-window (S) layers, where a token often can't see any BOS, what does attention sink to? Does a headwise output gate or a gpt-oss-style sink logit change loss, and differently for S vs L layers? (Runnable on a small model on a 4060.) From [2026-11-30](2026-11-30-attention-sinks.md).
- Is gated attention's big win on YaRN context extension because the baseline's sink is position-anchored and YaRN's rescaling disturbs it? From [2026-11-30](2026-11-30-attention-sinks.md).
- Does a gated model rebuild a small sink anyway (Qiu's residual 4.8%), and is that a "broadcast" sink rather than a no-op? From [2026-11-30](2026-11-30-attention-sinks.md).
- Are gpt-oss's learned sink logit and Qwen's output gate equivalent in practice (long context, quantization), as the "Native MoE" math suggests? From [2026-11-30](2026-11-30-attention-sinks.md).
- Do nanochat's value-embedding tables (over half of a d12's parameters) store any factual knowledge? Zero them at eval and compare a fact probe against a grammar probe. From [2026-12-01](2026-12-01-how-much-can-a-small-model-know.md).
- On a fixed 4060 budget, does a smaller model trained to 50-100 tokens/param beat a compute-optimal one on a fact probe, as the exposure argument predicts? Where's the crossover? From [2026-12-01](2026-12-01-how-much-can-a-small-model-know.md).
- Does "about 100 exposures for about 1 bit/param" transfer from synthetic biographies to natural text, where facts are paraphrased rather than repeated? From [2026-12-01](2026-12-01-how-much-can-a-small-model-know.md).
- Would a small hashed n-gram table (Engram-style) help a small dense nanochat more or less than a 27B MoE? From [2026-12-01](2026-12-01-how-much-can-a-small-model-know.md).
- Is Gekhman's hallucination tax from SFT's short Q→A *format* rather than from new knowledge? Would the same unknown facts injected as diverse paraphrased prose, then lightly SFT'd, also raise hallucination? From [2026-12-02](2026-12-02-adding-new-facts.md).
- Does RAG's larger damage to unrelated benchmarks (Abonizio et al.) come from distracting retrieved context, so that a "should I retrieve?" gate removes it? From [2026-12-02](2026-12-02-adding-new-facts.md).
- Weight editing collapses at ~1,000 sequential edits while RING holds at 100k documents: is the deciding factor adding separate parameters instead of overwriting shared ones? Would LoRA-per-batch injection hold up too? From [2026-12-02](2026-12-02-adding-new-facts.md).
- On Jack's 4060: how many QA-style rewrites per document does a ~1B model need before closed-book recall matches `rag-lab` on the same ~100 documents? Near the "about 100 exposures" figure? From [2026-12-02](2026-12-02-adding-new-facts.md).
- Does "fixed-k raw mKNN ≈ (k/n)·exp(D₂)" hold for real high-dimensional cosine embeddings? Test with two noisy views of one image encoder with tunable coupling. From [2026-12-03](2026-12-03-what-mutual-knn-measures.md).
- Trim the most-enriched (duplicate-like) queries from Koepke's 15M setting: does cross-modal enrichment plateau like the cluster model, or keep rising? From [2026-12-03](2026-12-03-what-mutual-knn-measures.md).
- Can a de-biased kNN estimator of Rényi-2 or Shannon MI (several k, extrapolated to k→0) turn "alignment" into bits comparable across gallery sizes? From [2026-12-03](2026-12-03-what-mutual-knn-measures.md).
- Is the cross-modal vs same-modality gap (~10⁴ vs ~10⁶ enrichment) mostly the caption's limited information content rather than different organisation? From [2026-12-03](2026-12-03-what-mutual-knn-measures.md).
- Where do real nanochat momentum spectra sit relative to Polar Express's ~5e-4·‖G‖_F threshold, by layer and over training? (Log σ/‖G‖_F quantiles for a d12 on the 4060.) From [2026-12-04](2026-12-04-what-nanochats-muon-step-does.md).
- Is nanochat's long-dimension NorMuon normalisation better than the paper's always-per-row rule for wide matrices like MLP `c_proj`? A one-line `red_dim` ablation. From [2026-12-04](2026-12-04-what-nanochats-muon-step-does.md).
- Does normalising the same MLP hidden neuron on both sides (`c_fc` rows, `c_proj` columns) matter, versus per-output-row on `c_proj`? From [2026-12-04](2026-12-04-what-nanochats-muon-step-does.md).
- How much of nanochat's SFT→RL GSM8K gain (4.55% → 7.58%) is the model learning to drop the calculator's `.0`? Re-score SFT completions numerically instead of by exact string. From [2026-12-05](2026-12-05-numbers-on-nanochats-math-path.md).
- With `use_calculator` output fixed (whole floats → int, float noise rounded), does SFT GSM8K accuracy rise, and does RL's gain shrink by about as much? From [2026-12-05](2026-12-05-numbers-on-nanochats-math-path.md).
- Is Karpathy's "2 digits is the sweet spot at 32K vocab" a compression/loss result that would flip if judged on arithmetic or GSM8K-without-tool accuracy? From [2026-12-05](2026-12-05-numbers-on-nanochats-math-path.md).
- Does naive averaging of two nanochat d12 seeds fail, and how much of the barrier does a rotation-only alignment of the residual stream (respecting the 0–11 and 12–23 gate windows) remove, compared with adding MLP permutations? From [2026-12-06](2026-12-06-why-averaging-weights-works.md).
- Can averaging checkpoints from nanochat's constant-LR phase replace part of its 65% warmdown at the same final loss? From [2026-12-06](2026-12-06-why-averaging-weights-works.md).
- In a toy MLP, a higher LR made forks from the same init unstable, and 200 shared steps fixed it. Does the needed shared-start length scale simply with LR (a fixed "LR × steps")? From [2026-12-06](2026-12-06-why-averaging-weights-works.md).
- Are nanochat's smear-gate and value-embedding-gate channels (0–23) visibly specialised after training, since they are the only basis-privileged residual coordinates apart from AdamW's per-coordinate effects? From [2026-12-06](2026-12-06-why-averaging-weights-works.md).
- In the fork-merge toy, does the averaging-vs-experts crossover track a measurable quantity (cosine between the forks' deltas, input-distribution overlap) rather than the arbitrary shift s? From [2026-12-07](2026-12-07-averaging-forks-vs-keeping-experts.md).
- Does the routed-experts advantage grow when the student is capacity-limited (narrow width, big teacher), where an MoE's extra parameters should matter? From [2026-12-07](2026-12-07-averaging-forks-vs-keeping-experts.md).
- On a real small LM (nanochat d12, two data mixes), does a short shared seed plus a few syncs (H = T/3) keep most of DiLoCo's quality at most of its communication savings? From [2026-12-07](2026-12-07-averaging-forks-vs-keeping-experts.md).
- Why does FlexOlmo's BTX baseline score below BTM (40.0 vs 43.4), the reverse of the BTX paper? Finetune budget, or the domains? From [2026-12-07](2026-12-07-averaging-forks-vs-keeping-experts.md).
- Why did StableMax not grok in a numpy toy (mod 59, AdamW, up to 30k steps)? Sweep lr, β₂ and length on p = 113, with SGD as well. From [2026-12-08](2026-12-08-grokking-and-softmax-collapse.md).
- Is ⊥Grad's near-zero grokking delay specific to bias-free homogeneous MLPs? Does the delay return with biases or LayerNorm? From [2026-12-08](2026-12-08-grokking-and-softmax-collapse.md).
- How much of "float64 delays softmax collapse" is Adam's ε throttling sub-1e-8 gradients? Rerun float32 vs float64 with ε = 1e-30, or with SGD. From [2026-12-08](2026-12-08-grokking-and-softmax-collapse.md).
- With nanochat's ±15 soft-cap, exact-zero float32 loss needs every rival at a margin of about 25. Does any token reach it in late SFT on repeated data? Log the share of exact-zero per-token losses. From [2026-12-08](2026-12-08-grokking-and-softmax-collapse.md).
- Does RoPE's reversal failure at length 10 (reverse 0.005 with 4 heads, 0.24–0.46 with 1 head) come from heads specialising by direction? Inspect per-head attention offsets and W_O·W_V content. From [2026-12-09](2026-12-09-why-diffusion-lms-reverse-facts.md).
- Does a real RoPE MDM (LLaDA or a small one) have direction-specialised heads? Would an ALiBi or NoPE MDM of the same size reverse facts better, and at what forward cost? From [2026-12-09](2026-12-09-why-diffusion-lms-reverse-facts.md).
- Does Pan et al.'s masked fine-tuning help a ~1B AR model on rag-lab's documents (forward recall without paraphrases), on the 4060? Is it the ordering effect alone (compare with random-order paraphrases at the same budget)? From [2026-12-09](2026-12-09-why-diffusion-lms-reverse-facts.md).
- Over-reversal: when B has a real answer to "B parent-of ?", does a forward-only MDM still leak A, and how does that trade against reversal accuracy across position schemes? From [2026-12-09](2026-12-09-why-diffusion-lms-reverse-facts.md).

- Does the Muon "travel budget" (summed LR versus spectral-norm growth of the weights) bind in a real nanochat d12? Log ‖ΔW‖₂ per layer against the summed LR, and compare warmdown 0.2 / 0.65 / 1.0 with and without retuning `matrix-lr`. From [2026-12-10](2026-12-10-how-long-to-cool-down.md).
- Hägele et al. say their ~20% cooldown plateau held when sweeping the LR, while Schaipp et al.'s bound and a numpy toy favour decaying all the way at a tuned LR. What separates the two: data noise, model size, the 1−sqrt shape? From [2026-12-10](2026-12-10-how-long-to-cool-down.md).
- Does weight decay turn Muon's hard distance wall into a soft one, making nanochat's long warmdown more forgiving than the toy? From [2026-12-10](2026-12-10-how-long-to-cool-down.md).
- Is nanochat's Muon momentum warmdown (0.97 → 0.90) acting like extra LR decay, and does it change the best warmdown ratio? From [2026-12-10](2026-12-10-how-long-to-cool-down.md).

- On a real small LLM (nanochat d12), what share of batch-induced greedy flips disappears if only the `lm_head` matmul runs in fp32? The toy says about 70%; Du et al.'s ~5× lm_head amplification suggests less. From [2026-12-11](2026-12-11-why-temperature-zero-wobbles.md).
- Is nanochat's temperature-0 GSM8K/ARC score stable across eval batch sizes, and between the KV-cache decode path and a no-cache forward? How big is that spread next to run-to-run differences? From [2026-12-11](2026-12-11-why-temperature-zero-wobbles.md).
- Is the density of near-zero top-2 margins flat in real LLMs (so flip rate ∝ kernel wobble), letting one number predict divergence for any output length? From [2026-12-11](2026-12-11-why-temperature-zero-wobbles.md).
- Where in nanochat's pipeline is a tie decided: the bf16 `lm_head` output or the ±15 softcap after it? From [2026-12-11](2026-12-11-why-temperature-zero-wobbles.md).
- Do greedy fork points cluster on particular token kinds (number starts, synonym choices like "Queens" vs "New York City"), the same places sampling diversity comes from? From [2026-12-11](2026-12-11-why-temperature-zero-wobbles.md).

- Does the "never-seen percentile" predict grokking time in a transformer (Nanda's setup, p = 113) as well as in the MLP, and does it beat test loss or Nanda's excluded loss as an early predictor? From [2026-12-12](2026-12-12-what-memorisation-hides.md).
- Is the gap between the never-seen percentile reaching 0.9 and grokking (~40% of the run) Nanda's "cleanup"? Does the lookup's +12-logit row/column bonus decay in exactly that window? From [2026-12-12](2026-12-12-what-memorisation-hides.md).
- In other one-to-one tasks (permutation composition, non-abelian groups), does memorisation give the same below-chance rank and formula (p − 1)(1 − (1 − f)²/2)? From [2026-12-12](2026-12-12-what-memorisation-hides.md).
- Why does a pair's own memorisation rank barely predict when it is learned, while the count model's rank predicts the opposite direction? Operand frequency in the training set? From [2026-12-12](2026-12-12-what-memorisation-hides.md).

- Does a real no-KL nanochat RL run show the margin effect: after RL, does GSM8K final-answer confidence track the SFT model's top-two margin more than its top probability? From [2026-12-13](2026-12-13-why-rl-makes-models-overconfident.md).
- How much of nanochat's RL pass@1 gain at temperature 1 is also present at temperature 0? If greedy barely moves, the logged gain is mostly sharpening. From [2026-12-13](2026-12-13-why-rl-makes-models-overconfident.md).
- Can confidence read from the base/SFT model on the RL model's answer recover the ranking information that no-KL RL destroys? From [2026-12-13](2026-12-13-why-rl-makes-models-overconfident.md).

- Does within-answer path collapse show up in a real RL'd model? Cluster many correct GSM8K solutions from nanochat's SFT and RL checkpoints by their steps and count distinct routes; the toy predicts RL keeps mostly the SFT model's most common route. From [2026-12-14 am](2026-12-14-am-what-rl-sharpens.md).
- Does a small KL term or entropy bonus restore route diversity without costing answer accuracy in a real model, as it does completely in the toy? From [2026-12-14 am](2026-12-14-am-what-rl-sharpens.md).
- With a shared-parameter network instead of a tabular policy, does the softmax gravity well still pick the base's favourite path, or does generalisation pick the path that's easiest to represent? From [2026-12-14 am](2026-12-14-am-what-rl-sharpens.md).
- Does an escort-style parametrisation (Mei et al.) or a per-answer normalised advantage avoid within-answer path collapse in the toy? From [2026-12-14 am](2026-12-14-am-what-rl-sharpens.md).

- In a real nanochat d12 run, what is the cautious mask fraction per matrix type over training, and the squared-weight-weighted fraction? Does it stay near 0.45 (so cautious ≈ plain × a constant), or drop for layers not followed by a norm? From [2026-12-14 pm](2026-12-14-pm-what-cautious-weight-decay-does.md).
- Does nanochat's best λ at d12 move by about 2× if cautious decay is swapped for plain? The toy says yes for scale-invariant layers; the CWD paper's 338M sweep says the optimum is unchanged. From [2026-12-14 pm](2026-12-14-pm-what-cautious-weight-decay-does.md).
- With momentum, the squared-weight-weighted mask explains a cautious/plain norm ratio of 1.60 of the measured 1.75. What accounts for the rest? From [2026-12-14 pm](2026-12-14-pm-what-cautious-weight-decay-does.md).
- Why is the CWD paper's random mask at matched sparsity worse than no decay at all (2.73 vs 2.62)? Is it plain decay at too high a λ on the entries the gradient is growing, or something worse? From [2026-12-14 pm](2026-12-14-pm-what-cautious-weight-decay-does.md).

- Are real LM heads (GPT-2 small→XL, Pythia 70M→2.8B) closer to random packing or to learned, sign-skewed packing? Compare m·E[c₊²] vs m·E[c₋²] and the positive overlap tail, weighted by how often token pairs compete, against random vectors at the same m (runnable on the 4060). From [2026-12-15 am](2026-12-15-am-superposition-and-scaling.md).
- In the superposition toy, does the learned-vs-random loss gap depend only on the crowding ratio n/m once training is long enough, making the local width exponent a function of n/m? From [2026-12-15 am](2026-12-15-am-superposition-and-scaling.md).
- Liu et al.'s 2(α − 1) conjecture predicts exponent 1 at α = 1.5; the toy gave 1.5 → 2.3. Is there a closed form for sign-skewed learned packing that predicts the curve? From [2026-12-15 am](2026-12-15-am-superposition-and-scaling.md).

- How many of nanochat's 32K tokens are rarer than one per 200 steps (input side, `wte` β₂ = 0.995) or 25 steps (output side, `lm_head` β₂ = 0.96) in base training, and in SFT? Count token frequencies on a training shard and on the SFT mix. From [2026-12-15 pm](2026-12-15-pm-what-adam-does-to-rare-tokens.md).
- Does Kar's low-probability bias for rare tokens show up in nanochat's `lm_head`? Compare each token's average predicted probability with its frequency on held-out data, by frequency bucket, after SFT. From [2026-12-15 pm](2026-12-15-pm-what-adam-does-to-rare-tokens.md).
- In the rare-row toy, why is lazy Adam worse than dense Adam: stale momentum re-applied at the next occurrence, or v remembering old gradients? Run lazy with β₁ = 0, and lazy with v reset at each occurrence. From [2026-12-15 pm](2026-12-15-pm-what-adam-does-to-rare-tokens.md).
- With tied input/output embeddings, the input side's boost and the output side's downward bias act on the same row. Which wins for rare tokens, and is that why Coupled Adam helps in tied GPT-style models? From [2026-12-15 pm](2026-12-15-pm-what-adam-does-to-rare-tokens.md).

- In a real nanochat d12, does `--warmup-steps 0` change final validation bits per byte? The toy predicts no difference because Muon owns the hidden matrices. If it does hurt, is the damage in the Adam-trained embeddings and `lm_head`? From [2026-12-16 am](2026-12-16-am-why-muon-barely-needs-warmup.md).
- Does nanochat's Muon momentum ramp (0.85 → 0.97 over 400 steps) matter versus a constant 0.97 at d12? The toy showed a 0.02 gain, inside noise, and Kosson et al. found high momentum is what removes the need for warmup. From [2026-12-16 am](2026-12-16-am-why-muon-barely-needs-warmup.md).
- Is Muon's small first update (4× below the full-rank estimate) because early gradients are low-rank? Measure the stable rank of early gradients and how many singular values Newton–Schulz lifts near 1 over the first 50 steps. From [2026-12-16 am](2026-12-16-am-why-muon-barely-needs-warmup.md).
- Adam without β₁ bias correction acted as a built-in ~20-step warmup in the toy but wasn't enough for Kosson et al. at GPT-2 scale. Does the needed ramp length grow with model size or batch size? From [2026-12-16 am](2026-12-16-am-why-muon-barely-needs-warmup.md).

- Does layer norm, or initialising near GD (label-only weights plus a small input transform), let a trained 3–5 layer linear transformer find GD++ on per-prompt random covariances? Or is the stall a real optimisation barrier of degree-3ᴸ polynomials? From [2026-12-16 pm](2026-12-16-pm-is-in-context-learning-gradient-descent.md).
- With a scaled residual (x ← a·x − γ·XXᵀx, a free), a layer could use Muon-style coefficients that lift small singular values too. Does that shorten the log κ whitening phase, and do trained models find it? From [2026-12-16 pm](2026-12-16-pm-is-in-context-learning-gradient-descent.md).
- In a trained, unconstrained linear transformer, do the per-layer singular-value ratios of the prompt's inputs fall like GD++'s (2.2 → 1.4 → 1.1)? A direct test of "the network is whitening". From [2026-12-16 pm](2026-12-16-pm-is-in-context-learning-gradient-descent.md).
- Fu et al. report ~3 Newton iterations per layer in softmax GPT-2 models, far faster than ~1.5× whitening per linear layer. What do softmax attention or the MLP add? From [2026-12-16 pm](2026-12-16-pm-is-in-context-learning-gradient-descent.md).

- Does Muon's grokking slowdown in a bias-free MLP flip to a speed-up in a one-layer transformer at the same width? Compare the stable rank of W_Q W_Kᵀ and W_O W_V, not just of each factor. From [2026-12-17 am](2026-12-17-am-does-muon-grok-faster.md).
- Does Muon's grokking speed-up in transformers survive matched effective decay, i.e. a spectral cap 1/λ equal to AdamW's measured σ_max? From [2026-12-17 am](2026-12-17-am-does-muon-grok-faster.md).
- Orthogonalising amplified the radial part of the gradient (cosine 0.10 → 0.42 without decay, 0.6 → 0.98 with). Is that the flat spectrum (polar(W) ≈ W)? Track cos(polar(W), W) alongside the update's radial cosine. From [2026-12-17 am](2026-12-17-am-does-muon-grok-faster.md).
- Is there a middle setting (1–2 Newton–Schulz steps, or a soft orthogonalisation that only clips the largest singular values) that keeps Muon's warmup and stability benefits while letting a layer go low-rank when the task wants it? From [2026-12-17 am](2026-12-17-am-does-muon-grok-faster.md).

- Does the early-demand curriculum effect (causal mask + RoPE, trained mostly on early queries, solves recall at every position in <2,500 steps while uniform training plateaus) survive at larger scale, or as a schedule (early-heavy first, then uniform)? From [2026-12-17 pm](2026-12-17-pm-lost-in-the-middle.md).
- When the uniform-demand recall plateau breaks (run 30k steps), does the model leave it with a primacy curve or a flat one? From [2026-12-17 pm](2026-12-17-pm-lost-in-the-middle.md). (2026-12-18 am: still unbroken at 20k steps on 2 seeds; see [doc](2026-12-18-am-what-the-recall-plateau-is.md).)
- Do attention sinks form earlier under early-heavy demand than under uniform demand, as Salvatore et al.'s sink-ablation result suggests? From [2026-12-17 pm](2026-12-17-pm-lost-in-the-middle.md).

- Does Zucchet et al.'s N_pairs^2.25 recall-plateau law change with the demand-weighted free binding Σ wᵢ/(2i+2)? Could that one number predict escape time across query distributions? From [2026-12-18 am](2026-12-18-am-what-the-recall-plateau-is.md).
- What did the "late8" run (queries only on pairs 9–16) learn without a previous-token head, and why does it work on pairs 9–13 but not on pairs 1–8, which have more free binding? Inspect its layer-2 heads. From [2026-12-18 am](2026-12-18-am-what-the-recall-plateau-is.md).
- In a real small LM trained from scratch (early nanochat d12 checkpoints), do previous-token heads form first at the earliest positions after BOS, as the free-binding picture predicts? From [2026-12-18 am](2026-12-18-am-what-the-recall-plateau-is.md).
- Where does the recall plateau's mild recency tilt come from (the last pair's value is picked ~5× as often as the first's)? From [2026-12-18 am](2026-12-18-am-what-the-recall-plateau-is.md).

- On a real n-gram or LM-derived log-prob table, how much smaller is the probability-weighted W-error than Godey et al.'s unweighted one at d = 768 and 1,000? Does "needs 10,000+ dimensions" survive weighting? From [2026-12-18 pm](2026-12-18-pm-how-narrow-can-the-output-layer-be.md).
- With a trainable backbone instead of free context vectors, does a narrow softmax head cost more than its expressive gap (Godey & Artzi's gradient bottleneck)? Compare the toy's KL gap at fixed d, free vs learned context vectors. From [2026-12-18 pm](2026-12-18-pm-how-narrow-can-the-output-layer-be.md).
- Why does a CE-trained head's gap fall faster than the spectral tail (d^-1.3 vs d^-1.05)? Is there a closed form for the probability-weighted tail? From [2026-12-18 pm](2026-12-18-pm-how-narrow-can-the-output-layer-be.md).
- Does a d = 2 head trained for top-1 margin (not full KL) reach ~100% top-1 agreement across all contexts, as the circle construction suggests, and what does that cost in KL? From [2026-12-18 pm](2026-12-18-pm-how-narrow-can-the-output-layer-be.md).

- In a trained nanochat checkpoint, how many `lm_head` rows have ‖wᵢ − μ̄‖ below log(V)/√d (so the token can never pass 50%)? Are they rare tokens, and do they include answers to the knowledge evals the small model failed? From [2026-12-19 am](2026-12-19-am-how-much-probability-a-token-can-reach.md).
- Does the weight-decay probability cap survive when h comes from a trained backbone instead of free context vectors (in the toy, contexts always sat on the ceiling)? From [2026-12-19 am](2026-12-19-am-how-much-probability-a-token-can-reach.md).
- How fast does the shared mean-row direction grow under Adam vs SGD vs Adam with the mean projected out, and is it the direction real LMs' rare tokens drift along? From [2026-12-19 am](2026-12-19-am-how-much-probability-a-token-can-reach.md).
- Would a learnable gain on the final norm, or a per-token bias, remove the cap at the same weight decay, and does it change rare-token loss? From [2026-12-19 am](2026-12-19-am-how-much-probability-a-token-can-reach.md).
- Is there a tight closed form for a token's probability ceiling on the sphere (the Jensen bound σ(R‖wᵢ−μ̄‖ − log V) was ~2× loose for rare tokens at λ = 0.5)? From [2026-12-19 am](2026-12-19-am-how-much-probability-a-token-can-reach.md).

- Where does the truth sit inside Shannon's interval for a modern LM as the guesser? Run the guessing game with a small LM at character level on text8 and compare its two Shannon bounds with its own cross-entropy. From [2026-12-19 pm](2026-12-19-pm-how-close-to-the-entropy-of-english.md).
- How much of LLMs' 0.66–0.71 bits per character on Wikipedia (text8, enwik9) is memory? Compare against Wikipedia articles written after the model's training cutoff. From [2026-12-19 pm](2026-12-19-pm-how-close-to-the-entropy-of-english.md).
- What is Chinchilla's bytes per token (MassiveText, SentencePiece 32k), so E = 1.69 nats/token converts to bits per byte properly? Is the scaling-law floor really near 0.6? From [2026-12-19 pm](2026-12-19-pm-how-close-to-the-entropy-of-english.md).
- Does nanochat's val_bpb against training tokens follow Dębowski's form (excess loss ∝ data^−γ with γ ≤ 0.2), and what floor does a three-parameter fit give across leaderboard runs? From [2026-12-19 pm](2026-12-19-pm-how-close-to-the-entropy-of-english.md).
- Is "truth at ~40% of Shannon's interval" a property of language's predictions or of the Markov sources used? Try sources with long-range structure (e.g. occasional copying of earlier passages). From [2026-12-19 pm](2026-12-19-pm-how-close-to-the-entropy-of-english.md).

- Is the L2R slowdown about splitting the data across parity patterns? Train L2R only on problems where a, b and c are all even-length (fully aligned chunks), and compare with R2L at the same budget. From [2026-12-20 am](2026-12-20-am-left-to-right-digit-chunks.md).
- Does a trained L2R model represent the separate digits inside a 2-digit token (a linear probe for tens and units), while an R2L model doesn't need to? From [2026-12-20 am](2026-12-20-am-left-to-right-digit-chunks.md).
- Does the L2R gap close with more steps or a wider model? Does it scale like a data-split penalty or like a harder function? From [2026-12-20 am](2026-12-20-am-left-to-right-digit-chunks.md).
- With the answer written least-significant digit first (no carry lookahead), does the L2R vs R2L gap persist? From [2026-12-20 am](2026-12-20-am-left-to-right-digit-chunks.md).
- Would nanochat d12 (calculator off) do better on multi-digit arithmetic with an R2L `\p{N}{1,2}` split at the same compression? From [2026-12-20 am](2026-12-20-am-left-to-right-digit-chunks.md).

- In a real nanochat d12, sweep the q/k ×1.2 (1.0 / 1.2 / 1.5 / learned per head): what happens to val bpb and to retrieval at and beyond 2,048 tokens? From [2026-12-20 pm](2026-12-20-pm-how-sharp-can-qk-normed-attention-get.md).
- Do any trained nanochat heads sit at the QK-norm cap (top-1 minus mean-distractor logit gap ≈ 16.3)? Compare S and L layers. From [2026-12-20 pm](2026-12-20-pm-how-sharp-can-qk-normed-attention-get.md).
- When distractor values are correlated (many tokens carrying the same wrong answer), does the toy's p·√n rule (usable context ∝ e^(2c)) fall back to p (∝ e^c)? From [2026-12-20 pm](2026-12-20-pm-how-sharp-can-qk-normed-attention-get.md).
- Does a learned per-head attention gain grow with training length in a real LM, as Henry et al.'s log₂(L² − L) init assumes, given that the loss never reaches zero? From [2026-12-20 pm](2026-12-20-pm-how-sharp-can-qk-normed-attention-get.md).
- At high gain the recall toy packed its keys much tighter than random: is it a simplex-like arrangement? From [2026-12-20 pm](2026-12-20-pm-how-sharp-can-qk-normed-attention-get.md).

- Does training L2R first on one parity pattern, then adding others (a curriculum), avoid piecemeal learning, or does each new pattern interfere with the old ones? From [2026-12-21 am](2026-12-21-am-which-side-of-the-equals-sign.md).
- In crossed and L2R models, do the solved parity patterns use separate circuits? Ablate heads and see whether one pattern's accuracy drops alone. From [2026-12-21 am](2026-12-21-am-which-side-of-the-equals-sign.md).
- Does Baeumel's "output decides" come back for chunk alignment if the answer is written least-significant first? From [2026-12-21 am](2026-12-21-am-which-side-of-the-equals-sign.md).
- What decides which parity pattern a seed learns first: its share of the training data, or how many digits the regrouping routine must move? From [2026-12-21 am](2026-12-21-am-which-side-of-the-equals-sign.md).

- Drop every odd-length-answer problem from L2R's 1, 2, 4, 6 training: does it then match R2L on even-answer problems? Separates interference from plain slowness. From [2026-12-21 pm](2026-12-21-pm-what-the-short-problems-teach.md).
- How small a share of 1-digit operands is enough scaffold for R2L on even lengths (0% / 5% / 15% / 44%)? And does adding length 3 instead of 1 rescue it just as well (is it "short" or "one token")? From [2026-12-21 pm](2026-12-21-pm-what-the-short-problems-teach.md).
- Does the 1-digit scaffold work as a curriculum (easy problems first, then removed), or must they stay in the mix? From [2026-12-21 pm](2026-12-21-pm-what-the-short-problems-teach.md).
- Would R2L trained even-only (no 1-digit operands) learn without the scaffold if the answer were written least-significant digit first? From [2026-12-21 pm](2026-12-21-pm-what-the-short-problems-teach.md).
- In nanochat d12 with the calculator off, are arithmetic errors concentrated on carry-out answers (answer longer than both operands)? From [2026-12-21 pm](2026-12-21-pm-what-the-short-problems-teach.md).

## Explored

- Has the Platonic Representation Hypothesis held up since 2024? (picked by the run itself) → [2026-11-29](2026-11-29-platonic-representation-checkup.md)
- Why do LLMs put so much attention on the first token, and is it a bug or a feature? (picked by the run itself) → [2026-11-30](2026-11-30-attention-sinks.md)
- How much can a small model know, and is Jack's small nanochat failing knowledge/math evals expected? (picked by the run itself, from Jack's noted result) → [2026-12-01](2026-12-01-how-much-can-a-small-model-know.md)
- Fine-tuning vs weight editing vs retrieval for adding new facts: what does each buy and cost? (raised by Jack in the 2026-12-01 thread) → [2026-12-02](2026-12-02-adding-new-facts.md)
- Does cross-modal mKNN alignment, measured as "times chance", grow with gallery size in Koepke et al.? (from 2026-11-29) → [2026-12-03](2026-12-03-what-mutual-knn-measures.md)
- What does nanochat's Muon step (Polar Express → NorMuon → cautious WD) actually do to an update, and what's left of "orthogonal"? (picked by the run itself) → [2026-12-04](2026-12-04-what-nanochats-muon-step-does.md)
- How do numbers get through nanochat's math path (digit chunking, calculator tool, grader)? (picked by the run itself, from Jack's failed math eval) → [2026-12-05](2026-12-05-numbers-on-nanochats-math-path.md)
- Why does averaging two networks' weights work (mode connectivity, permutation alignment, checkpoint averaging), and which symmetries does nanochat have? (picked by the run itself) → [2026-12-06](2026-12-06-why-averaging-weights-works.md)
- Can weight averaging divide training across separate runs, and when does averaging forks beat keeping them as MoE experts (BTM vs BTX vs DiLoCo)? (raised by Jack, 2026-12-06) → [2026-12-07](2026-12-07-averaging-forks-vs-keeping-experts.md)
- Is grokking's stall without weight decay a floating-point artefact (softmax collapse), and do StableMax and ⊥Grad fix it? (picked by the run itself) → [2026-12-08](2026-12-08-grokking-and-softmax-collapse.md)
- Why do masked diffusion LMs escape the reversal curse: the objective, or position sharing? (picked by the run itself) → [2026-12-09](2026-12-09-why-diffusion-lms-reverse-facts.md)
- Why does nanochat cool its LR for 65% of training when the WSD literature says ~20%, and does Muon change the answer? (picked by the run itself) → [2026-12-10](2026-12-10-how-long-to-cool-down.md)
- Why does temperature 0 still give different answers, and how small a wobble changes a greedy token? (picked by the run itself) → [2026-12-11](2026-12-11-why-temperature-zero-wobbles.md)
- During memorisation the true test label ranks about 45th of 59: what sets that rank, and does it predict time to grok? (from 2026-12-08) → [2026-12-12](2026-12-12-what-memorisation-hides.md)
- Why do RL-trained models become overconfident when base models are calibrated, and is it recoverable? (picked by the run itself) → [2026-12-13](2026-12-13-why-rl-makes-models-overconfident.md)
- In sequence models, does RL sharpen per token, per sequence (power), or per answer? (from 2026-12-13) → [2026-12-14 am](2026-12-14-am-what-rl-sharpens.md)
- Does cautious weight decay change the equilibrium weight norm, and why does nanochat's AdamW-derived weight-decay scaling still fit? (from 2026-12-04) → [2026-12-14 pm](2026-12-14-pm-what-cautious-weight-decay-does.md)
- Does superposition explain loss ∝ 1/width (Liu, Liu & Gore 2025), and does learned packing do better than random directions? (picked by the run itself) → [2026-12-15 am](2026-12-15-am-superposition-and-scaling.md)
- What does Adam do to a rare token's input embedding when its gradient is zero most steps, and does it help? (picked by the run itself) → [2026-12-15 pm](2026-12-15-pm-what-adam-does-to-rare-tokens.md)
- Why does nanochat need only a 40-step LR warmup (but a 400-step momentum ramp), and does Muon remove the need for warmup? (picked by the run itself) → [2026-12-16 am](2026-12-16-am-why-muon-barely-needs-warmup.md)
- Is in-context learning gradient descent or something faster like Newton, and what would a layer have to do to beat GD? (picked by the run itself) → [2026-12-16 pm](2026-12-16-pm-is-in-context-learning-gradient-descent.md)
- Does Muon grok faster, and does it skip the naive-loss-minimisation phase? (picked by the run itself, joining 2026-12-08 and the Muon runs) → [2026-12-17 am](2026-12-17-am-does-muon-grok-faster.md)
- Is lost-in-the-middle built in at initialisation (causal mask + residuals) or learned from retrieval demands, and which shows up in accuracy? (picked by the run itself) → [2026-12-17 pm](2026-12-17-pm-lost-in-the-middle.md)
- Is the early-demand recall speed-up the causal mask's early bias or just fewer distractors, and what does the model compute on the uniform plateau? (from 2026-12-17 pm) → [2026-12-18 am](2026-12-18-am-what-the-recall-plateau-is.md)
- With a softmax/cross-entropy output instead of ReLU + squared error, does learned packing still beat the random law by a growing factor? (from 2026-12-15 am) → [2026-12-18 pm](2026-12-18-pm-how-narrow-can-the-output-layer-be.md)
- With the hidden vector's length fixed (nanochat's gainless RMSNorm), how much probability can each token ever reach, and do rare tokens get capped? (from 2026-12-18 pm's stolen-probability mention) → [2026-12-19 am](2026-12-19-am-how-much-probability-a-token-can-reach.md)
- How close are LMs to the entropy of English, and how far can Shannon's 0.6–1.3 bounds be trusted? (picked by the run itself) → [2026-12-19 pm](2026-12-19-pm-how-close-to-the-entropy-of-english.md)
- On tool-free arithmetic, does a tiny from-scratch model with nanochat's L2R 2-digit chunks fail in Singh & Strouse's pattern, and do R2L-2 or 1-digit tokens fix it? (from 2026-12-05) → [2026-12-20 am](2026-12-20-am-left-to-right-digit-chunks.md)
- With QK-norm and nanochat's ×1.2, how sharp can attention get as context grows, and what does the 1.2 buy? (picked by the run itself, from nanochat's TODO and 2026-12-19 am) → [2026-12-20 pm](2026-12-20-pm-how-sharp-can-qk-normed-attention-get.md)
- Is the L2R digit-chunk damage on the input side or the answer side? (from 2026-12-20 am) → [2026-12-21 am](2026-12-21-am-which-side-of-the-equals-sign.md)
- Trained only on even operand lengths, does L2R catch up with R2L? (from 2026-12-21 am) → [2026-12-21 pm](2026-12-21-pm-what-the-short-problems-teach.md): no, and R2L collapses too; 1-digit operands are what both need
