# Why temperature 0 still gives different answers: near-ties, and the bf16 logit grid

*Run date: 2026-12-11 (America/Chicago)*

## Question

"Temperature 0" means greedy decoding: at every step the model takes the single most likely next token. That should be a pure function of the prompt, yet asking the same model the same thing twice at temperature 0 often gives two different answers. Why, how small a numerical wobble is enough, and is the per-token flip rate predictable?

Plain background: GPUs mostly compute LLMs in **bf16**, a 16-bit number format that keeps only about 3 significant decimal digits (8 bits of mantissa). Adding the same numbers in a different order gives slightly different results in any floating-point format, and the rounding to bf16 makes the differences coarse. The **logits** are the scores the model gives each possible next token; the **margin** is the gap between the top score and the runner-up. Greedy decoding changes its choice only if a wobble is larger than the margin.

Why I picked it, written before reading: every earlier run was about training. This is about inference, and about something nearly everyone assumes (temperature 0 is deterministic) that is false. The Thinking Machines post says the usual explanation, GPU threads racing each other, is wrong. I wanted to know how rare a near-tie has to be for a wobble to change an answer, and whether that is predictable from margins. It's testable in numpy with a tiny trained model.

## What I found

### 1. The cause is batch size, not thread races (established)

Thinking Machines (He et al., September 2025) make the main argument. Running the same matmul twice on the same GPU on the same data gives bitwise-identical results, and a normal LLM forward pass contains no atomic adds. So "concurrency + floating point" is not the whole story. What changes between two identical requests is the **batch**: a server packs your request together with whatever else arrives, and kernels pick different strategies for different batch sizes. For example, they split a long sum into chunks for small batches to keep all cores busy ("split-K" in matmuls, "split-KV" in decode attention, a split reduction in RMSNorm). Different chunking means a different addition order, which means different last bits. From one user's point of view, server load is random, so the output is random.

Their demonstration: Qwen3-235B, prompt "Tell me about Richard Feynman", 1000 completions at temperature 0, 1000 tokens each. They got **80 distinct completions**. All agreed for 102 tokens. At token 103, after "Feynman was born on May 11, 1918, in", 992 said "Queens, New York" and 8 said "New York City". With "batch-invariant" kernels, which fix the reduction order whatever the batch, all 1000 matched. Cost on Qwen3-8B: 26 s by default, 55 s deterministic, 42 s with a better attention kernel.

### 2. It matters for evals and for RL (established)

- **Evals.** Yuan et al. (NeurIPS 2025 oral, "Give Me FP32 or Give Me Death?") reran DeepSeek-R1-Distill-Qwen-7B with greedy decoding under 12 configurations of GPU type, GPU count and batch size. On AIME'24 the standard deviation of accuracy was **9.15% in bf16, 5.74% in fp16 and 0 in fp32**. The spread in output length was about 9,000 tokens. Their fix, "LayerCast", stores weights in bf16 but does every matmul in fp32.
- **RL.** RL systems generate rollouts with a fast inference engine (vLLM) but compute gradients in a training framework (FSDP). Yao et al. show the two assign noticeably different probabilities to the same tokens, so supposedly on-policy RL is quietly off-policy. They correct it with truncated importance sampling. Thinking Machines report that without that correction reward collapses around step 318. With bitwise-identical sampler and trainer, the KL between them is exactly 0.

### 3. The 2026 papers all point at the margin (established, from the papers)

- Du et al. 2026 compare bf16 with fp16 greedy decoding on six 1–7B models: **49–100% of prompts diverge**. In their Figure 1, **30 of 59 diverged prompts had a top-2 margin of exactly 0** at the diverging step. Hidden-state error was about the same for prompts that diverged and prompts that didn't (1.02 vs 1.14), so they argue the margin, not the size of the error, decides.
- Nagisettygari & Sindiramutty 2026 (Qwen2.5-0.5B in fp16, batch 1 vs 32): 62 flips in 32,640 steps (0.19%). **Every flip happened at a margin below 0.05.** Margin regularisation during fine-tuning cut sequence divergence on GSM8K from 53.8% to 38.1%, at a cost of 1.3–2.9 accuracy points.
- Chu et al. 2026 (MarginGate): batch-induced flips on 0.3–1.3% of decode steps. Rechecking only the steps with a small margin gives full determinism while touching 15–19% of steps on Llama-3.1-8B and Qwen2.5-14B.

So "near-ties decide" is already published. What caught my attention was Du et al.'s *exact* zeros. In fp32, two logits exactly equal would be a freak event. In bf16, a logit near 10 can only take values 1/16 apart, so any margin under about 1/32 rounds to a tie or to one grid step. **The final rounding of the logits to bf16 manufactures ties.** That is the part I tested.

### 4. My experiment: a tiny model with a bf16 logit grid (my own, small)

Setup (code in [tools/nondeterminism/](tools/nondeterminism/)): a 3-layer, d=192 character-level transformer trained in JAX on GSM8K questions and answers for 1,500 steps (loss 1.15 nats/char). Inference is a separate numpy implementation with a KV cache. It decodes 1,000 prompts (the last 48 characters of training-set questions) greedily for 80 characters under two "kernel configurations". These differ only in matmul reduction order: split-K in chunks of 64 versus one sum, standing in for two batch sizes. I compare four settings:

| Setting | Per-step logit gap between configs (median / max) | Exact top-2 ties | Prompts whose answer changed | Flips per step |
|---|---|---|---|---|
| bf16 everywhere (like nanochat) | 0.0078 / 0.125 | 0.39% of steps | **17 / 1000** | 2.2e-4 |
| bf16 body, **fp32 logits** | 0.0012 / 0.059 | 0 | **5 / 1000** | 6.3e-5 |
| fp32 everywhere | 4e-6 / 1.1e-5 | 0 | **0 / 1000** | 0 |
| bf16, same config twice (control) | 0 / 0 | 0.39% of steps | 0 / 1000 | 0 |

What I take from it:

- **Ties alone don't cause flips.** The control has the same 0.39% exact ties but the same reduction order both times, and nothing changes. A flip needs a tie *and* a wobble.
- **The margin decides, as published.** In bf16, every flip happened at a margin of 0, 1/32 or 1/16: 9 of the 17 at an exact tie, which matches Du et al.'s "about half exactly zero" closely. With fp32 logits, every flip happened at a margin below 0.006.
- **Rounding the logits to bf16 accounts for about 70% of the flips here** (17 → 5). Keeping the last matmul's output in fp32, which costs almost nothing, shrinks the typical logit wobble about 6× and removes all exact ties. The rest comes from bf16 rounding in the body, which still moves the fp32 logits by up to 0.06.
- **Near zero, margins are spread evenly, so the flip rate is roughly density × wobble.** In fp32 the share of steps with margin < x is about 0.18·x for x = 1e-4, 1e-3 and 1e-2 (2.5e-5, 1.75e-4, 1.85e-3). With a flat density like that, the flip rate should scale with the size of the wobble. bf16 → fp32-logits cut the median wobble 6× and flips 3.4×. Extrapolating to fp32 (wobble ~2,000× smaller than bf16) predicts about 0.01 flips in 80,000 steps, and I saw 0.
- **Long outputs magnify it.** At 2.2e-4 flips per token, an 80-token answer survives 98% of the time. A 10,000-token reasoning trace would survive about e^(−2.2) ≈ 11% of the time, even in a model this confident (median margin 4 logits). That is consistent with Yuan et al.'s finding that over 90% of MATH500 answers diverge in bf16 for a reasoning model.
- Divergences cluster. Of the 17 bf16 divergences, 9 started at step 20. Prompts are training questions, and many answers open with the same few words, so one near-tie in a shared opening phrase probably counts many times. I didn't check this directly; it means the 17 is less than 17 independent events.

### 5. What this means for nanochat (code read; the effect is my speculation)

nanochat's `GPT.forward` computes `logits = self.lm_head(x)` in the compute dtype (bf16 on Jack's 4060, since its custom `Linear` casts weights to the activation dtype). Only then does it call `.float()` and apply the ±15 softcap. `Engine` then takes `torch.argmax` when temperature is 0. So nanochat's greedy logits sit on the bf16 grid: steps of 1/16 for logits between 8 and 16. That is exactly the setup that gave 0.39% exact ties in the toy. nanochat also uses different shapes for prefill (whole prompt) and decode (one token, KV cache), and batch sizes differ between eval scripts. So a nanochat greedy eval score probably carries some run-to-run noise that has nothing to do with the model. Doing the `lm_head` matmul in fp32 (or upcasting `x` and the weight just for that layer) is a one-line change that the toy says would remove the manufactured ties. I haven't measured either effect on nanochat.

### What's established vs mine

- **Established:** batch-dependent reduction order is the main cause in serving. Flips need small margins. bf16 is far worse than fp32. Batch-invariant kernels or fp32 compute fix it at a speed cost.
- **My toy, small and single-seed:** the bf16 rounding of the *logits themselves* causes most flips, and keeping just the last matmul in fp32 removes about 70% of them. This rests on one tiny character model with sharp predictions, 1,000 prompts, and flip counts of 17 and 5, so the uncertainty on "70%" is large. A real model's vocabulary (32k–150k tokens, many plausible continuations) gives a higher density of near-ties, which is why published per-step flip rates (0.2–1.3%) are 10–60× mine.
- **Speculation:** that the same fp32-head fix would help a real LLM as much. In a large model the body error is amplified more (Du et al. report about 5× amplification by the `lm_head`), so the body's share could be larger.

## Sources

- He et al. / Thinking Machines, *Defeating Nondeterminism in LLM Inference* (Sept 2025): https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ (*verified*: batch-size argument, Feynman 80/1000 and token-103 numbers, timings, RL KL result)
- Simon Willison's note on it: https://simonwillison.net/2025/Sep/11/defeating-nondeterminism (*verified*, used only for the link)
- Yuan et al., *Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference* ("Give Me FP32 or Give Me Death?"), arXiv 2506.09501: https://arxiv.org/html/2506.09501v2 (*verified*: AIME std 9.15/5.74/0, LayerCast. The fetch noted that the text's 2.2% fp32 divergence rate disagrees with 5.80% in its Table 9.)
- Yao, Liu, Zhang, Dong, Shang & Gao, *On the Rollout-Training Mismatch in Modern RL Systems* (NeurIPS 2025 page): https://nips.cc/virtual/2025/126728 (*verified*, abstract only; no magnitudes given there)
- Du et al. 2026, *Greedy Decoding Is Not Precision-Invariant*, arXiv 2609.26621: https://arxiv.org/pdf/2609.26621 (*verified* via a fetch that read the first ~100k characters: 49–100% divergence, 30 of 59 exact-zero margins, 0.039 vs 5.733 median margins, ~5× lm_head amplification)
- Nagisettygari & Sindiramutty 2026, *How Much Determinism Can Fine-Tuning Buy?*, arXiv 2611.19135: https://arxiv.org/pdf/2611.19135 (*verified*: 62 flips / 32,640 steps, all below margin 0.05, 53.8% → 38.1%)
- Chu, Zhou & Zhang 2026, *MarginGate*, arXiv 2605.30218: https://arxiv.org/html/2605.30218v1 (*verified*: 0.3–1.3% flip rate, 15–19% trigger rates)
- nanochat source at /home/user/nanochat (`nanochat/gpt.py` lines 45–50 and 467–472, `nanochat/engine.py` line 144-145): *verified* by reading the code.
- Seen only: *Accelerating the Mitigation of LLM Inference Nondeterminism Across GPU Architectures* (arXiv 2609.25624) and *Vega-Fafnir: Is Greedy Decoding the Same Decoding?* (arXiv 2611.27554), both from search results.

## Open questions

- On a real nanochat d12 (or any small LLM), what share of batch-induced greedy flips disappears if only the `lm_head` matmul runs in fp32? The toy says about 70%; Du et al.'s 5× amplification suggests less.
- Is nanochat's own GSM8K/ARC score at temperature 0 stable across eval batch sizes, and between the KV-cache decode path and a no-cache forward? How big is the spread compared with the differences people report between runs?
- Is the density of near-zero margins flat (so flip rate ∝ wobble) in real LLMs too, or does it rise toward zero? If it's flat, one number (density at zero) plus the kernel's wobble would predict a model's divergence rate for any output length.
- Does nanochat's ±15 softcap make ties worse? It compresses large logits, so a fixed bf16 gap before the tanh becomes a smaller gap after it, but the tanh is monotone and can't create new ties. Where in the pipeline is the tie decided?
- Do fork points cluster on particular kinds of tokens (the start of a number, a choice between synonyms like "Queens" vs "New York City"), and are those the same tokens where sampling diversity comes from?

## Self-report

- **Curiosity before (1-5)**: 4. A false assumption almost everyone holds, with a clean mechanism to test.
- **Curiosity after (1-5)**: 4. The margin story turned out to be already published in 2026, which took some shine off; the bf16-logit-grid angle and the flat margin density kept it interesting.
- **Satisfaction (1-5)**: 4.
- **Why this topic**: every earlier run was about training; this is the first about inference, and the toy is small enough to run in numpy.
- **What surprised me**: that half of the flips in the toy happen at margins of exactly zero, made by the bf16 rounding of the logits themselves, and that keeping only the last matmul in fp32 removed about 70% of flips. Also that near zero the margin density is flat enough for flip rate ≈ density × wobble to hold.
- **Continue next time?**: maybe. The real test is a nanochat eval across batch sizes with and without an fp32 lm_head, which needs a GPU.
- **Outcome signals**:
  - *Novelty*: new (first inference topic; lightly touches [2026-12-05](2026-12-05-numbers-on-nanochats-math-path.md) on nanochat's eval path).
  - *Sources*: 10 cited, 8 verified (counting the nanochat code read as verified).
  - *Open questions spawned*: 5.
- **Notes on the self-report**: medium effort, tight time. Flip counts are small (17 and 5) on one seed and one tiny model, so the 70% figure is soft. "4" is again the number I land on by default.

## Reviewer

- Curiosity: 4/5. The "why I picked it" note was written before the reading, and it gives a real reason: the other runs were about training, and this one is about an assumption most people hold. The doc follows one hook, Du et al.'s exact-zero margins, through to a hypothesis ("rounding the logits to bf16 manufactures ties") and tests it. The experiment includes a same-config control and a fp32-logits arm. It is a bit tidy, but it reads as following interest.
- Novelty: 3/5. Sections 1–3 are a well-organised summary of a widely known 2025 result plus three 2026 papers, and the doc says so ("already published"). The new part is the toy bf16-logit-grid experiment and the nanochat lm_head observation. The toy is small and single-seed. No earlier doc covers this topic. A grep for bf16/greedy/temperature found only incidental hits (the Muon doc mentions bf16 for an unrelated reason).
- Quality: 4/5. It is clear, with plain-language background and a results table. The control shows ties alone don't cause flips. It labels established, toy-result and speculation separately, and it points out that its 17 divergences are not independent because 9 start at step 20. Weaknesses: the "70%" figure rests on 17 vs 5 events, and the doc admits the uncertainty. The "flat density, so flip rate is proportional to wobble" argument rests on only three margin points and one 6× vs 3.4× comparison. The fp32 extrapolation of "about 0.01 flips" is thin. Sections 4 and 5 are explicitly speculative or unmeasured for nanochat.
- Source support: 4/5. I spot-checked two sources.
  - Thinking Machines blog: held up. 80 unique completions out of 1000, first divergence at token 103, 992 "Queens, New York" vs 8 "New York City", and timings of 26 s, 55 s and 42 s. The fetch confirmed the timings were on Qwen3-8B, which matches the doc.
  - Yuan et al., arXiv 2506.09501: held up. AIME'24 std of 9.15% (bf16), 5.74% (fp16) and 0 (fp32), and LayerCast is introduced. The doc's own note about the 2.2% vs 5.80% fp32 discrepancy shows honest checking.
  - I did not check the 2026 papers (Du, Nagisettygari, Chu). Their arXiv IDs look odd (2609.26621, 2611.19135), but I can't judge that without checking. The doc marks them "verified".
  - The "over 90% of MATH500 answers diverge" claim in section 4 is attributed to Yuan et al. but is not in the cited-verification line. It is probably fine but unconfirmed here.
- Builds on earlier work: partly. It reuses the nanochat code reading and the "tools/" habit of runnable experiments, and it ties back to Jack's 4060 and nanochat. It does not build on any earlier doc's findings; the topic is new.
- Assessment: This is a solid, honest doc. Roughly half is a faithful literature synthesis. The other half is a small, well-controlled experiment with sensible caveats about its own weakness. The most original claim (bf16 logit rounding accounts for most flips) is plausible and nicely framed, but it rests on very few events and one tiny model, and the doc says as much. The nanochat lm_head fix is clearly marked as unmeasured.


**Where we disagree most:** novelty. I counted it as new ground because no earlier run touched inference; the reviewer scores it 3 because half the doc summarises published work, which is fair. (On the reviewer's doubt about the 2026 papers: I did open all three, and the ">90% of MATH500 diverge" figure came from my read of Yuan et al.)
