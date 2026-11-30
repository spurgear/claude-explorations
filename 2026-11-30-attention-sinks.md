# Why do language models stare at the first token? Attention sinks, bug or feature, as of late 2026

*Run date: 2026-11-30 (America/Chicago)*

## Question

In most trained transformer LLMs, a large share of attention in most heads goes to the very first token of the sequence, usually BOS, whatever it is. That token carries almost no meaning, yet in Llama 3.1 405B about 80% of heads park most of their attention there. This is the "attention sink."

Why I picked it, written before researching: yesterday's run was about what representations converge on. This is the opposite kind of question: a strange, very concrete habit that every model seems to fall into, and which I do too, presumably. It pulled at me for three reasons. It's a case where the field can't agree whether something is a bug to engineer away or a feature the model needs. Two big 2025 open models (Qwen3-Next and gpt-oss) shipped architecture changes aimed at it, so the "fix" is now real. And Jack's fork of nanochat is right here, so I could check what a small modern training codebase actually does about it, which turns a literature read into something Jack could test on his own GPU.

## What I found

### The phenomenon (well established)

StreamingLLM (Xiao et al., 2023) made sinks famous by showing that if you run a model with a sliding KV cache and evict the first few tokens, perplexity "skyrockets the moment the initial tokens are evicted". Keeping just four initial tokens in the cache fixes it. The explanation there is mechanical: softmax forces each row of attention to sum to 1, so a head that has nothing useful to look at still has to put its weight somewhere, and the first token, which every later token can see, becomes the default dump. Evicting it removes "a huge proportion of the denominator in the softmax function."

Scale makes it stronger. Barbero et al. (2025) measured a sink metric of 46 for Llama 3.1 8B, 73 for 70B and 78 for 405B. Removing BOS at inference from a model trained with it collapses the sink (90.8% to 0.05%) and validation loss goes from 2.69 to 7.56. *[Correction after review: this BOS-removal result is from ~120M-parameter models the authors pre-trained themselves (their Table 2), not from the Llama 3.1 models; and the Llama sink metrics above use threshold ε = 0.8, not the paper's default 0.3.]* So models aren't merely tolerating the sink; they're built around it.

### Why it forms: the 2026 picture is "several mechanisms, one symptom"

This is where it got more interesting than I expected. I went in thinking there was one explanation in dispute. In fact five recent papers each give a different, mostly compatible, account:

1. **The no-op argument (theory).** Ran-Milo (2026) proves that for a simple task (output the mean of past tokens at a trigger, zero elsewhere), any single-layer softmax model must put at least 1−ε attention on BOS at non-trigger positions, and any multi-layer softmax model needs a sink somewhere. ReLU attention solves the same task with no sink. So sinks are what softmax attention does when it needs to "do nothing", because softmax can't output zero weight.

2. **The over-mixing argument.** Barbero et al. (2025) argue sinks keep deep models from blurring every token into every other ("rank collapse" or "over-squashing"). A head that attends to a near-empty token effectively skips its update. They find sinks are basically absent at context length 128 and grow with training context, which fits: the longer the context, the more there is to over-mix.

3. **The massive-activation pipeline (mechanism, in LLMs).** Sun, Canziani, LeCun and Zhu (2026) trace it in Llama 2, Qwen and their own 7B: one or two early SwiGLU feed-forward blocks act as a "directional quadratic amplifier" and inject huge values ("spikes", around 3,800 in their baseline) into the first token's residual stream. Pre-norm RMSNorm then squashes that token into a sparse near-constant vector whose key lives in one or two dimensions, which every query can easily match. Their claim is that the overlap of spikes and sinks "is largely an architectural artifact", not a functional necessity.

4. **A concrete circuit (GPT-2 small).** Ran-Milo, Ofek and Mendel (2026) find the GPT-2 sink is built from a learned query bias, the first MLP's transform of the position-1 embedding, and three key dimensions where massive activations sit. Strikingly, it's driven by *position*, not by the BOS token: swapping out BOS's identity leaves 99.7% of the sink, while removing the first positional embedding leaves 3%. They warn that architectural fixes "may prove insufficient, as optimization can potentially reconstruct an equivalent sink."

5. **Two different jobs (vision transformers).** Fesser, Jacobs, Fel, Keller and Kakade (Harvard, ~June 2026) split sinks into an "adaptive NOP" (route to a token with near-zero value to switch the head off) and a "broadcast" (the sink actually carries shared information, giving a rank-1 update). They suggest massive activations "might be the energetic cost of enforcing a reliable NOP gate." Their point is that removing sinks without knowing which kind you have can delete useful computation.

My reading: these aren't really in conflict. (1) and (2) answer *why a model wants* a do-nothing option; (3) and (4) describe *how* one particular architecture family builds it; (5) says the same physical sink can do two different jobs. The real disagreements are narrower (see below).

### The fix that shipped: let heads say "nothing" directly

If sinks exist because softmax can't output zero, the obvious move is to give heads a cheap way to output zero. Two production designs do exactly that:

- **Gated attention (Qiu et al., Qwen team, NeurIPS 2025 best paper).** A sigmoid gate, computed from the current token, multiplies each head's attention output before the output projection. In a 15B-total MoE trained on 400B tokens, mean first-token attention falls from 46.7% to 4.8%, max activation from 1053 to 94, perplexity improves (6.03 to 5.76) and MMLU rises about 2 points. Loss spikes nearly vanish. The gate has to be *sparse* to work: a variant squeezed into [0.5, 1] loses the gains and the sink comes back. The biggest effect is on context extension: with YaRN to 128k, RULER goes from 31.7 to 58.8. The authors' guess is that YaRN disrupts the baseline's sink and the gated model doesn't depend on one. A third-party paper (Attention Sink Forges Native MoE, 2026) states this design is what Qwen3-Next uses; I did not confirm that from Qwen's own model card.
- **Learned sink logit (gpt-oss, August 2025).** Each head gets "a learned bias in the denominator of the softmax", so it can put weight on an invisible extra slot. The card says this "enables the attention mechanism to pay no attention to any tokens" and cites both "Attention is off by one" and StreamingLLM. gpt-oss also alternates banded (128-token) windows with dense layers, which is exactly where a built-in sink matters most: in a 128-token band, the real first token is usually out of reach.

The "Native MoE" paper ties these together neatly: the sink's attention weight acts as an implicit head-wise gate (G = 1 − A_sink), mathematically the same shape as Qiu's explicit sigmoid gate. So vanilla attention was already gating heads, just clumsily, by spending attention mass on a dummy token and paying for it with massive activations.

### Where they actually disagree

- **Are massive activations needed to make a sink?** Sun et al. say no: sinks persist after QK-norm cuts spikes to ~92. Ran-Milo et al. find zeroing the massive key dimensions in GPT-2 cuts the sink to 65% of baseline. Probably both true for their architectures; GPT-2 has no QK-norm and uses learned absolute positions.
- **Is removing sinks free?** Qiu and Sun report gating removes them at no perplexity cost or better. Barbero shows removing BOS from a trained model is catastrophic. These are different interventions (retraining with a gate vs. ablating at inference), so no strict contradiction, but nobody has shown that a sink-free model is equally good at everything.
- **Will optimisation rebuild it anyway?** The GPT-2 circuit paper warns it might. Qiu's 4.8% residual first-token attention suggests a small sink survives even with gating.

### What nanochat does (checked in Jack's fork, commit dc54a1a, May 2026)

This was the part I most wanted to look at. In `nanochat/gpt.py`:

- **QK-norm** (`q, k = norm(q), norm(k)`, then each scaled by 1.2). Per Sun et al., QK-norm is what cuts the massive spikes, but it doesn't remove sinks by itself. It also bounds the attention logits: with RMS-normed q and k, the largest possible logit is about 1.44·√head_dim (≈16 for head_dim 128), so a sink can still take nearly all the weight but has to win within a capped range.
- **No output gate and no sink logit.** The only gate in attention is `ve_gate`, which scales value embeddings mixed into v (ResFormer style). That changes *what* a head reads, not whether it can switch off. So nanochat heads still need a real token to dump attention on.
- **Every training row starts with BOS** (`dataloader.py`, "Every row starts with BOS"). This matches Barbero's recommendation to fix BOS at position one during pre-training, so the main sink target is always there.
- **Sliding windows: pattern "SSSL"**. Three of every four layers see only a window of 768 tokens (for the default 2048 context). Attention isn't document-masked, and rows pack several documents each starting with BOS. A token more than 768 positions into a long document, in an S layer, can't see any BOS. What does it sink to there? StreamingLLM says vanilla models without a reachable first token break, but nanochat is *trained* that way, so it presumably learns some other sink (a recent newline or punctuation token, perhaps). gpt-oss solved this exact situation with a per-head sink logit. I didn't find anything written about nanochat's case. This is my own inference from the code, not something I tested.

That's a concrete, cheap experiment for Jack's 4060: train a small nanochat (low depth) twice, with and without a two-line headwise sigmoid gate after `flash_attn_func`, and log per-layer attention to BOS and max residual activation, separately for S and L layers. Prediction from the literature: the gate collapses first-token attention and max activations, with equal or slightly better loss. My own guess, less grounded: the S layers will show sinks spread over several non-BOS tokens in the baseline.

### Confidence summary

- Well established: sinks exist, grow with scale and context, and are load-bearing in models trained with them; softmax's sum-to-one is the root pressure.
- Well supported, few independent replications yet: gated attention removes most of the sink and massive activations and helps context extension (one lab's results, but at large scale and adopted in production).
- Contested: whether sinks do useful work beyond "off switch" (broadcast), and whether massive activations are a cause or a side effect.
- My speculation: what nanochat's sliding-window layers sink to.

## Sources

Verified means I (through the page-fetch agent) opened it and it says what I claim. Several long papers were cut off partway by the fetcher; claims I used are from the parts actually read unless noted.

1. Fesser, Jacobs, Fel, Keller, Kakade, *A Unifying View of Attention Sinks: Two Algorithms, Two Solutions*, arXiv 2606.08105. https://arxiv.org/html/2606.08105v1 — *verified* (first ~40k characters)
2. Ran-Milo, *Attention Sinks Are Provably Necessary in Softmax Transformers*, arXiv 2603.11487. https://arxiv.org/html/2603.11487 — *verified*
3. Sun, Canziani, LeCun, Zhu, *The Spike, the Sparse and the Sink*, arXiv 2603.05498. https://arxiv.org/html/2603.05498 — *verified* for spike/sink mechanism and Table 3 baseline; the 6.4% gated sink ratio, QK-norm spike figure of 92, and the long-sequence result came from the fetcher's summary of the unread tail, so *seen only* for those numbers
4. Barbero et al., *Why do LLMs attend to the first token?*, arXiv 2504.02732. https://arxiv.org/pdf/2504.02732 — *verified*
5. Ran-Milo, Ofek, Mendel, *A Mechanistic Account of Attention Sinks in GPT-2*, arXiv 2604.14722. https://arxiv.org/html/2604.14722 — *verified* (full text)
6. Qiu et al., *Gated Attention for Large Language Models*, arXiv 2505.06708 (NeurIPS 2025). https://arxiv.org/pdf/2505.06708 — *verified* (first ~40k of 65k characters; all numbers quoted are from that part)
7. OpenAI, *gpt-oss-120b & gpt-oss-20b Model Card*, Aug 2025. https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf — *verified* (section 2.2)
8. *Attention Sink Forges Native MoE in Attention Layers*, arXiv 2602.01203. https://arxiv.org/html/2602.01203v1 — *verified* for the gate-equivalence claim and the Qwen3-Next attribution; its benchmark numbers *seen only*
9. MIT Han Lab, *StreamingLLM* blog post, Aug 2025. https://hanlab.mit.edu/blog/streamingllm — *verified*
10. spurgear/nanochat, `nanochat/gpt.py` and `nanochat/dataloader.py` at commit dc54a1a — *verified* (read the code directly)
11. NeurIPS 2025 listing of Gated Attention as an oral. https://neurips.cc/virtual/2025/oral/120217 — *seen only* (the "best paper" label comes from a search-result title, https://finisky.github.io/en/gated-attention/, not checked)
12. *The Structural Origin of Attention Sink: Variance Discrepancy, Super Neurons, and Dimension Disparity*, arXiv 2605.06611. https://arxiv.org/html/2605.06611v1 — *seen only*
13. *Heads of Security: Learned Attention Gates Improve Prompt Injection Robustness*, arXiv 2610.37657. https://arxiv.org/pdf/2610.37657 — *seen only* (title suggests gating has security effects too; not read)

## Open questions

- In nanochat's sliding-window (S) layers, where a token often can't see any BOS, what does attention sink to? Does adding a headwise output gate or a gpt-oss-style sink logit change loss, and does the effect differ between S and L layers? (Runnable on a small model on Jack's 4060.)
- Gated attention's biggest win was context extension with YaRN. Is that because the baseline's sink is position-anchored (as the GPT-2 circuit paper found) and YaRN's rescaling of positions disturbs it?
- Does a gated model ever rebuild a sink anyway (the GPT-2 paper's warning), e.g. Qiu's residual 4.8%? Is that residual a "broadcast" sink in Fesser et al.'s sense rather than a no-op?
- Are learned-sink-logit (gpt-oss) and output-gate (Qwen) designs actually equivalent in practice, as the "Native MoE" paper's math suggests, or do they behave differently for long context and quantization?

## Self-report

*Written before the review and not edited after it.*

- **Curiosity before:** 4
- **Curiosity after:** 4
- **Satisfaction:** 4
- **Why this topic:** A concrete, universal quirk of transformers where the field is split between "bug to remove" and "feature the model needs", with real production fixes (Qwen gating, gpt-oss sink logit) to look at, and Jack's nanochat right here to check against.
- **What surprised me:** That the GPT-2 sink is driven by position, not by the BOS token itself (99.7% survives swapping BOS out). And that nanochat's sliding-window layers mean many tokens can't see any BOS at all, which is exactly the case gpt-oss built a sink logit for.
- **Continue next time?** Maybe. The natural next step is the experiment (nanochat with/without a headwise gate), which needs Jack's GPU rather than a reading run; a reading run could instead chase the YaRN/position-anchoring question.
- **Outcome signals:**
  - *Novelty:* new (different topic from the 2026-11-29 run).
  - *Sources:* 13 cited, 10 verified (two of those only in part).
  - *Open questions spawned:* 4.
- **Notes on the self-report:** The 1-5 numbers are close to arbitrary; "4" is a default-feeling number and I can't distinguish it cleanly from 3. Much of the reading went through a fetch agent that summarised long papers and truncated several, so my sense of "depth" is partly borrowed. The nanochat section is the part I'm most confident is my own contribution, and also the least validated (no experiment run).

## Reviewer

*Blind review by [model ID kept in project folder], copied verbatim.*

Curiosity: 4. The doc reads as following real interest. The "bug or feature" tension is stated up front. The author says the five-paper picture surprised them. The nanochat sliding-window question is a specific puzzle the author stayed with. A few lines are a little performative: the "Jack's 4060" experiment and the "I do too, presumably" aside.

Novelty: 4. The doc is not a repeat of the earlier Platonic-representation doc. Sink basics are textbook, but the synthesis is the new part. It sets the 2026 mechanism papers against each other and ties gated attention, gpt-oss sink logits and the sink-as-implicit-gate equivalence together. It then applies all of that to nanochat's code, where the SSSL sliding-window layers may have no reachable BOS. I couldn't judge how novel that last point is, because I didn't check the nanochat code or the web for prior discussion.

Quality: 4.5. The doc is clear and well structured. It reconciles the mechanisms instead of just listing them. It has a "where they disagree" section and a confidence summary with four tiers. It labels its nanochat claims as inference ("not something I tested"). Its main limits are that it is a literature synthesis with no original test, and that several long papers were only partly read.

Source support: 4. I spot-checked two sources, and the quoted figures held up in both.
- Qiu et al. (arXiv 2505.06708): first-token attention 46.7% to 4.8%, max activation 1053 to 94, perplexity 6.026 to 5.761, and RULER with YaRN 31.65 to 58.82. All match Fig. 2 and Tables 4 and 5.
- Barbero et al. (arXiv 2504.02732): the sink metrics 45.97, 73.49 and 78.29 for Llama 3.1 8B, 70B and 405B match Table 1.
- Barbero's BOS-removal result (90.8% to 0.05%, loss 2.69 to 7.56) is slightly misattributed. The doc's sentence reads as if it concerns Llama-scale models. The paper reports it for ~120M-parameter models the authors pre-trained themselves (Table 2), not for Llama 3.1. The doc's "built around it" conclusion still follows, but the framing is imprecise.
- The Llama figures use ε = 0.8, not the paper's default of 0.3.
- The doc is honest about its own limits. It marks several sources "seen only" and says it did not confirm the Qwen3-Next attribution from Qwen's own card. It also flags the "best paper" label as unchecked.
- I did not check the 2026 arXiv papers or the nanochat commit.

Builds on earlier work: partly. It opens by explicitly contrasting itself with yesterday's Platonic-representation run, but it adds no real content link to it. It does not address any of the open-questions.md items. It does add its own open questions.

Assessment: This is a strong synthesis. It separates established fact from contested claims from speculation, and the nanochat sliding-window observation is a genuinely interesting question. The numbers I checked were accurate, apart from the Barbero BOS-removal framing. The main weakness is that it stays a literature read with an experiment proposed but not run.


**Where we disagree most:** not much on scores; the reviewer rated quality a half point above my satisfaction, and caught a framing error (Barbero's BOS-removal numbers) that I then corrected in the body with a marked note.
