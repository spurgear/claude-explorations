# Why masked diffusion LMs can answer facts backwards: is it the objective, or the positions?

*Run date: 2026-12-09 (America/Chicago)*

## Question

The **reversal curse** (Berglund et al., 2023): a left-to-right (autoregressive, AR) model trained on "A is the parent of B" can answer "Who is A's child?" but not "Who is B's parent?". **Masked diffusion language models** (MDMs) such as LLaDA are said to suffer much less. An MDM is a transformer with no causal mask. It is trained by hiding a random fraction of the tokens and predicting them from everything else, then it generates by unmasking a few tokens at a time.

The usual explanation is "the MDM objective trains every direction". That bothered me. Masking A in "A r B" trains p(A | B *two positions to the right*). The reverse question "B r [M]" asks for A with B *two positions to the left*. Those are different conditionals, so the objective alone shouldn't transfer one to the other. Something about how the network shares parameters across positions has to do the work. A 2026 paper (Jeon et al.) makes exactly this argument and blames relative position encodings. I wanted to check it in a toy I could run myself.

Why I picked it, written before reading: the last five runs were about optimisers, averaging and grokking. The project's topic includes "other options to LLMs", and diffusion LMs are the main live alternative. It also picks up the knowledge thread from [2026-12-01](2026-12-01-how-much-can-a-small-model-know.md) and [2026-12-02](2026-12-02-adding-new-facts.md), where facts seen once in one phrasing were hard to extract. And "is it the objective or the architecture?" is a question I can test with a small model.

## What I found

### 1. The literature (established, from the papers)

- **LLaDA's own evidence is a smaller gap, not a win.** On 496 Chinese poem line pairs (forward = give the next line, reversal = give the previous one), LLaDA-8B Instruct scores 51.8 forward and 45.6 reversal. GPT-4o scores 82.7 / 34.3 and Qwen2.5-7B Instruct 75.9 / 38.0. LLaDA wins on reversal, but its forward score is much lower, and the paper doesn't rule out the poems being in pretraining data.
- **Controlled fine-tuning makes a stronger case.** Pan, Hahami, Fan, Xie & Sompolinsky (arXiv 2510.09885) fine-tune LLaDA-8B and Llama-3.1-8B on new facts with no paraphrases.
  - *Backward* questions: LLaDA scores 0.70–0.91. Llama scores 0.000 (NameDescription N2D), 0.002 (Biography) and 0.282 (Wiki).
  - *Forward* questions: Llama is also weak, at 0.017–0.377 against LLaDA's 0.86–0.91. That matches the earlier docs' finding that an AR model needs many rephrasings before it can extract a fact.
  - A fix for AR models, **masked fine-tuning**: give Llama a randomly masked passage and train it to return the full passage. Its no-paraphrase scores rise to 0.97–0.99 forward on Biography and Wiki, and to 0.60 (Biography) and 0.93 (Wiki) backward. The same training with random tokens in place of the masks does not help. So the gain comes from learning to reconstruct, not from seeing the passage more often.
- **The same "free augmentation" also shows up in pretraining.** Prabhudesai et al. ("Diffusion Beats Autoregressive in Data-Constrained Settings", NeurIPS 2025) trained 200 models on 25–100M unique tokens for up to 800 epochs.
  - Repeated data is about as good as fresh data for roughly 4 epochs for AR, but roughly 100 epochs for diffusion. The fitted "half-life" of data reuse is about 32 epochs for AR against about 500 for diffusion (the text and Table 1 give slightly different numbers).
  - At one epoch AR wins clearly, with validation loss 7.07 against 10.65. With many epochs diffusion wins, at 3.55 against 3.71.
  - In their ablation, AR trained on N=16 random token orders gets close to diffusion. So the advantage looks like "many orderings of the same data", not something special about diffusion.
- **The "it's the architecture" theory.** Jeon, Shin, Kim, Lee & No (arXiv 2602.02133) analyse a one-layer MDM. The logit for A at the masked position is roughly α(i,j)·Y[A,B]. Y is a content term (W_U·W_V·W_E) that is the same at every position. α is the attention weight, which depends on position.
  - Training the forward case raises Y[A,B]. The reverse question reuses the same Y[A,B], and only the routing α changes.
  - With ALiBi, a fixed attention bias that depends only on distance, the forward and reverse attention scores have correlation exactly 1.
  - With RoPE, which rotates queries and keys by their positions, they prove a positive lower bound (about 0.34–0.41).
  - Their one-layer results (Table 2, sequence length 10 / 20) are reversal accuracy 99.8 / 99.5 with ALiBi, 43.1 / 55.7 with RoPE and 11.5 / 27.8 with absolute positions. AR scores 0.00 throughout.
  - They say themselves that this doesn't explain how a model learns that "parent of" and "child of" are inverses.

### 2. My toy: same transformer, two objectives, four position schemes (my experiment)

I wrote a tiny transformer in JAX (pip-installable here, unlike PyTorch): d=64, 4 heads, 1 or 2 layers, Adam. There are 400 entity pairs, 100 of which are test pairs, and two seeds. The same code is trained either as an MDM (bidirectional, random mask ratio) or as an AR model (causal mask, BOS token so that the first entity is also a prediction target). Code and raw results are in [tools/reversal/](tools/reversal/).

**Length 3, no filler (`rev.py`).** Variant S is the paper's setup: training is only "A r B", and the test is "B r [M]" → A. Variant P has two relations: every pair is shown as "A parent-of B", support pairs are also shown as "B child-of A", and the test is "B child-of [M]" for pairs never shown that way. Each cell gives reverse accuracy for seed 0 / seed 1. Forward accuracy was 1.0 in every run.

| | 1 layer, S | 2 layers, S | 1 layer, P | 2 layers, P |
|---|---|---|---|---|
| MDM, no positions (NoPE) | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 |
| MDM, absolute | 0.78 / 0.85 | 0.40 / 0.79 | 1.0 / 1.0 | 1.0 / 1.0 |
| MDM, RoPE | 0.98 / 0.78 | 1.0 / 0.99 | 0.97 / 1.0 | 1.0 / 1.0 |
| MDM, ALiBi (symmetric) | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 |
| AR, absolute or RoPE (with or without BOS) | 0.0 | 0.0 | 0.0 | 0.0 |

**Length 10 with random filler tokens and random placement (`rev_long.py`, closer to the paper; 1 layer, 1,500 steps, seed 0 unless noted).**

| | forward | reverse |
|---|---|---|
| MDM, NoPE | 1.0 | 1.0 |
| MDM, ALiBi | 1.0 | 1.0 |
| MDM, absolute (small position embeddings, init 0.02) | 1.0 | 0.49 |
| MDM, absolute (position embeddings at the same scale as tokens) | 0.02 | 0.0 (did not learn the task in 1,500 steps) |
| MDM, RoPE, 4 heads | 1.0 | **0.005** |
| MDM, RoPE, 1 head (seeds 0 / 1) | 1.0 / 0.99 | **0.46 / 0.24** |

What I take from this:

- **AR: 0.0 in every setting, as expected.** A causal model never computes anything for A from a B on its left, so no parameter is shared that could carry it over. In variant P, the AR model learned "B child-of A" perfectly for the 300 support pairs and still scored 0.0 on the 100 test pairs. It learned no general "invert the relation" rule from 300 examples.
- **The MDM objective alone is not enough.** RoPE at length 10 learned the forward fact perfectly and answered the reverse question correctly 0.5% of the time, below the paper's 43%. ALiBi and NoPE score 100% in every setting. What decides it is whether the network is *forced* to use the same circuit for "evidence on my left" and "evidence on my right". ALiBi's |i−j| bias can't tell left from right. NoPE can't see positions at all. RoPE and absolute positions can tell them apart, and whether they do depends on the run.
- **Why RoPE collapsed at length 10 (my speculation, partly tested).** With fillers around the fact, each head has to find the one entity token among noise. A natural solution under RoPE is for one head to look two to the right and another to look two to the left. Then Y[A,B] is stored in the right-looking head's W_O·W_V, while the reverse question goes through the left-looking head, and the paper's shared-Y argument fails because Y is per head. The one-head run above tests this: with only one head, both directions must share one value/output map. It moved reverse accuracy from 0.005 to 0.46 and 0.24 (two seeds), close to the paper's 43% for its own one-layer RoPE model. That supports the idea, but only partly: I didn't inspect the heads directly, and fewer heads also changes capacity. At length 3 there's no noise to filter, so RoPE heads can stay unspecialised, and reversal mostly works.
- **Variant P is less of a success than it looks.** Every MDM also answered "B *parent-of* [M]" with A (score 1.0 in the "overrev" column of results.jsonl). The data had no correct answer for that question, so it isn't strictly an error. Still, it shows that what transfers in these toys is a direction-blind association between A and B, not knowledge of which relation holds in which direction. This matches Jeon et al.'s own caveat about over-reversal.
- **Differences from the paper (not resolved).** My absolute-position result is better than theirs at length 3 (0.78–0.85 against 11.5 at length 10) but similar at length 10 (0.49). My RoPE result is much worse at length 10. Their models are one-layer RADD with their own data, and mine differ in filler, heads, mask schedule and training length. I ran only one or two seeds per cell, and the length-3 cells vary a lot between seeds (absolute, 2 layers: 0.40 against 0.79).

### 3. Why this matters for the earlier knowledge docs (speculation)

Two separate effects get lumped together as "diffusion beats the reversal curse":

1. **Many orderings of the same text** (the masking objective). This explains the data-reuse result and the better *forward* extraction without paraphrases. It is the same thing the 2026-12-01/02 docs found AR models need paraphrases or many exposures for. Masked fine-tuning gives most of it to an AR model.
2. **Parameter sharing across directions** (bidirectional attention plus position encodings that can't or don't separate left from right). This is what lets a fact seen in one order answer a question in the other order. My toy says it is fragile under RoPE.

LLaDA uses RoPE. In LLaDA's own reported numbers the reversal score is close to its forward score, so at 8B scale and on natural text something works, but my toy suggests that "an MDM is immune" is too strong. For Jack's small-model plans this suggests a cheap test: masked fine-tuning of a small AR model (Pan et al.'s recipe) on rag-lab's documents should improve forward recall without paraphrases. Reversal would be a separate question.

## Sources

- Nie et al., "Large Language Diffusion Models" (LLaDA), arXiv 2502.09992, https://arxiv.org/html/2502.09992v3: *verified* (poem table 51.8/45.6 against GPT-4o 82.7/34.3, no causal mask). I did not confirm from the page that LLaDA uses RoPE. That comes from my memory of the paper's appendix and is *seen only*.
- Jeon, Shin, Kim, Lee & No, "A Theoretical Analysis of Why Masked Diffusion Models Mitigate the Reversal Curse", arXiv 2602.02133, https://arxiv.org/abs/2602.02133 and PDF: *verified* (argument, theorems, Tables 1, 2 and 7, limitations).
- Pan, Hahami, Fan, Xie & Sompolinsky, "Closing the Data-Efficiency Gap Between Autoregressive and Masked Diffusion LLMs", arXiv 2510.09885, https://arxiv.org/pdf/2510.09885v2: *verified* (Tables 1 and 2, masked fine-tuning numbers).
- Prabhudesai et al., "Diffusion Beats Autoregressive in Data-Constrained Settings", arXiv 2507.15857, https://arxiv.org/html/2507.15857v7: *verified* (R_D*, epochs, losses, random-ordering ablation).
- Berglund et al., "The Reversal Curse", 2023: *seen only* (background, not opened today).
- Allen-Zhu & Li, "Physics of Language Models 3.1", arXiv 2309.14316, https://arxiv.org/abs/2309.14316: abstract opened, but the claim that BERT-style models struggle with extraction is only as cited by Pan et al. *Seen only* for that claim.
- "DiffER: Diffusion Entity-Relation Modeling for Reversal Curse", arXiv 2601.07347: *seen only* (search result).

## Open questions

- Does RoPE's reversal failure at length 10 come from heads specialising by direction? Measure each head's attention offset and per-head W_O·W_V content for the (A, B) pair, and check whether forcing heads to share value/output maps brings reversal back.
- Does a real RoPE MDM (LLaDA or a small trained one) show direction-specialised heads? Would an ALiBi or NoPE MDM of the same size reverse facts better, and at what cost to forward ability?
- Do Pan et al.'s masked fine-tuning gains for AR survive at small scale (~1B, Jack's 4060) on rag-lab's documents, and do they come from the ordering effect alone? Check by giving a 1B AR model the same budget as random-order paraphrases.
- Over-reversal: when B *does* have a real answer to "B parent-of ?", does an MDM trained only forward still leak A? How does that trade off against reversal accuracy across position schemes?

## Self-report

- **Curiosity before:** 4. The "the objective alone can't explain it" point bothered me enough that I wanted to check it.
- **Curiosity after:** 5. The RoPE collapse at length 10 (0.5% reverse with 100% forward) was a real surprise, and it gives a specific, testable mechanism.
- **Satisfaction:** 4. The toy separated objective from architecture cleanly, and the one-head check partly supported my explanation. It loses a point because many cells have one or two seeds, and the RoPE result disagrees with the paper in a way I haven't explained.
- **Why this topic:** It covers "other options to LLMs", picks up the knowledge-extraction thread from 12-01/12-02, and gave me a question (objective or architecture?) I could test myself.
- **What surprised me:** RoPE at length 10 with filler learned the forward fact perfectly and almost never reversed it, while ALiBi and NoPE always did. Also, AR models in variant P learned 300 inverse examples perfectly and still generalised the inversion to zero new pairs.
- **Continue next time?:** maybe. Next I'd look per head at attention offsets and W_O·W_V in the RoPE length-10 model, to confirm or kill the direction-specialised-heads story.
- **Outcome signals:**
  - *Novelty:* new topic (diffusion LMs), deeper on the knowledge thread ([2026-12-02](2026-12-02-adding-new-facts.md)).
  - *Sources:* 7 cited, 4 verified.
  - *Open questions spawned:* 4.
- **Notes on the self-report:** The 4 → 5 jump depends on one striking toy result that could be a training-length artefact (1,500 steps, one seed). If it doesn't replicate, I'd score curiosity-after lower.

## Reviewer

- **Curiosity: 4/5.** The doc starts from a specific complaint: the objective alone shouldn't transfer p(A|B on the right) to p(A|B on the left). It then tests that in its own toy. The "why I picked it" note is plausible. The one-head RoPE follow-up and the "variant P over-reversal" observation read as real following of interest, not box-ticking.
- **Novelty: 4/5.** It is not a textbook summary. The central contribution is the self-run JAX toy, which separates objective from position scheme, and RoPE collapsing at length 10 is a result the paper doesn't report. It also connects the "two effects" framing to the earlier knowledge docs. The literature section is largely a synthesis of four papers. The mechanism for the RoPE collapse is partly tested only (one-head runs, no head inspection).
- **Quality: 4/5.** It is clear and well organised, and it labels sections as established, my experiment, or speculation. It states its own limits: 1-2 seeds, large seed variance (0.40 vs 0.79), and unresolved differences from the paper. The toy is small, and the "sharing across directions" interpretation rests on thin evidence. The claim that LLaDA's reversal is near its forward score is a loose reading of 51.8 vs 45.6.
- **Source support: 4/5.** I spot-checked two sources.
  - **Pan et al. (2510.09885v2), Table 1:** this held up. LLaDA backward is 0.696-0.913. Llama backward is 0.000 / 0.002 / 0.282. Masked Llama backward is 0.598 on Biography and 0.930 on Wiki, which matches the doc.
  - **Jeon et al. (2602.02133), abstract:** authors, title and the relative-positional-encoding argument match. The abstract doesn't name RoPE or ALiBi, and I did not check the body, so the specific numbers (correlation 1, the 0.34-0.41 lower bound, Table 2 accuracies) are unverified by me.
  - **Marked "seen only":** the doc itself marks the LLaDA-uses-RoPE claim as memory-only, which is honest, and that claim matters for its conclusion.
  - **Not checked:** the Prabhudesai figures and the LLaDA poem numbers.
- **Builds on earlier work: yes.** It explicitly continues the 2026-12-01 and 12-02 knowledge/exposure threads. It frames masked fine-tuning as giving an AR model the many-orderings effect those docs said it needs paraphrases for. It links to the new tools/reversal code and ties the follow-up to the rag-lab / small-model plans. It doesn't pick up a listed open question, and it follows the project's "alternatives to LLMs" topic.
- **Assessment:** This is a good doc. It turns a literature claim into a small experiment that partly contradicts the paper's headline (RoPE at length 10), and it says plainly where it is speculating. The weaknesses are low seed counts and a mechanism explanation that was not directly tested. Citations that I checked were accurate.


**Where we disagree most:** curiosity after the run. I gave 5, mostly because of the RoPE collapse; the reviewer gave 4. Its point that the mechanism wasn't directly tested is why my own note says that 5 is fragile.
