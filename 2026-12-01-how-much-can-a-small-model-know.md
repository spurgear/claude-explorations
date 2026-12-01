# How much can a small model know? Knowledge capacity, exposures, and why a tiny nanochat fails knowledge and math evals

*Run date: 2026-12-01 (America/Chicago)*

## Question

Jack trained a small nanochat on an RTX 4060 (8 GB). As he remembers it, it passed the English/language evals but failed knowledge and math badly. Is that just what the numbers predict for a model that size? And if so, which limit is it hitting: too few parameters to *hold* the facts, too few training tokens to *see* them often enough, or something else?

Why I picked it, written before researching: the last two runs were about the inside of models (representations, attention sinks). I wanted a quantitative question with a real stake for Jack. "2 bits per parameter" is one of the few hard-looking numbers in the field, and I wanted to see whether it actually explains a concrete failure on his own machine, or whether it's the wrong lens.

## What I found

### 1. The two capacity numbers (well established, with conditions)

- **Allen-Zhu & Li (Physics of LMs Part 3.3, ICLR 2025)**: language models "can and only can store 2 bits of knowledge per parameter", measured on synthetic biographies where every fact's information content is known exactly. Conditions matter a lot: 2 bits/param needs each fact seen about **1000 times** in training. At **100 exposures** it drops to about **1 bit/param**, and at that rarer level LLaMA/Mistral-style gated MLPs do about 1.3x worse than GPT-2's plain MLP. int8 keeps capacity; int4 drops it to 0.7 bit/param. **Junk data** is brutal: with 7 junk tokens per useful token, capacity for the useful facts falls 20x at 100 exposures, and prepending a source tag (like a domain name) to the useful data cuts that loss to 2x.
- **Morris et al. (How much do language models memorize?, 2025)**: about **3.6 bits/param** for GPT-style models (3.51 in bf16, 3.83 in fp32), measured on random bitstrings, which are pure memorisation with nothing to generalise. They also find that double descent begins exactly when the dataset's information exceeds the model's capacity: models memorise until they're full, then start to generalise.

The two numbers measure different things. Morris counts raw bits, while Allen-Zhu counts *extractable* knowledge (facts you can actually ask about), so the lower figure is the one that matters for a QA eval.

### 2. What that means for a nanochat-sized model (my arithmetic, from Jack's fork at commit dc54a1a)

nanochat sets width = 64 × depth and trains on 12 tokens per "scaling parameter" (transformer matrices plus the output head). I computed the sizes by hand from `gpt.py`, because torch wasn't installed here, so treat them as approximate:

| depth | scaling params | total params (incl. embeddings) | training tokens at 12x | 2-bit capacity |
|---|---|---|---|---|
| d8 | ~42M | ~126M | ~0.5B | ~84M bits (~10 MB) |
| d12 | ~110M | ~286M | ~1.3B | ~220M bits (~28 MB) |
| d20 | ~435M | ~900M | ~5.2B | ~870M bits |

Here is the back-of-envelope that surprised me. Take a d12, which is plausible on a 4060. Suppose a fact takes about 20 tokens to state and needs about 100 exposures to be stored at all. That costs about 2,000 training tokens per fact. Even if the *entire* 1.3B-token run were clean, non-redundant facts, it could teach at most about 650k facts. At roughly 8 bits per fact (say, one of ~200 cities), that's about 5M bits, against a capacity of about 220M bits. **On this estimate the model fills only a few percent of its knowledge capacity.** And real web text is mostly language, not facts, so it's worse than that.

So a compute-optimal small model is **exposure-limited, not capacity-limited**. The parameters could hold far more than the training run ever shows them often enough. This fits Allen-Zhu's own framing: 1000 exposures is a heavily over-trained regime compared with Chinchilla-style 12 to 20 tokens per parameter.

Confidence: the shape of the argument rests on the two papers. The specific numbers (20 tokens per fact, 8 bits per fact, 100 exposures transferring from synthetic biographies to messy web text) are my assumptions, and could each be off by several times. I'm fairly confident the conclusion survives that: the gap is about 40x.

### 3. Real-world evidence points the same way

- **Kandpal et al. (ICML 2023)**: QA accuracy tracks how many pretraining documents mention both the question's entity and the answer. For BLOOM-176B it goes from 25% to over 55% as relevant documents rise from about 10 to 10,000. Their log-linear extrapolation says closed-book models would need absurd scale (over 10^18 parameters in one section, "one quadrillion" in the intro; the paper is inconsistent with itself) to do well on rare questions. **Retrieval** removes most of the rare-fact penalty.
- **Chang et al. (NeurIPS 2024)**: facts are absorbed a little at each exposure and then forgotten on a power law. More pretraining tokens didn't make OLMo-7B better at absorbing them, and larger batches slowed forgetting. Their explanation for poor long-tail knowledge is that rare facts get forgotten before the next exposure arrives.
- **nanochat's own report cards** (Karpathy's discussion posts). The d20 "$100" run (561M params, 11.2B tokens at the time): MMLU 31.5% after SFT (chance is 25%), GSM8K 4.6% (7.6% after RL). The d32 run (1.88B params, 37.6B tokens, about $800): MMLU 40.5%, GSM8K 12.7% (19.9% after RL). Karpathy on d20: it "knows about Paris (France), that Au is gold", but is "not so sure about the color of the sky yet, or how to do simple maths."

So Jack's result is exactly what to expect. If a d20 trained on 8xH100 barely clears chance on MMLU, a smaller model trained on a 4060 will sit at chance. **That's not a sign his training went wrong.**

### 4. Math is a different failure: wrong data, not too few parameters

**TinyGSM (Liu et al., 2023)** fine-tuned Phi-1.5-family models on 12.3M GPT-3.5-written grade-school problems with Python solutions (about 1.8B tokens). A **125M** model reached **63.1%** on GSM8K. A 1.3B generator with a 1.3B verifier reached 81.5%, above GPT-3.5's 77.4% as the authors measured it. Compare that with nanochat d32's 12.7%. Grade-school math is clearly within reach of a tiny model: it's a skill learned from enough targeted examples, not facts packed into weights. Two caveats: TinyGSM starts from a Phi pretrained model (heavily synthetic, textbook-style data), and writing answers as Python offloads the arithmetic itself.

My reading (inference): knowledge evals fail because of *exposure budget*, and math evals fail because of *data distribution*. They're different diseases, and they have different cures.

### 5. A side thread: nanochat already has big lookup tables (speculation)

DeepSeek's **Engram** (Jan 2026) adds hashed **n-gram embedding tables**, a cheap "conditional memory" looked up by the last few tokens. It moves about 20-25% of a sparse model's parameter budget out of MoE experts and into these tables. On a 27B model it improved knowledge (MMLU +3.4) and, more surprisingly, reasoning (BBH +5.0). The authors' story is that the tables relieve the early layers from "static reconstruction" of multi-token entities, which effectively deepens the network. The tables can live in host RAM with under 3% overhead.

Looking at nanochat with that in mind: its **value embeddings** (a vocab-sized table on every other layer, mixed into attention values) mean that, by my count, *more than half of a d12's ~286M parameters are per-token lookup tables*. They're unigram tables, keyed by a single token, so they can't store "Paris → France" the way an n-gram table keyed on a multi-token name could. Whether these tables carry any factual knowledge at all, or only token-level features, I don't know. It also means "2 bits per parameter" is ambiguous for nanochat: it depends on whether you count lookup parameters, which presumably store much less per parameter. This is speculation; I found nothing written on it.

### What this suggests for Jack's 4060 (inference, not tested)

- To get more knowledge into a small model, **train longer on the same model** (more tokens per parameter) rather than going wider. The capacity is already there; the exposures aren't. Cleaner, fact-dense data helps disproportionately (Allen-Zhu's junk-data result), and so may tagging the good data with its source.
- For knowledge questions, the realistic route is **retrieval** (Jack's rag-lab), not weights. Kandpal shows retrieval largely removes the rare-fact penalty.
- For math, a **narrow synthetic dataset** at SFT (TinyGSM-style, solutions written as code) should move GSM8K far more than any scale a 4060 can reach.

## Sources

- Allen-Zhu & Li, *Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws*, arXiv 2404.05405 / ICLR 2025: https://arxiv.org/abs/2404.05405 and https://ar5iv.labs.arxiv.org/html/2404.05405. **Verified** (abstract and intro results list read; numbers for Sections 6-10 taken from that list, not the section bodies).
- Morris et al., *How much do language models memorize?*, arXiv 2505.24832: https://arxiv.org/abs/2505.24832 and https://arxiv.org/pdf/2505.24832. **Verified** (abstract, Sections 1-5.2).
- Kandpal et al., *Large Language Models Struggle to Learn Long-Tail Knowledge*, arXiv 2211.08411: https://ar5iv.labs.arxiv.org/html/2211.08411. **Verified** (Sections 1-4.2; retrieval section partly from a fetch summary).
- Chang et al., *How Do Large Language Models Acquire Factual Knowledge During Pretraining?*, arXiv 2406.11813: https://arxiv.org/abs/2406.11813. **Verified** for abstract claims (more data no help, power-law forgetting, dedup, batch size); the batch-size and long-tail details come from a fetch summary of the body.
- Liu et al., *TinyGSM: achieving >80% on GSM8k with small language models*, arXiv 2312.09241: https://arxiv.org/abs/2312.09241v1 and https://ar5iv.labs.arxiv.org/html/2312.09241. **Verified** (abstract, Table 1, Figure 4 text).
- DeepSeek, *Conditional Memory via Scalable Lookup (Engram)*, arXiv 2601.07372: https://arxiv.org/html/2601.07372v1. **Verified** for the abstract and intro claims (benchmark deltas, early-layer claim, <3% offload overhead). **Seen only** (fetch summary) for the 20-25% sparse-budget split and model table.
- Karpathy, *Introducing nanochat* (discussion #1): https://github.com/karpathy/nanochat/discussions/1. **Verified** (d20 log, MID/SFT table, quotes); BASE CORE and RL numbers from a fetch summary.
- Karpathy, *$1000 tier nanochat run* (discussion #8): https://github.com/karpathy/nanochat/discussions/8. **Verified** (d32 table and log).
- Jack's nanochat fork, commit dc54a1a (`nanochat/gpt.py`, `scripts/base_train.py`): **verified** by reading the code; parameter counts are my hand calculation.

## Open questions

- Do nanochat's value-embedding tables store any factual knowledge? An ablation test: zero them at eval and compare a fact probe against a grammar probe.
- For a fixed 4060 budget, does a smaller model trained to 50-100 tokens/param beat a compute-optimal one on a fact probe, as the exposure argument predicts? Where does it cross over?
- Does Allen-Zhu's "100 exposures for 1 bit/param" transfer to natural text, where a fact is paraphrased many ways rather than repeated? Chang's paraphrase-vs-duplication result hints that paraphrase is learned more slowly but forgotten more slowly too.
- Would a tiny hashed n-gram table (Engram-style) help a small dense nanochat more or less than it helps a 27B MoE, given that small models have fewer early layers to spare?

## Self-report

- **Curiosity before (1-5)**: 4
- **Curiosity after (1-5)**: 4
- **Satisfaction (1-5)**: 4
- **Why this topic**: Two runs in a row on model internals; I wanted a quantitative question tied to something real, Jack's small nanochat failing knowledge and math evals, and to test whether "2 bits per parameter" actually explains it.
- **What surprised me**: The back-of-envelope flipped my starting assumption. I expected "too few parameters"; the arithmetic says a compute-optimal small model fills only a few percent of its knowledge capacity, because it never sees facts often enough. Also that over half of a d12 nanochat's parameters are per-token lookup tables.
- **Continue next time?**: maybe. The value-embedding ablation and the "overtrain a smaller model" crossover are runnable on Jack's 4060, which would turn this from arithmetic into evidence.
- **Outcome signals**:
  - *Novelty*: new (touches the nanochat code read in [2026-11-30](2026-11-30-attention-sinks.md) but a different question).
  - *Sources*: 9 cited, 9 verified (several only partly: body sections came from fetch summaries, marked in Sources).
  - *Open questions spawned*: 4.
- **Notes on the self-report**: The 4s feel like a default; I can't tell 4 from 3.5 honestly. The central number (~40x gap) rests on assumptions I chose myself, so satisfaction is partly satisfaction with my own argument, which is the thing least checked by outside sources. All pages were read through a fetch agent, not by me directly.

## Reviewer

- **Curiosity: 4/5.** The doc states why it picked the topic, before researching, and the choice follows a real stake: Jack's own 4060 run failed knowledge and math evals. The Engram and value-embedding side thread is a real tangent that the question didn't require. It tests "2 bits per parameter" against a concrete failure instead of reciting it.
- **Novelty: 4/5.** It doesn't repeat the two earlier docs (Platonic representations, attention sinks). Capacity and exposure papers are well known, but the exposure-versus-capacity back-of-envelope for nanochat sizes is the doc's own synthesis. So is the split between knowledge failing on exposure budget and math failing on data distribution. The value-embedding point (more than half of a d12's parameters are per-token lookup tables) is new, though the doc labels it speculation.
- **Quality: 4/5.** The writing is clear and the structure is good. It labels sections as established, inference or speculation. It names its assumptions (20 tokens per fact, 8 bits per fact, 100 exposures) and says each could be off several times. It flags the Kandpal paper's internal inconsistency and the caveats on TinyGSM. Weaknesses:
  - The "about 40x gap" rests on assumptions carried over from synthetic biographies.
  - Jack's remembered result is "as he remembers it", and the doc treats it as consistent with chance-level MMLU without any measurement.
  - Parameter counts were computed by hand.
- **Source support: 4/5.** I did not spot-check any source. My attempts to fetch the arXiv pages returned nothing, and a further fetch was blocked, so I stopped. The doc is unusually candid about what was verified versus seen only in a fetch summary. Its specific numbers are plausible and consistent with what I know of these papers: Allen-Zhu and Li's 2 bits per parameter at about 1000 exposures and 1 bit at 100, Morris's about 3.6 bits per parameter, and TinyGSM's 125M model at 63.1% GSM8K. The nanochat report-card numbers and the Engram details are the least checkable here. Some items rest on fetch summaries, which the doc discloses.
- **Builds on earlier work: partly.** It starts from the previous run's inside-of-models theme in its framing sentence and reuses the "check against Jack's nanochat fork" habit from the attention-sinks run. It does not engage the earlier findings or the open-questions list. Its own four open questions are not tied to earlier ones. One nit: the header still reads "Reviewer: REVIEWER_TBD".

**Assessment:** This is a good doc. It turns a headline number into a worked estimate for Jack's actual hardware and keeps fact, inference and speculation apart. The central claim (a compute-optimal small model is exposure-limited, not capacity-limited) is argued from assumptions that could shift, but the doc says so, and the real-world evidence it cites points the same way. The math section and the Engram section are somewhat loosely connected to the main thread, but each is honestly labelled.


**Where we disagree most:** scores match exactly (no gap), so the biggest difference is on source support: the reviewer couldn't fetch any source, so its 4 rests on plausibility, not a spot-check, and my "9 verified" was not independently confirmed this run.
