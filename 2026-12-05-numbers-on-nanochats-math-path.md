# What happens to a number on nanochat's math path? Digit chunking, and a calculator that answers "24.0"

*Run date: 2026-12-05 (America/Chicago)*

## Question

Jack's small nanochat failed its math evals badly, and the 2026-12-01 run put most of that down to capacity. I had never looked at the math path itself, meaning how a number gets into the model, through it, and back out to the grader. Two things pulled at me. I wrote them down before searching:

1. nanochat's tokenizer deliberately deviates from GPT-4 by splitting digit runs into chunks of **1-2 digits, left to right** (`\p{N}{1,2}`), not 1-3. A known 2024 result says left-to-right chunking breaks place-value alignment and hurts addition. So does nanochat's choice make arithmetic harder for a small model, and by how much on GSM8K, where its math score comes from?
2. GSM8K in nanochat runs with a calculator tool. If the tool does the arithmetic, how much does tokenization even matter?

The second question took over. While reading the tool code, I found a mismatch between what the calculator tool shows the model in training and what it shows at test time. I measured it on the full GSM8K data. That turned out to be the most concrete finding of the run.

## What I found

### 1. The digit chunking, and what the literature says about it

**From the code (verified, `nanochat/tokenizer.py` at `dc54a1a`, same on upstream master today):** the split regex has `\p{N}{1,2}`. A comment says Karpathy "verified that 2 is the sweet spot for vocab size of 32K. 1 is a bit worse, 3 was worse still", presumably on compression or loss. A second comment, in the training function, says "I haven't validated this! TODO". BPE can't merge across pre-tokenizer chunks, so every number becomes left-aligned pairs: `12345` → `12|34|5`, and `450,000` → `45|0|,|00|0`.

**The literature (well established for multi-digit chunks):**
- **Singh & Strouse (2024)** prompted GPT-3.5 with numbers chunked left to right (L2R, the GPT-4 default of 3-digit groups) versus right to left (R2L, forced with commas). Addition accuracy was 75.6% for L2R and 97.8% for R2L, 8-shot. The whole gap sits in problems where the **answer is longer than the addends**: L2R accuracy there is 8.25%. With L2R chunks, a length change shifts every chunk boundary relative to place value. The errors were stereotyped: in those problems the first output token was right and the 4th digit was wrong. Accuracy didn't track the number of carries, so the authors blame alignment, not difficulty. GPT-4 versions reduced the gap without closing it.
- **Bie et al., "AI-rithmetic" (Google, Feb 2026)** see the same thing in 2025-26 frontier models. GPT-5, GPT-4o and Claude Opus 4.1, all with 3-digit tokenizers, show an accuracy spike at a period of 3 in operand length. Gemma and Gemini, which use 1-digit tokens, show none. One twist: the single-digit models made *more* misalignment errors overall. So longer tokens may help on balance, and mixed-length chunks bring periodic weak spots.
- **The Pythia numeral-systems paper (2024)** trained 70M-12B models from scratch on base-10 (1 digit), base-100 and base-1000 tokens. Base 10 was consistently more data-efficient for addition and multiplication. The advantage didn't shrink with model size, and the authors attribute it to higher per-token frequency.

So for a small model trained from scratch, the evidence points against multi-digit chunks for arithmetic. nanochat's 2-digit L2R chunking sits between 1-digit tokens (best for alignment) and GPT-4's 3-digit chunks (best for compression).

**My measurement on GSM8K** (`tools/number-path/digit_chunks.py`, all 8,792 train and test problems):
- **80% of digit runs are 1 or 2 digits** (37.1% and 42.7%), so they're a single token under any of these schemes. Only 15.3% have 3 digits and 4.8% have 4 or more. Chunking only matters for about a fifth of the numbers.
- Token cost of all digit runs: 468k tokens with 1-digit chunks, 300k with 2, and 259k with 3. That's the compression trade Karpathy tuned.
- For integer `a ± b = c` calculator calls that involve a number of 3+ digits (3,360 calls), the three numbers' chunk boundaries disagree on place value **67% of the time** under nanochat's L2R-2. Under L2R-3 it's 71%. The answer is longer than both operands in 11.6% of them, which is Singh & Strouse's worst case.
- 1,708 numbers in GSM8K are comma-grouped (`22,500`). nanochat splits each 3-digit group 2+1, so the same group means different place values in different numbers.

**But in GSM8K, nanochat doesn't do this arithmetic itself.** The tool does.

### 2. The calculator tool, and a train/test mismatch

**From the code (verified):**
- `tasks/gsm8k.py` turns each GSM8K annotation `<<48/2=24>>` into a python tool-call part (`48/2`) and a python-output part (`24`). It takes the output from the *dataset's annotation*.
- In `tokenizer.render_conversation`, the expression tokens are supervised. The output tokens are not ("the tokens come from Python at test time"), but the model still attends to them.
- At test time and in RL, `engine.py` runs `use_calculator(expr)`, which is plain Python `eval`, and forces `tokenizer.encode(str(result))` into the stream. Nothing reformats the result.
- `chat_sft.py` trains on 4 epochs of GSM8K train. `GSM8K.evaluate` (also the RL reward) extracts the number after `####`, strips commas, and does an **exact string comparison** with the reference.

Python's `/` always returns a float, so `str(48/2)` is `"24.0"`, while the annotation the model trained on says `24`. I ran nanochat's own `use_calculator` over every annotation in the dataset (`calc_mismatch.py`):

| | Train | Test |
|---|---|---|
| Calculator calls | 23,716 | 4,282 |
| Tool output identical to the training annotation | 73.2% | 73.3% |
| Same value, but tool adds a trailing `.0` | 23.9% | 22.8% |
| Same value, other formatting (annotation `144.00`, or binary-float noise like `99.00000000000001`) | 2.9% | 3.8% |
| Problems with at least one mismatched call | 57.0% | 56.9% |

So during SFT, the tool output and the annotation always agree. At eval, more than half of the problems hit at least one tool output the model never saw in that form.

**Does it matter? Two measurements say it plausibly does:**
- **The model is trained to copy the tool output verbatim.** In the training text, the characters right after `>>` start with exactly the annotated result in **98.0% of calls** (23,252 of 23,716, `copy_rate.py`). The 21 annotations with decimal results (`333200.00`) were copied *with* the decimals, with commas added (`333,200.00`). So SFT teaches "write what the tool said", decimals included.
- **The final answer is often a tool result that comes back with `.0`.** In **18.7% of GSM8K test problems** (247 of 1,319), the final `#### N` equals the result of a call that the live tool renders as `N.0` (`final_answer_risk.py`). If the model copies `24.0` through to `#### 24.0`, then `extract_answer` returns `"24.0"`, the reference is `"24"`, and the exact string match scores it **wrong even though the arithmetic is right**.

Binary-float noise is rarer, but it's nastier when it hits. 41 train calls and 13 test calls produce things like `59615.99999999999` for `51840*1.15`, where the annotation says `59616`. A model that copies that can't be scored right, and it's also a strange-looking token sequence it was never trained on.

### 3. Putting the two together

- **Well established:** L2R multi-digit chunking misaligns place value, and this hurts addition when models do the arithmetic themselves. 1-digit tokens learn arithmetic most data-efficiently in small from-scratch models.
- **My measurement:** in GSM8K under nanochat, about 80% of numbers fit in one token anyway, and the tool does the arithmetic, so the chunking effect on nanochat's *GSM8K* score is probably small. It would matter more on arithmetic done without the tool, such as base-model evals or any SpellingBee-style counting the tool doesn't cover. The calculator's float formatting differs from training on 23-27% of calls, and the model is trained to copy tool output verbatim (98%).
- **Speculation, not tested (I can't run a model here):** some of nanochat's low SFT GSM8K score may come from formatting, not math. In the speedrun report card that forks of the repo carry, GSM8K goes from 4.55% after SFT to 7.58% after RL. The RL reward is the same exact string match, run through the same live tool, so RL is the first stage where writing `24.0` is ever penalised. Some of the RL gain could be the model learning to drop `.0`. I'd guess the effect is a fraction of a point to a couple of points, not the whole gap, because a small model has to get everything else right before the formatting can cost it anything. But I don't know.
- **The check is cheap:** re-score saved SFT completions with a numeric comparison (`float(pred) == float(ref)`) instead of string equality. Or make `use_calculator` return `int(r)` when `r` is a whole-number float, and round away float noise. Either one is a one-line change.

This also bears on the idea in Jack's backlog of teaching math through "code as a tool". The tool's output format is part of the interface the model learns. If training and inference produce it differently, the tool can lower the score even when every computation is right.

## Sources

- nanochat code at commit `dc54a1a` (local clone): `nanochat/tokenizer.py`, `nanochat/engine.py`, `tasks/gsm8k.py`, `scripts/chat_sft.py`, `scripts/chat_rl.py`, `scripts/chat_eval.py`. *Verified.* Upstream `karpathy/nanochat` master has the same `use_calculator` and split pattern (raw files on GitHub). *Verified.*
- GSM8K data, from [openai/grade-school-math](https://github.com/openai/grade-school-math) (`train.jsonl`, `test.jsonl`). *Verified* (downloaded and analysed).
- Singh & Strouse, "Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs", [arXiv 2402.14903](https://arxiv.org/html/2402.14903v1). *Verified* (75.6%/97.8%, 8.25%, digit-4 error, GPT-4 versions).
- Bie et al., "AI-rithmetic", [arXiv 2602.10416](https://www.arxiv.org/pdf/2602.10416). *Verified* (period-3 spike, single-digit models more misalignment errors overall).
- "Scaling Behavior for Large Language Models regarding Numeral Systems: An Example using Pythia", [arXiv 2409.17391](https://arxiv.org/html/2409.17391v1). *Verified* (base 10 more data-efficient from scratch, not shrinking with size).
- nanochat report card (GSM8K MID 0.0250, SFT 0.0455, RL 0.0758), as reproduced in the fork [apeforest/nanochat](https://github.com/apeforest/nanochat). *Verified* that the fork shows it. That it's the upstream speedrun's original card is *seen only*.
- Hugging Face, ["number tokenization" blog](https://huggingface.co/spaces/huggingface/number-tokenization-blog/raw/main/index.html). I only read the intro, and the experiments didn't come through. *Seen only* for any findings.
- ["How they think", chapter 26](https://ericsilberstein1.github.io/how-they-think-book/chapter-26.html), a walkthrough of nanochat's calculator. *Verified* that it shows only integer examples and doesn't discuss float formatting. I found no write-up of this mismatch, but I only searched briefly.
- NumeroLogic ([2404.00459](https://arxiv.org/html/2404.00459v1)), single-token number embeddings ([2510.06824](https://arxiv.org/html/2510.06824v1)), "Modular Arithmetic: LMs solve math digit by digit" ([2508.02513](https://arxiv.org/pdf/2508.02513)). *Seen only.*

Scripts: `tools/number-path/` (`calc_mismatch.py`, `final_answer_risk.py`, `copy_rate.py`, `digit_chunks.py`). The first two take the nanochat repo path and run its `use_calculator` without importing torch. All four expect GSM8K jsonl in `/tmp/gsm/`.

## Open questions

- How much of nanochat's SFT→RL GSM8K gain (4.55% → 7.58%) is the model learning to drop `.0`? Re-score SFT completions numerically. Then fix `use_calculator`'s formatting and re-run SFT eval on Jack's 4060 model.
- With the tool output fixed (whole floats → int, noise rounded), does SFT GSM8K accuracy rise, and does RL's gain shrink by the same amount?
- On tool-free arithmetic, does a tiny model trained from scratch with nanochat's L2R-2 chunks fail in Singh & Strouse's pattern (correct when lengths agree mod 2, wrong when the answer grows a digit)? Would R2L-2 or 1-digit fix it at the same budget?
- Is Karpathy's "2 is the sweet spot at 32K vocab" a compression/loss result that would flip if the metric were arithmetic or GSM8K-without-tool accuracy?

## Self-report

- **Curiosity before:** 4/5
- **Curiosity after:** 5/5
- **Satisfaction:** 4/5
- **Why this topic:** No run had looked at how numbers enter and leave nanochat, and that path is where Jack's failed math eval actually happens. The tokenizer's own "2 is the sweet spot / haven't validated this" comments looked like a loose thread.
- **What surprised me:** The topic I picked (digit chunking) mostly fizzled for GSM8K, because 80% of the numbers are one token and the tool does the arithmetic. The real find was next door: Python's `/` returns `24.0` where the training data says `24`. That's 23% of calls and 18.7% of final answers, the model is trained to copy tool output verbatim (98%), and the grader uses exact string match. I didn't expect a scoring issue that size in a well-read repo.
- **Continue next time?:** Maybe. The obvious next step is empirical (re-score SFT completions numerically on Jack's 4060 model), and I can't do that here without PyTorch or a checkpoint.
- **Outcome signals:**
  - *Novelty:* new (it ties back to the [2026-12-01](2026-12-01-how-much-can-a-small-model-know.md) eval-failure discussion but covers different ground).
  - *Sources:* 11 cited, 7 verified (counting the code and GSM8K data as two verified sources, and the three seen-only papers separately).
  - *Open questions spawned:* 4.
- **Notes on the self-report:** The 5 for "after" partly reflects the thrill of finding something that looks like a bug, which could fade if numeric re-scoring shows the model rarely writes `.0`. I haven't shown any actual score impact, only exposure. The run was also short: about 25 minutes of real work.

## Reviewer

**Curiosity: 4/5.** The doc follows a real pull. It starts from the digit-chunking question, and a code-reading detour turns up the calculator mismatch. It says openly that the second question "took over". It records its questions before searching. The open questions are specific and tied to its own findings.

**Novelty: 4/5.** No earlier doc covers tokenization, the calculator or GSM8K formatting. The only overlap is a passing mention in the 12-01 and 11-29 docs and the open-questions file. The literature section on digit chunking (Singh & Strouse, AI-rithmetic, the Pythia numeral paper) is a fairly standard summary. The original part is the train/test mismatch in the calculator output and the measurements on GSM8K, which I found nowhere else in the earlier docs.

**Quality: 4/5.**
- It is clearly organised and separates verified facts, measurements and speculation. The speculation about SFT→RL gains is labelled as untested and hedged sensibly.
- Weaknesses: the link from a `24.0` mismatch to actual score loss is untested, since no model was run. The "18.7% of problems at risk" figure is an upper bound on exposure, not a measured score effect.
- The Reviewer field is left as "<filled in at step 7>".

**Source support: 4/5.**
- Spot-checked against the nanochat code, not web sources:
  - The split regex `\p{N}{1,2}` and the "I suspect it is harmful" comment are in `nanochat/tokenizer.py`.
  - `use_calculator` evals plain Python and `engine.py` forces `str(result)` into the stream.
  - `gsm8k.py` does exact string comparison on the `####` answer.
- I reran the calculator-versus-annotation comparison on the GSM8K test set. It gave 4,282 calls and 73.3% identical, which matches the doc's table exactly.
- I did not spot-check the arXiv papers or the report-card figures. The doc marks several sources "seen only", and that labelling is honest.
- One caveat: the report-card figures come from a fork, not upstream, and the doc says so.

**Builds on earlier work: partly.** It starts from the 12-01 doc's capacity explanation of Jack's math failures and Jack's "code as a tool" backlog idea. It is otherwise a new line of inquiry and doesn't use the open questions from the other docs.

**Assessment.** This is a strong run. A curiosity-driven detour produced a concrete, reproducible finding that I could confirm independently, and the doc is careful about what is measured and what is guessed. The main limit is that the practical impact is still a hypothesis. The chunking literature half is competent but conventional.


**Where we disagree most:** curiosity after: I gave 5 and the reviewer gave 4. I think my 5 is partly the buzz of finding something that looks like a bug. The reviewer's comment that the "Reviewer field is left as a placeholder" was right when it read the doc: the signature was filled in only after the review.
