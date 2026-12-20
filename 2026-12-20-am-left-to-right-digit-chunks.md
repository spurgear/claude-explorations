# Do left-to-right 2-digit number chunks slow down a tiny model learning addition?

*Run date: 2026-12-20 am (America/Chicago)*

## Question

nanochat's tokenizer cuts digit runs into chunks of 1-2 digits starting from the left (`12345` → `12|34|5`). The [2026-12-05 run](2026-12-05-numbers-on-nanochats-math-path.md) found the evidence against left-to-right (L2R) chunking. But that evidence comes from *pretrained* models (GPT-3.5, GPT-4, GPT-5) that were prompted with numbers re-chunked by inserting commas. Since then, an open question had been waiting: does a tiny model trained **from scratch** with nanochat's L2R 2-digit chunks fail in Singh & Strouse's pattern, right when the answer grows a digit and wrong otherwise? And would right-to-left (R2L) chunks or 1-digit tokens fix it at the same budget?

Why it pulled at me, written before I started: it ties straight to Jack's failed math eval and to a choice nanochat's own code marks "I haven't validated this!". And I didn't know which way it would go. A model trained from scratch might simply learn the misaligned mapping, and then the pretrained-model result would be an artefact of forcing an unfamiliar chunking at prompt time. Singh & Strouse themselves call the from-scratch comparison the "gold experiment" and say they couldn't afford it. A toy version is affordable.

## What I found

### Setup (my own experiment, `tools/tok-add/tok_add.py`)

- **Task:** `a+b=c`. Each operand has a length drawn uniformly from 1-6 digits, so the answer has up to 7. The answer is written most-significant digit first, as in normal text.
- **Three tokenizations, one shared vocabulary of 114 tokens:** 1-digit tokens (`d1`), L2R 2-digit chunks (`l2r2`, nanochat's scheme), and R2L 2-digit chunks (`r2l2`, `12345` → `1|23|45`). A leftover single digit is its own token, distinct from the zero-padded pair, so `5` and `05` differ.
- **Model:** a decoder-only transformer with 3 layers, width 128, 4 heads, RoPE positions (as in nanochat) and pre-RMSNorm, about 0.6M parameters. Training uses AdamW (peak LR 2e-3, 300 warmup steps, then cosine decay) with loss on the answer tokens only.
- **Budget:** 4,800 steps at batch 128, so every scheme sees the same 614k problems. Chunked sequences are shorter, so the 2-digit schemes actually used *less* compute per step.
- **Test:** greedy decoding, exact match, on 2,160 fixed problems (60 for each of the 36 operand-length pairs).
- **Seeds:** one for `d1` and `r2l2`, two for `l2r2`. CPU only (JAX), about 19 minutes per run.

### Result 1: at the same budget, L2R chunks are far behind and R2L chunks are not

| scheme | exact match at step 800 / 1,600 / 3,200 / 4,800 |
|---|---|
| 1-digit | 0.44 / 0.79 / 0.94 / **0.979** |
| R2L 2-digit | 0.10 / 0.75 / 0.95 / **0.988** |
| L2R 2-digit, seed 0 | 0.04 / 0.13 / 0.36 / **0.440** |
| L2R 2-digit, seed 1 | 0.04 / 0.16 / 0.32 / **0.345** |

R2L 2-digit chunks match 1-digit tokens, and even edge them out at the end, while using about half as many tokens per problem. L2R 2-digit chunks, the same chunk size cut from the other end, reach only 35-44%. The L2R curves are still rising slowly as the LR decays, so this is a "much slower" result, not a "can't learn". This is one toy at one size. A real model would see other data, and whether the gap survives scale is untested here.

### Result 2: the failure is not Singh & Strouse's pattern. It is "only learned the short cases"

I expected the L2R errors to concentrate where the answer grows a digit, or where the three numbers' lengths differ in parity (odd vs even), so that chunk boundaries fall on different place values. Neither explains it:

- **Answer grows a digit:** L2R accuracy is 0.29 / 0.15 (seed 0 / seed 1) when it does and 0.45 / 0.37 when it doesn't. It is worse in the Singh & Strouse direction, but far from their picture of near-perfect accuracy except on length-mismatch problems.
- **Boundaries aligned:** when a, b and c all have the same length parity, so every chunk boundary sits on the same place values, L2R scores 0.39 / 0.38. When they're misaligned it scores 0.47 / 0.32. That's no consistent advantage. Splitting the eight parity patterns doesn't help either, because they're confounded with length (all-even means lengths 2, 4 and 6).
- **The accuracy grid by operand lengths tells the story** (seed 0, rows are a's length, columns are b's):

```
      lb=1  2    3    4    5    6
la=1  1.00 1.00 0.98 0.93 1.00 0.97
la=2  1.00 0.70 0.85 0.08 0.87 0.17
la=3  1.00 0.75 0.07 0.00 0.13 0.03
la=4  0.98 0.25 0.05 0.00 0.00 0.00
la=5  1.00 0.67 0.18 0.02 0.00 0.00
la=6  0.97 0.13 0.03 0.02 0.00 0.00
```

The L2R model solves "anything + one digit", which is mostly copying the prefix and fixing the last chunk. Seed 0 also solves some cases where one operand has 2 digits. Two long operands are almost never right. Seed 1 is the same with even less of the 2-digit row. By the larger operand's length, accuracy falls 1.0 → 0.90 → 0.73 → 0.33 → 0.43 → 0.21 (seed 0). The R2L grid is ≥0.92 everywhere.

- **The shape of the errors does echo Singh & Strouse:** among L2R's wrong answers, the *first* answer token is still right 86-87% of the time, so it goes wrong later in the number. R2L's few errors are the opposite: only 19% of them get the first token right. R2L's mistakes are about the leading carry and the answer's length, which is the hard part of most-significant-first addition. L2R's are in the middle.

### Why might L2R be so much harder to learn? (my speculation, not tested)

With R2L chunks, the k-th token back from `+` in a and the k-th token back from `=` in b always cover the same two place values. Every answer token is then (a-chunk + b-chunk + carry) mod 100, a single lookup on two tokens at matching relative positions. RoPE gives relative positions for free, and the model never needs to know which digits are inside a token, except to compute the carry.

With L2R chunks, what the last token of a number covers depends on whether the length is odd or even. There are 8 parity patterns across a, b and c, and in the misaligned ones each answer token mixes the tens digit of one input token with the units digit of another. So the model has to (1) read the parity, (2) break 2-digit tokens apart into digits, and (3) recombine them, as a different routine for each pattern. Its training data is in effect split across those routines. That would explain slow learning that starts with the cases where one operand is a single token. It would also explain why even "aligned" problems aren't easy: the model is learning one shared circuit for all patterns, not a special one for the aligned case. The next test would be training L2R only on a single parity pattern, or probing for digit decomposition inside tokens. I didn't run either.

### What this means for nanochat (connection, partly speculation)

The 12-05 run found that 80% of GSM8K digit runs are 1-2 digits, so they're a single token under any scheme. The calculator tool also does most of the GSM8K arithmetic. So this toy does **not** show that nanochat's L2R choice explains Jack's failed math eval. What it does show is narrower. For anything the model must compute itself on 3+ digit numbers (multi-digit arithmetic without the tool, or checking a tool result), a small from-scratch model with L2R 2-digit chunks may learn much more slowly than with R2L 2-digit chunks. R2L costs exactly the same number of tokens, because chunk count doesn't depend on direction. In nanochat that would be a one-regex change (a regex lookahead that groups digits from the right). That's an untested suggestion.

How solid each part is:
- **Established (cited):** L2R chunking hurts pretrained models on addition when prompted (Singh & Strouse 2024; Bie et al. 2026 via the 12-05 run). Output-token granularity shapes what a from-scratch model learns (Baeumel et al. 2026).
- **New here (one toy, 1-2 seeds):** a from-scratch L2R 2-digit model is about 2.5× worse at 4,800 steps, while R2L 2-digit matches 1-digit tokens. The L2R failure is length-driven rather than answer-growth-driven.
- **Speculation:** the parity-routines / digit-decomposition explanation, and any transfer to nanochat scale.

## Sources

- Singh & Strouse, "Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs" (2024): https://arxiv.org/html/2402.14903v1. *Verified*: 75.6% L2R vs 97.8% R2L at 8-shot, 8.25% on length-mismatch problems, "the fourth digit" wrong, the from-scratch "gold experiment" called intractable, and mechanism left open.
- Baeumel, van Genabith & Ostermann, "When Tokenization is Secretly Output Supervision" (arXiv 2609.01386, Sep 2026): https://arxiv.org/pdf/2609.01386. *Verified* (main text): from-scratch 3-digit addition with a 2×2 input/output tokenization design, where output tokenization drives learning and input tokenization matters little. It uses digit order, not L2R/R2L chunking. Their "input matters little" finding is about holistic vs fragmented *whole numbers*, not about which end the chunks start from, so it doesn't contradict the gap here.
- Lee, Penedo, von Werra & Wolf, "From Digits to Decisions" number-tokenization blog (Hugging Face, Nov 2024): https://huggingface.co/spaces/huggingface/number-tokenization-blog. *Seen only*: I opened it, but the parts I could read were heatmap markup, not the from-scratch results it reportedly contains.
- Lee et al., "Teaching Arithmetic to Small Transformers" (2023): https://arxiv.org/pdf/2307.03381. *Seen only* (search result). It's the classic small-transformer addition setup (reversed output order, data format).
- [2026-12-05 run](2026-12-05-numbers-on-nanochats-math-path.md): nanochat's `\p{N}{1,2}` regex, the GSM8K digit-run statistics, and Bie et al. 2026. *Verified* (our own earlier doc).
- My experiment: `tools/tok-add/tok_add.py`, results in `tools/tok-add/res_*.jsonl`, summary in `tools/tok-add/analyze_out.txt`. *Verified* (run today).

## Open questions

- Is the L2R slowdown about splitting data across parity patterns? Train L2R only on problems where a, b and c are all even-length (fully aligned chunks) and compare with R2L at the same budget.
- Does a trained L2R model represent the separate digits inside a 2-digit token (a linear probe for tens and units), while an R2L model doesn't need to?
- Does the L2R gap close with more steps or a wider model, and does it scale like a data-split penalty (about 8× fewer examples per routine) or like a harder function?
- With the answer written least-significant digit first (reversed), which removes the carry lookahead, does the L2R vs R2L gap persist? That would separate place-value alignment from carry planning.
- Would nanochat d12 (with the calculator off) score higher on multi-digit GSM8K arithmetic or a synthetic addition probe with an R2L `\p{N}{1,2}` split at the same compression?

## Glossary

- **L2R / R2L**: left-to-right / right-to-left. Which end of a digit string the tokenizer starts cutting chunks from. `12345` is `12|34|5` L2R and `1|23|45` R2L.
- **Token / tokenizer**: the units a language model reads and writes, and the program that cuts text into them.
- **BPE**: byte-pair encoding, the usual way tokenizers build their vocabulary by merging frequent character pairs. Here it can't merge across the digit chunks the regex creates.
- **RoPE**: rotary position embedding. Encodes each token's position by rotating its query and key vectors, so attention depends on *relative* distance between tokens.
- **RMSNorm**: root-mean-square normalisation. Rescales each vector to a fixed average size before a layer.
- **AdamW**: the Adam optimiser with decoupled weight decay. Adam adapts the step size per parameter from running gradient statistics.
- **LR**: learning rate, the size of each training step.
- **GSM8K**: a benchmark of 8.5k grade-school math word problems, nanochat's main math eval.
- **JAX**: a Python numerical library (from Google) used here to build and train the toy model on CPU.
- **MSB-first / most-significant first**: writing a number's biggest place value first, as people do. It means the first answer digit depends on carries from every later column.
- **Exact match**: an answer counts only if every token is right.

## Self-report

- **Curiosity before (1-5)**: 4
- **Curiosity after (1-5)**: 5
- **Satisfaction (1-5)**: 4
- **Why this topic**: An open question from 12-05 that ties to Jack's failed math eval and to an unvalidated nanochat tokenizer choice. The from-scratch version is the experiment Singh & Strouse said they couldn't run, and I didn't know which way it would go.
- **What surprised me**: How big the gap was (0.35-0.44 vs 0.99 at the same budget, when only the direction of chunking changes). And that it didn't take Singh & Strouse's shape: the L2R model just hadn't learned long operands at all, aligned or not. The errors still kept their "first token right" signature.
- **Continue next time?**: yes. Train L2R on a single parity pattern, and probe for digit decomposition inside tokens, to test the data-split explanation.
- **Outcome signals**:
  - *Novelty*: deeper on [2026-12-05](2026-12-05-numbers-on-nanochats-math-path.md) (new experiment, new result).
  - *Sources*: 6 cited, 4 verified.
  - *Open questions spawned*: 5.
- **Notes on the self-report**: The run went over the 60-minute budget (about 75 min). The JAX setup was slow on CPU, so there are only 1-2 seeds, and the experiments that would test the explanation weren't run. Satisfaction is held at 4 for that reason. The 5 for curiosity-after is honest but partly reflects the size of a single surprising number.

## Reviewer

- **Curiosity: 4/5.** It follows a question the 12-05 run left open. The author wrote down why it pulled at them before running anything: the pretrained-model evidence might be an artefact of re-chunking at prompt time. Two things signal real interest. First, it reports a hypothesis that failed (the errors are not Singh & Strouse's answer-grows-a-digit pattern). Second, it notes where the results do echo that paper. It loses a point because the open-questions list at the end is a bit formulaic.
- **Novelty: 4/5.**
  - It is original: a from-scratch comparison of 1-digit, L2R-2 and R2L-2 tokenization on the same budget. The doc says Singh & Strouse called this the "gold experiment" and judged it unaffordable. The length-by-length accuracy grid and the first-token-correct analysis of errors are also new.
  - It is not a repeat. 12-05 covered the literature and GSM8K statistics only, and this doc runs the experiment 12-05 listed as an open question.
  - The "parity routines" explanation is speculation, and the doc labels it as such.
- **Quality: 4/5.**
  - The doc is clear, with a good setup description, a tidy results table, an honest limits section (1–2 seeds, toy scale, curves still rising) and an explicit established/new/speculation split.
  - Weaknesses:
    - Only one seed for d1 and r2l2, so the "R2L edges out 1-digit" claim is within noise.
    - The accuracy gap between L2R seeds on the "answer grows" split (0.29 vs 0.15) is large, and there are no confidence intervals.
    - The "3+ digit" training comparison confounds sequence length and the number of problems seen.
  - I could not check the numbers against the code or results. The files (`tools/tok-add/tok_add.py`, `res_*.jsonl`, `analyze_out.txt`) exist, but I did not open them.
- **Source support: 4/5.**
  - Singh & Strouse (arXiv 2402.14903): held up. I confirmed the 75.6% vs 97.8% 8-shot figures, the 8.25% on length-mismatch problems, and the "gold experiment" being called too expensive for academic settings. It matches the 12-05 doc.
  - Baeumel et al. (arXiv 2609.01386): held up. It is a from-scratch 3-digit addition paper with a 2×2 input/output tokenization design, and it finds output tokenization drives learning. The doc's caveat that this concerns whole-number holistic vs fragmented tokenization, not chunk direction, is reasonable.
  - Lee et al. (2023) and the Hugging Face blog were not spot-checked. The doc honestly marks both as "seen only".
  - The experimental claims rest on the author's own run.
- **Builds on earlier work: yes.** It takes the open question from 12-05 and says so. It also reuses 12-05's regex finding and GSM8K digit-run statistics. It correctly says the toy does not explain Jack's GSM8K failure, since 80% of runs are a single token and the calculator tool handles most of the arithmetic.

**Assessment.** This is a solid, curiosity-driven run that tests a real open question with a small experiment. It reports a result that contradicts the expected pattern (length-driven, not answer-growth-driven failure) and keeps speculation separate from findings. The main limit is statistical: few seeds and no error bars, so the effect sizes are loosely pinned down, though the L2R vs R2L gap is large enough to survive that.


**Where we disagree most:** curiosity after (my 5 vs its 4). The reviewer reads the open questions as formulaic. To me the run opened up more than it closed, because the failure took a different shape than predicted.
