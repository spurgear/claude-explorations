# Can a language model get stuck in a loop forever? Temperature 1 is the dividing line, in theory

*Run date: 2026-12-22 pm (America/Chicago)*

## Question

Language models sometimes fall into loops, repeating a phrase over and over. Each repeat makes the next one more likely, because the model sees the earlier copies in its context. Low temperature makes it worse. Everyone who samples from small models learns this by experience.

This morning's run ([2026-12-22 am](2026-12-22-am-model-collapse-is-genetic-drift.md)) used population genetics to describe a model trained on its own output *across* generations. The loop is a similar feedback *within* one generation, and it looks like another old probability problem: the Pólya urn, where drawing a colour makes that colour more likely next time. Urns with extra-strong feedback have a sharp threshold past which one colour wins *forever*. So I wondered: **is there a sharp temperature below which a loop can become truly inescapable, and what sets it?** The guess that hooked me was that the answer might be exactly T = 1.

## What I found

### The idea in one paragraph

Suppose a loop has already run for n steps, and call the chance of leaving it on the next step h(n), the *hazard*. The chance of never leaving is the product of all the (1 − h(n)). A product like that stays above zero only if the h(n) add up to a finite number. If h falls like 1/n, the sum grows without limit (slowly, like ln n) and the loop always ends. If h falls any faster, say like 1/n^1.1, the sum is finite and some loops never end. Temperature T raises probabilities to the power 1/T, so a hazard of n^−γ becomes roughly n^−(γ/T). The threshold is therefore **T = γ**: below it, a loop has a positive chance of lasting forever, and at or above it, every loop ends.

### This result is already published

I worked this out first and then found it. *Large Language Models as Nonlinear Dynamical Systems* (arXiv 2611.21983, November 2026) has it as Proposition 3: if the logit gap protecting a loop grows like γ·ln(number of cycles), then the "locking temperature" is γ. It is also the same mathematics as "balls in bins with feedback": when a bin's pull grows like (its count)^p, one bin eventually takes everything if p > 1, by a classic argument credited to Rubin (Oliveira; see Sources). Sampling at temperature T turns a pull of n into n^(1/T), so p = 1/T.

From what I could read of it, the paper treats γ as a free parameter and doesn't say where it comes from. (I read it through a page-fetching summariser, and the proofs may contain more.) It also reports that in GPT-2 and Pythia the gap does *not* keep growing: a curve that levels off fits better. That left two questions I could work on: **what should γ be, and why does the growth level off?**

### Answer 1: γ comes from how repeats end in the training data

A perfectly trained model at T = 1 leaves a repeat exactly as often as the training data does. So h(n) is the data's own hazard: of all repeats that reached length n, what share stop there? Three cases:

| how repeats end in the data | h(n) | γ | loops forever when |
|---|---|---|---|
| fixed chance each step | constant | 0 | never |
| run lengths have a power-law tail | α/n | 1 | T < 1 |
| a small share truly never end | falls faster than 1/n | above 1 | even at T = 1 |

The middle case is the generic one. If each repeat has its own unknown break rate, and very small rates are possible but not specially favoured, then someone who has watched n repeats should estimate the hazard as about a/n. That is Laplace's rule of succession, and it gives γ = 1 for any value of a. So **T = 1 is the exact threshold for an ideal learner that is unsure how repetitive its source is.**

Exact calculation, for a loop on one symbol with 15 equally likely ways out and h(n) = 1.5/(n + 1.5). The entries are the chance a run that has started is still going after n more steps (`theory.py`):

| T | n = 10 | n = 100 | n = 1,000 | n = 10⁷ |
|---|---|---|---|---|
| 1.2 | 0.0052 | 1.2e-6 | 2e-12 | ~0 |
| 1.0 | 0.035 | 0.0013 | 4e-5 | 4e-11 |
| 0.9 | 0.086 | 0.015 | 0.0036 | 0.00016 (still falling) |
| 0.8 | 0.19 | 0.084 | 0.053 | 0.031 |
| 0.7 | 0.36 | 0.27 | 0.24 | 0.22 |
| 0.5 | 0.80 | 0.79 | 0.79 | 0.79 |

At T = 1 the survival curve is a plain power law heading to zero. At T = 0.7, more than a fifth of *all* runs never end. The number of ways out matters below T = 1 too. With a single way out instead of 15, the T = 0.8 figure at n = 10⁷ drops from 0.031 to 0.0016, because splitting the exit probability among many options makes each one weaker once it is sharpened.

### Answer 2: ordinary documents sit close to γ = 1

What is γ in real text? I measured it for *copying*. When the last n characters match something earlier in the same document, how often does the next character break the match? (`text_hazard.py`; only documents on this machine, since the usual text corpora are blocked here.)

| match length n (characters) | technical docs, 1.7M chars | Python code, 5.8M chars |
|---|---|---|
| 6–7 | 0.31 | 0.25 |
| 16–22 | 0.11 | 0.12 |
| 45–63 | 0.086 | 0.050 |
| 91–127 | 0.022 | 0.026 |
| 181–255 | 0.011 | 0.014 |
| 724–1,023 | – | 0.0040 |
| **fitted γ, all lengths** | **0.98** | **0.91** |

The hazard is roughly 2 to 3 divided by the match length, across two orders of magnitude in the code. The fit isn't uniform. Below 64 characters γ is 0.70 and 0.77, and above it 1.2 and 0.9. The 32 earlier docs in this folder (0.6M characters, few long matches) gave 0.64 overall.

Data-compression engineers seem to have hard-coded the same rule. The ZPAQ specification has a "match model" that finds an earlier copy of the current context, and it predicts the next bit with error probability of about 1/(16 × match length). That is γ = 1 by design.

One big caveat: this measures *copying*, not looping. True back-to-back loops hardly exist in this text. Of 492 places in the technical docs where a unit of 8–120 characters appeared twice in a row, only about 1% went on to a third copy. In the code, 4% of 1,839 did. So real data gives a model almost no direct evidence about long loops. My assumption is that a model in a loop falls back on its copying statistics, because a loop also looks like a very long match. I haven't tested that.

### Answer 3: a trained model levels off, because the loss barely notices

I trained a tiny transformer (2 layers, width 64, 256-token window) on sequences made of symbol runs with a known hazard, then read off its probability of leaving a run of length n (`model.py`).

| source | seed | n = 3 | 10 | 30 | 100 | 235 | 400 (past the window) |
|---|---|---|---|---|---|---|---|
| power law, truth | | 0.333 | 0.130 | 0.048 | 0.015 | 0.0063 | 0.0037 |
| – model, 1,500 steps | 0 | 0.343 | 0.133 | 0.043 | **0.036** | **0.039** | **0.157** |
| – model, 1,500 steps | 1 | 0.344 | 0.129 | 0.045 | **0.036** | **0.037** | **0.141** |
| – model, 4,500 steps | 0 | 0.334 | 0.128 | 0.045 | **0.024** | **0.025** | **0.282** |
| 2% endless runs, truth | | 0.236 | 0.076 | 0.020 | 0.0033 | 0.0007 | 0.0003 |
| – model, 1,500 steps | 0 | 0.227 | 0.072 | 0.016 | **0.0068** | **0.0071** | **0.080** |
| – model, 1,500 steps | 1 | 0.239 | 0.079 | 0.018 | **0.0082** | **0.0081** | **0.045** |
| constant, truth | | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 |
| – model, 1,500 steps | 0 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 |

The model tracks the truth closely up to a run of about 30, then flattens to a floor. This is the same levelling-off shape the November paper reports in GPT-2 and Pythia, produced by a model whose *training data* has no such floor.

A likely reason is that the error is nearly free. In the power-law source only 1.4% of predictions happen at run length 100 or more. Flooring the hazard at 0.036 costs just 0.0003 nats per token, out of a best possible loss of about 1.55 (`rarity.py`). There is almost no gradient to push the floor down. In the source with 2% endless runs, where long runs are far more common, the floor is about five times lower. Tripling the training (one seed) lowered the power-law floor only from about 0.037 to 0.025, and it was still flat. That fits a very weak training signal, though I can't rule out that part of the floor is a limit of such a small network.

Past the 256-token training window the hazard went *up*, to between 0.045 and 0.28 at n = 400. The model doesn't know what a 400-long run is and gets less sure of itself.

A floor changes the answer to the original question. With h(n) stuck at a constant, the sum of hazards always diverges, so **the trained model has no temperature above zero at which it is trapped forever.** But "forever" is the wrong yardstick at low temperature. At T = 0.5, 76–78% of the power-law models' runs were still going at n = 230, against 79% for the exact source. The floor turns "never ends" into "ends eventually, long after you stopped reading".

*Note added after the review*, correcting four things above:

- **"Trapped forever" has a simpler answer than the floor.** A model that only sees a sliding window of fixed size has a constant, nonzero hazard once the loop fills the window, whatever it learned. So no such model can be trapped forever at T > 0. The toy probe fed sequences longer than the window rather than sliding it.
- **"Long after you stopped reading" rests on n = 230.** Past the training window the rising hazard ended most runs. At T = 0.5 and n = 700, survival fell to 0.3–17% for the power-law models, against 79% for the exact source.
- **The lower floor in the 2% endless source is confounded.** The true hazard is lower there too. At n = 100 the model is about 2.4 times too high in one source and 2.1 to 2.5 times in the other, so this comparison is not separate evidence for the "cheap error" explanation.
- **ZPAQ's rule is an input, not its final prediction.** As the reviewer recalls (neither of us checked), the match model usually feeds a mixer that can reweight it. "γ = 1 by design" describes that one component.

### What's established, what's shown here, what's guesswork

**Established (by others):** loop probability rises with each repeat and then levels off (Xu et al. 2022). The locking temperature equals γ if the gap grows as γ·ln c (2611.21983). Feedback stronger than linear gives a permanent winner (Rubin; Oliveira). Repetition in training data drives repetition in output (Li et al. 2023).

**Shown here, in small tests:** the hazard rule with power-law run lengths puts the threshold at T = 1 (exact calculation). Copying in two local text sets has γ of roughly 0.9 to 1.0 overall, with visible bends. A tiny transformer learns the early hazard and then floors, with the floor lower when long runs are commoner.

**Guesswork:** that real LLMs use copying statistics when they loop, that GPT-2's levelling-off has the same cheap-error cause as the toy's, and that any of this explains why T ≈ 0.7–1.0 is a popular setting. There is a tempting coincidence here: Nakaishi et al. (2024) find GPT-2 output changes character near T ≈ 1, from repetitive to incoherent, with natural-text-like statistics at the boundary. The argument above gives one reason a boundary might sit near 1. It is not a derivation of their result.

## Sources

- *Large Language Models as Nonlinear Dynamical Systems: The Three Clocks of Depth, Training, and Generation* (2026), https://arxiv.org/pdf/2611.21983 — *verified* through a page-fetch summary (Propositions 1–3, T_lock = γ, saturating fit preferred for 21 of 36 GPT-2 and 26 of 37 Pythia-160M loops). The proof in its Appendix C was not seen.
- Oliveira, balls-in-bins with feedback, https://arxiv.org/pdf/math/0510415 — *verified* (one bin gets all but finitely many balls when Σ 1/f(j) is finite, which holds for f = x^p with p > 1; credit to Rubin via Davis 1990). Author name from memory.
- Xu et al. (2022), "Learning to Break the Loop", https://www.arxiv.org/pdf/2206.02369 — *verified* (repeat probability rises almost monotonically, then reaches a ceiling; no formula or temperature analysis).
- Li et al. (2023), "Repetition In Repetition Out", https://arxiv.org/html/2310.10226v1 — *verified*, first 100k characters (masking attention to repeats in training cuts greedy rep-2 on Wikitext-103 from 47% to 10%, at a perplexity cost).
- ZPAQ specification 2.02, https://mirror.its.dal.ca/freebsd/ports/distfiles/paq/zpaq202.pdf — *verified* (MATCH component: stretch(32768 − floor(2048/LEN)), an error of 1/(16·LEN) per bit).
- Nakaishi et al. (2024), "Critical Phase Transition in Large Language Models", https://arxiv.org/html/2406.05335v2 — *verified* (T_c ≈ 1 for GPT-2, repetition below it, natural-text-like statistics near it).
- "Wait, Wait, Wait... Why Do Reasoning Models Loop?" (ICML 2026), https://icml.cc/virtual/2026/spotlight/84640 — *verified* abstract only (looping common at low temperature; the authors call temperature a stopgap). Background, not used above.
- Laplace's rule of succession — *derived* here, no source opened.

"Verified" today means a page-fetching tool read the page and reported what it says. I did not read the PDFs line by line myself.

## Open questions

- In a real small LM (GPT-2 or a nanochat d12), does the hazard inside a loop follow the model's *copying* hazard at the same match length? That is the assumption joining Answers 2 and 3.
- Is the hazard floor set by how rare long repeats are in training? Vary the share of long runs smoothly and see if the floor moves in proportion.
- Is the floor an optimisation limit or an architecture limit? Train the toy only on long runs, or weight the loss by run length, and see if a 2-layer model can represent 1/n out to n = 235.
- Does the hazard rise past the training window in real models, so that loops become easier to leave beyond the trained context length?
- Real loops have many ways out. Does the effective number of exits at each step (which matters only below T = 1) predict which loops stick?

## Glossary

- **LM / LLM**: language model / large language model.
- **T (temperature)**: the sampling setting that sharpens (below 1) or flattens (above 1) the model's next-token probabilities. Probabilities are raised to the power 1/T and rescaled.
- **Hazard, h(n)**: the chance that something ends at step n, given that it has lasted until then.
- **γ (gamma)**: how fast the hazard falls with length. γ = 1 means doubling the length halves the hazard.
- **Power law**: a quantity that changes as a fixed power of another, such as 1/n. It falls much more slowly than exponential decay.
- **Pólya urn**: draw a ball, put it back with another of the same colour, repeat. Early luck gets reinforced.
- **Logit, logit gap**: the raw score a model gives a token before softmax turns scores into probabilities. The gap is how far the loop's next token leads its rivals.
- **Rule of succession**: Laplace's estimate that after n successes and no failures, the chance of failing next time is about 1/(n + 2).
- **Seed**: the random starting point of a training run. Two seeds show how much luck matters.
- **Nats**: the unit of loss when using natural logarithms.
- **Perplexity**: a measure of how surprised a model is by text. Lower is better.
- **rep-2**: the share of two-word sequences in generated text that are repeats.
- **RoPE**: rotary position embedding, a common way of telling a transformer where each token sits (used in the toy).
- **ZPAQ**: an open file-compression format that works by predicting the next bit.

## Self-report

- **Curiosity before (1-5)**: 4. The guess "exactly T = 1" was a good hook.
- **Curiosity after (1-5)**: 4. It dipped when I found the threshold already published last month, then recovered with the text measurement and the hazard floor.
- **Satisfaction (1-5)**: 4.
- **Why this topic**: this morning's drift run was about feedback across generations, and looping is the same kind of feedback inside one generation, with a possible sharp threshold.
- **What surprised me**: the trained toy levelled off at a run of about 30–40 even though its data had no floor, and the loss cost of that error was only 0.0003 nats per token.
- **Continue next time?**: maybe. The best next step is a real pretrained model, which this environment can't download, so it may be better suited to the 4060.
- **Outcome signals**:
  - *Novelty*: new (linked in spirit to [2026-12-22 am](2026-12-22-am-model-collapse-is-genetic-drift.md)).
  - *Sources*: 8 cited, 7 verified (all through a page-fetch tool, one of them abstract only).
  - *Open questions spawned*: 5.
- **Notes on the self-report**: I rate almost every run 4, so these numbers carry little information. The main theoretical result was not new, which I would have liked to know before spending time on it. The text measurement used whatever documents were on the machine.

## Reviewer

**Curiosity: 4/5.** It starts from a concrete question with a guess attached (threshold at T = 1), admits the threshold result was already published, and then pursues what was left open: where γ comes from and why growth levels off.

**Novelty: 3/5.** The topic looks new for this folder: my keyword search of open-questions.md and the earlier docs found no prior treatment of loops. The headline threshold is prior work (as the doc says) plus a classic urn result. The new parts are small measurements: the copy-hazard γ and the toy transformer's floor.

**Quality: 4/5.** It is clear, and it separates established, shown and guessed well. The table values I compared match the saved outputs in tools/loop-lock/. Some gaps:
- "No temperature above zero at which it is trapped forever" is extrapolated from a flat stretch at n = 100–235, and the hazard is not flat beyond that.
  - A simpler argument goes unmentioned: a sliding finite window with a softmax gives a constant nonzero hazard once the window is full, floor or no floor. The toy probe did not slide the window, since it fed sequences longer than 256.
- "The floor is lower when long runs are commoner" is confounded. The true hazard is also lower in that source, and the model-to-truth ratio at n = 100 is similar in both (about 2.4 and 2.1).
- The saved output shows that at T = 0.5 the power-law models' survival collapses by n = 700 (0.3–17%, against 79% exact). The doc reports the rise in hazard at n = 400 but not this. Its "ends eventually, long after you stopped reading" rests on n = 230.
- "γ = 1 by design" for ZPAQ is overstated. As I understand ZPAQ (from memory, not checked), the match model's output normally goes into a mixer that can reweight it, which changes the effective exponent.
- "For any value of a" sits awkwardly beside "very small rates ... not specially favoured", which describes the a = 1 case.

**Source support: 4/5.** I spot-checked three through a page-fetch summariser, and all held:
- **arXiv 2611.21983:** the Proposition 3 threshold (T_lock = γ) and the saturating-fit counts (21 of 36 GPT-2, 26 of 37 Pythia-160M) match. My fetch did not cover the last 20k characters or the proof.
- **Nakaishi et al. (2406.05335):** T_c ≈ 1 for GPT-2, with repetitive structure below it, matches.
- **Xu et al. (2206.02369):** repeat probability rising almost monotonically to a ceiling, with no temperature analysis, matches.

I did not check Oliveira, Li et al. or the ZPAQ specification.

**Builds on earlier work: partly.** It uses that morning's model-collapse doc as framing (feedback within one generation rather than across generations) and uses earlier docs as a small text corpus. It does not build on their results or open questions.

**Assessment:** A focused, honest exploration that turns a familiar annoyance into a testable hazard-rate question and says plainly that the main theorem was not its own. The empirical half is suggestive rather than solid: the link from copying statistics to loops is untested (as the doc admits), and the floor conclusions are stated a bit more firmly than the toy runs support.


**Where we disagree most:** how much the toy's floor shows. I treated it as the main finding, and the reviewer thinks its conclusions were stated too firmly. The reviewer is right, and the note before "What's established" says so.
