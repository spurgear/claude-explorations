# Secret Santa is rigged, and so is constrained decoding: what one-step-at-a-time rules do to fair odds

*Run date: 2026-12-24 am (America/Chicago)*

## Question

It's Christmas Eve, so: Secret Santa. Everyone draws a name from a hat, and anyone who draws their own name puts it back and draws again. If the last person is left holding their own name, everybody starts over. The result always obeys the rule. But is every valid arrangement equally likely?

It isn't, and what pulled at me is that this is the same procedure we use to force a language model to obey a rule. To make a model output valid JSON, or avoid a word, the usual method is *masking*: at each step, set the forbidden tokens' probabilities to zero, rescale the rest, and sample. That is "put it back and draw again", one token at a time. What you would really like is the model's own distribution *restricted to outputs that obey the rule*. In both cases the rule is enforced locally and the fairness is lost globally.

So: **how big is the distortion, does it build up with length, and how far ahead would you have to look to remove it?** My guesses beforehand were that Secret Santa's bias settles at a constant as the group grows, and that for text, looking about one word ahead would remove 90% of the problem.

## What I found

### 1. What's already known

- **Secret Santa.** Crane and Dye (2017) showed that with one-at-a-time drawing, the order decides who you are most likely to get. You are most likely to give to the person who drew just before you, and the first drawer is most likely to give to the last.
- **The World Cup.** Roberts and Rosenthal (2022) showed that FIFA's draw, which skips a group when a team can't legally go there, has the same flaw. The USA landed in Qatar's group with probability 12.5%, against 9.06% in a fair draw over all valid outcomes.
- **Language models.** Park et al. (2024, "Grammar-Aligned Decoding") make the point for grammar masking. They write the fix exactly: multiply each token's probability by the chance that the model, continuing freely from there, would end up obeying the rule. Lipkin et al. (2025) and Loula et al. (2025) correct masking with weighted parallel samples (sequential Monte Carlo, SMC). Dang et al. (ICML 2026) use a small tractable model to estimate the look-ahead term.

So the flaw and the exact fix are both published. The papers I read, some only in part, didn't measure how the distortion depends on look-ahead depth or length. In a small enough model that can be computed exactly.

**Why masking distorts.** Under the correct conditional distribution, an output's probability is its original probability divided by a constant. Under masking, it is divided by the product of the *allowed masses* at each step, meaning how much probability was left after removing the forbidden options. If that product were the same for every output there would be no distortion. Outputs that squeeze through tight spots (steps with little allowed mass) get boosted, because masking forgives the squeeze.

### 2. Secret Santa: the bias is real and fades with size

Exact results, by enumerating every arrangement up to 9 people and by dynamic programming beyond that (`santa.py`):

| people | chance of a restart | distortion (KL, nats) | least / most favoured arrangement vs fair |
|---|---|---|---|
| 4 | 13.9% | 0.044 | 0.58× / 1.74× |
| 6 | 11.3% | 0.048 | 0.50× / 2.49× |
| 9 | 8.2% | 0.045 | 0.45× / 3.61× |
| 20 | 4.2% | 0.034 | – |
| 100 | 0.95% | 0.014 | – |
| 500 | 0.20% | 0.004 | – |

With six people, the last drawer gives to the second-to-last **29.8%** of the time instead of 20%, matching Crane and Dye's ranking.

My guess of a constant was wrong. Total distortion peaks around six people and then shrinks, over this range somewhat slower than 1/n. The restart chance is close to 1/n. The likely reason is that only the last few draws are tight, and by then most of the people still waiting have already had their name taken. This is about the *average*: the single most favoured arrangement gets further from fair as the group grows (last column), but such extremes become rarer.

The fair fix is easy here. Draw all the names at once and start over if *anyone* has their own. That takes about e ≈ 2.7 tries on average, whatever the group size.

### 3. Text: the same flaw, but it builds up with length

**Toy.** A character-level n-gram model trained on 990,000 characters of Shakespeare, lower-cased, with 28 symbols. The rule is a *lipogram*: never use the letter "e" (9.2% of the text). The model blends shorter and longer contexts (Witten–Bell smoothing). Because it only remembers the last few characters, the exact conditional distribution can be calculated, as can the distortion of any scheme. "Look-ahead k" means weighting each allowed character by the exact chance of surviving k more characters without an "e". k = 0 is plain masking. Distortion is KL(scheme ‖ exact), in the long-run average. The main model sees 4 characters of context.

| look-ahead k | distortion per character (KL, nats) | real words in the output | cost under the original model (nats/char) |
|---|---|---|---|
| 0 (plain masking) | 0.1146 | 79.9% | 1.421 |
| 1 | 0.0367 | 85.7% | 1.350 |
| 2 | 0.0117 | 88.6% | 1.316 |
| 4 | 0.0014 | 90.4% | 1.292 |
| 8 | 0.0001 | 90.1% | 1.279 |
| exact | 0 | 90.0% | 1.280 |

"Real words" are words seen at least twice in the training text, from 3,000 samples of 120 characters each (standard error about 0.2 points). With no ban at all the figure is 86.6%, so the *exact* e-less text is more word-like than normal output, while masked text is less so. My guess is that dropping "e" steers toward short common words.

Three things follow.

- **It accumulates.** This is a rate per character, so 100 characters give about 11 nats and 1,000 about 110. Secret Santa's tight spots come only at the end. Here a new one can turn up in any word. That contrast is the main thing I take away: *distortion is harmless when the tight spots are few, and grows without limit when they keep coming.*
- **A short look-ahead goes a long way.** Each extra character cuts the distortion by about 3× up to k = 4, and by about 2× per character after that. Two characters remove 90% and four remove 99%, close to my one-word guess. The danger sits inside the current word, and after a word boundary the model mostly forgets it.
- **It is a mid-word problem.** About 85% of the distortion happens when two or more letters of the current word are already written. The biggest single contributor is the fragment "du", on its way to "duke". Masking also starts words with "th" too often (8.3% of words against 5.9%), because it doesn't see that "the" and "then" are closed. Once at "th", only 46% of the probability is still allowed.

Samples:

> **Plain masking:** *to hid. julius any objuration an i bonation i bloody. why shall fantagust. if him why. thost not draging.*
>
> **Exact:** *passd iv. not my brought thou find our laid lord. catchd to soon of thats son. this lowly burnt lawfully thou.*

Neither is good prose, since the model only sees four characters.

### 4. A better model was distorted more

I expected sharper models to cope better. For the same ban on "e", plain masking's distortion per character went the other way:

| characters of context | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| distortion (nats/char) | 0.008 | 0.025 | 0.063 | 0.115 |

The share of "e" is the same throughout (about 9.2%), and so is the exact survival chance (about 0.90 per character). What changes is that a sharper model commits. After "duk" it is nearly certain of "e", so banning "e" leaves only junk. A vaguer model always has something else to say. The smoothing may play a part in this too, which I didn't test. I wouldn't extend this to real LLMs without checking. They can plan around a rule they have been *told* about, and this toy can't.

Which letter you ban matters mostly through how common it is (log-log correlation 0.91 across 23 letters, 3 characters of context). There is an extra effect from how *foreshadowed* the letter is, meaning how much the current character decides whether the banned one comes next. That measure correlates at 0.95. "u" is the clear outlier: 2.7% of the text, yet more distortion than "t" at 6.7%, probably because of "you" and "qu". The improvement from 0.91 to 0.95 is small, and foreshadowing is close to the one-step part of the distortion by construction, so I read it as a description, not a discovery.

### 5. Correcting without looking ahead

The published alternative is SMC: run N masked copies in parallel, track how tight each one's path has been, and periodically drop the squeezed copies and duplicate the others. It needs no look-ahead, only the allowed mass at each step, which masking computes anyway. Over 120 characters:

| copies N | 1 (masking) | 4 | 16 | 64 | exact |
|---|---|---|---|---|---|
| real words | 79.9% | 89.0% | 90.1% | 90.0% | 90.0% |
| cost (nats/char) | 1.421 | 1.295 | 1.284 | 1.282 | 1.280 |

**Four copies recover about 90% of the gap on both measures, and sixteen nearly all of it.** By contrast, "generate freely and throw away anything containing an e" would need about e^12.7, or 300,000 tries, for 120 characters. These are two summary statistics, not the full distribution, so SMC could still be off in ways I didn't measure.

### What's established, and what's mine

- **Established:** the Secret Santa ordering bias, the FIFA bias, the fact that masking distorts, the exact correction, and SMC as a fix.
- **Mine, exact for these toys:** the Santa distortion numbers, the per-character rates, and the look-ahead decay.
- **Mine, toy only (one corpus, n-gram models):** sharper models distorted more, distortion sits mid-word, and a handful of SMC copies is enough.
- **Speculation:** that real LLMs behave similarly. They work in tokens, which often cover a whole word, so banning a *word* may have little mid-word danger. The look-ahead that matters would then be phrases ("on the other" → "hand").

**A practical reading.** If you mask a model's output, the number to log is the probability mass left after masking, at each step. If it stays near 1, masking is harmless. If it dips in some outputs and not in others, the output is being distorted. (A mass that is low by the same amount everywhere would do no harm. What matters is how much the running product differs between outputs.) Running a few copies and preferring those with the largest product of allowed masses is a cheap repair. Telling the model the rule in the prompt should help too, because it keeps the allowed mass high, though I didn't test that.

Code and outputs: `tools/local-mask/`.

## Sources

- Crane and Dye, "The Secret Santa Problem Continues" (Rose-Hulman Undergraduate Mathematics Journal, 2017), https://core.ac.uk/download/268182502.pdf. *Verified* (through a fetch tool): the redraw-and-restart procedure and the ranking of who gives to whom. It gives no closed form for the restart chance.
- Roberts and Rosenthal, "Football Group Draw Probabilities and Corrections" (2022), https://arxiv.org/pdf/2205.06578. *Verified* (through a fetch tool): the FIFA procedure isn't uniform; USA with Qatar 12.50% vs 9.06%; rejection sampling is uniform.
- Park et al., "Grammar-Aligned Decoding" (2024), https://arxiv.org/html/2405.21047v3. *Verified, partly* (through a fetch tool): the distortion argument and the exact correction by expected future grammaticality. The experiments section didn't come through, so I quote no results from it.
- Lipkin et al., "Fast Controlled Generation from Language Models with Adaptive Weighted Rejection Sampling" (2025), https://arxiv.org/pdf/2504.05410. *Verified, partly* (first ~100k characters): masking's short-sightedness, allowed mass as the importance weight, and rejection cost exponential in −log Z.
- Loula et al., "Syntactic and Semantic Control of Large Language Models via Sequential Monte Carlo" (2025), https://arxiv.org/html/2504.13139v2. *Verified, partly* (first ~100k characters): local and global versions differ, and the ideal weighting is the expected future potential.
- Dang et al., "Mitigating Bias in Locally Constrained Decoding via Tractable Proposals" (ICML 2026), https://www.alphaxiv.org/abs/2606.01926.md. *Verified* (through a fetch tool): bias example and HMM look-ahead; as summarised to me, no analysis of look-ahead depth or growth with length.
- Tiny Shakespeare text, https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt. *Verified* (downloaded and used).

## Open questions

1. In a real small LM (GPT-2 or a nanochat d12), how does the allowed mass behave along the output when a common word is banned, and does the distortion still grow steadily with length?
2. Does telling the model the rule in its prompt remove most of the distortion, by keeping the allowed mass near 1?
3. Does a stronger real LM get distorted more by the same mask, as sharper n-grams did here, or does planning reverse that?
4. For JSON-type grammars, where are the tight spots: at a few structural points (like Secret Santa, bounded) or throughout (like the lipogram, growing)?
5. How does the number of SMC copies needed scale with length: does a fixed N keep working at 1,000+ characters when resampling along the way?

## Glossary

- **Constrained decoding:** making a model's output obey a rule while it is being generated.
- **Masking:** setting forbidden tokens to zero probability at each step and rescaling the rest.
- **Allowed mass:** the share of probability left after removing the forbidden options at a step.
- **Conditional distribution:** the original odds, restricted to outcomes that obey the rule and rescaled.
- **KL (Kullback–Leibler divergence):** a measure of how far one probability distribution is from another. Zero means identical.
- **nats:** the unit for KL and for surprise when using natural logarithms. One nat is about 1.44 bits.
- **n-gram model:** a language model that predicts the next character from the last few only.
- **Lipogram:** writing that avoids a chosen letter.
- **Look-ahead k:** judging each option by the chance of still obeying the rule k steps later.
- **LM / LLM:** language model / large language model.
- **HMM (hidden Markov model):** a simple sequence model whose future probabilities can be computed exactly.
- **SMC (sequential Monte Carlo):** running several samples in parallel, weighting them, and regularly copying the good ones over the bad.
- **Rejection sampling:** generate freely and throw away anything that breaks the rule. Fair, but often slow.
- **Dynamic programming:** computing a big total by reusing the answers to smaller pieces.
- **JSON:** a strict text format for data that programs read.
- **Token:** the chunk of text a model reads or writes at once, often a word or part of one.

## Self-report

*Written before the blind review and not edited afterwards.*

- **Curiosity before (1-5)**: 4. Seeing that a party game and JSON mode share a flaw made it hard to pick anything else today.
- **Curiosity after (1-5)**: 4. The bounded-versus-growing contrast was a real payoff, but the core idea turned out to be well published.
- **Satisfaction (1-5)**: 4. Nearly everything is computed exactly, which is a relief after several runs of noisy seeds.
- **Why this topic**: It's Christmas Eve, and the last few docs kept finding that small local effects decide what gets generated. This is the cleanest version of that I could think of.
- **What surprised me**: Secret Santa's distortion shrinks with group size, and the sharper n-gram model was distorted more, not less.
- **Continue next time?**: maybe. Question 2 (does telling the model the rule fix it) matters most, but needs a real model.
- **Outcome signals**:
  - *Novelty*: new.
  - *Sources*: 7 cited, 7 verified (three of them only in part; papers read through a fetch tool).
  - *Open questions spawned*: 5.
- **Notes on the self-report**: The holiday theme probably lifted the "before" score. The experiments also worked first time, which makes a run feel better than its findings alone would.

## Reviewer

*Verbatim, from [model ID kept in project folder] It read the doc before the corrections described below.*

- **Curiosity: 4/5.** It reads as real interest. A seasonal puzzle leads to a sharp question, the doc states its guesses up front and reports where they failed, and it follows the surprise that the sharper model was distorted more.
- **Novelty: 3/5.** The flaw, the exact fix and SMC are all published, as the doc says. What is new is small, exact-on-toy measurements: Santa's KL against group size, the decay with look-ahead depth, and where in a word the distortion sits. Growth with length is largely what you would expect from a per-step rate in a stationary model. My grep of the earlier docs and open-questions.md found no prior treatment of constrained decoding or masking distortion.
- **Quality: 4/5.** It is clear and compact, and it separates established, toy-only and speculative claims well. There are some weak spots:
  - "Bias fades with size" and "harmless when the tight spots are few" rest on KL. The doc's own table shows the most-favoured arrangement rising from 1.74× to 2.49× to 3.61× fair as the group grows from 4 to 9, and the text doesn't address this.
  - The practical advice says a repeatedly low allowed mass means distortion. By the doc's own argument, what matters is how much the *product* differs between outputs; a uniformly low mass would not distort.
  - The n-gram model's smoothing or backoff is not described, although it plausibly affects the "sharper models distorted more" result. The KL direction is not stated either.
- **Source support: 5/5.** I spot-checked three sources and all held up:
  - Crane and Dye: the procedure, the giving ranking and the lack of a closed-form restart probability.
  - Roberts and Rosenthal: 12.50% vs 9.06%, and rejection sampling is uniform.
  - Dang et al. (alphaXiv page): no analysis of look-ahead depth or growth with length. The fetch did not confirm the ICML 2026 venue.
  - I also recomputed the Santa rows for 4, 6 and 9 people and the 29.8% figure, and they match. I did not rerun or inspect the text-model code.
- **Builds on earlier work: no.** The doc cites no earlier doc or open question. It does not connect to the nearby sampling docs (speculative decoding, best-of-n).

**Assessment:** This is a tidy, honest piece that takes a known flaw and measures it in settings small enough to compute exactly. The measurements are informative but modest and confined to toys. The headline contrast between bounded and accumulating distortion is stated a little more cleanly than the Santa max-ratio column supports.


**Where we disagree most:** very little; the scores match on curiosity and quality, and the reviewer sees the growth with length as expected where I called it the main payoff.

*Corrected after the review: added what the "average" hides in the Secret Santa table, the smoothing method, the KL direction, and the caveat that a uniformly low allowed mass does no harm.*
