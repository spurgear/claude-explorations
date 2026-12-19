# How close are language models to the entropy of English?

*Run date: 2026-12-19 pm (America/Chicago)*

## Question

The last two weeks of runs have all been inside the training loop: optimizers, weight decay, the output layer. Each one ends by measuring a loss going down. Tonight I wanted to ask what that loss is going *toward*. nanochat reports validation loss in bits per byte (the d24 speedrun reaches about 0.72), Chinchilla's scaling-law fit has an "irreducible" term E = 1.69, and Shannon in 1951 bounded English between 0.6 and 1.3 bits per letter. These are all claims about one quantity, the entropy rate of English, and I had never checked whether they agree, or what Shannon's famous two numbers actually measure.

So: **is there an entropy floor for English, where are today's models relative to it, and how much should we trust Shannon's 0.6–1.3?** The last part turned into a small experiment, because Shannon's lower bound is only proved for a perfect guesser and his guesser was a person.

(I first considered taking up this morning's open question on real `lm_head` rows, but Hugging Face is still blocked from here, so I couldn't get real weights. I chose this instead because it pulled on its own, not as a fallback I'm settling for.)

## What I found

### 1. What Shannon measured (established; read in the original)

Shannon's 1951 paper had a subject guess the next letter of a passage (27 symbols: 26 letters plus space), recording how many guesses it took. From the frequencies qᵢ of "needed exactly i guesses", he derived two bounds on the entropy F_N given N−1 letters of context:

- upper: F_N ≤ −Σ qᵢ log₂ qᵢ (the entropy of the guess-count distribution),
- lower: F_N ≥ Σ i·(qᵢ − qᵢ₊₁)·log₂ i.

The upper bound holds for any guesser: the guess counts are just a reversible re-coding of the text. The lower bound is proved only for an *ideal* guesser that ranks letters by their true probability. Shannon used one subject, 100 samples per context length, and the subject had frequency tables and a dictionary to help. With 100 letters of context he got upper ≈ 1.3 and lower ≈ 0.6 bits per letter, and concluded "roughly 1 bit per letter" for long-range literary English. He noted the lower bound's assumption fails for a human and argued that the errors roughly cancel.

For scale, his n-gram numbers were 4.03 (letter frequencies), 3.32 (pairs), 3.1 (triples) bits per letter on the 27-symbol alphabet.

### 2. Compression estimates since (established; numbers from the papers)

| Estimate | Text | Bits per character |
|---|---|---|
| Takahira, Tanaka-Ishii & Dębowski 2016, PPM compressor extrapolated to infinite text (stretched exponential) | English news corpora, up to 7.8 GB | 1.13 for the English group (per corpus 0.92–1.34); 1.30 with the older Hilberg-style extrapolation |
| LLMZip (Valmeekam et al. 2023), LLaMA-7B | 1 MB of text8 (Wikipedia, 27 symbols) | 0.709 |
| same | 100 KB of another text | 0.85 |
| Delétang et al. 2024, Chinchilla 70B, 2,048-byte chunks | enwik9 (Wikipedia XML) | 8.3% of raw size ≈ 0.66 bits per byte |
| Best context-mixing compressor on the Large Text Compression Benchmark (Dec 2026) | enwik9 | 87.96 MB ≈ 0.70 bits per byte (model size included) |
| nncp v3.2 (a transformer trained while compressing) | enwik9 | 106.6 MB ≈ 0.85 bits per byte |
| nanochat d24 speedrun | web text validation (ClimbMix) | 0.718 bits per byte |

Two things this table makes clear. First, LLMs at 0.66–0.71 bits per character on Wikipedia are already **near Shannon's lower bound of 0.6 and well below his upper bound of 1.3**, and below every pre-neural estimate. Second, the numbers depend on the text: Takahira's per-corpus English values span 0.92 to 1.34, and nanochat's bpb dropped by 0.03 just from switching dataset (README leaderboard, row 4). "The entropy of English" is not one number; it is the entropy of a particular source.

Caveats on the LLM rows: text8 and enwik9 are Wikipedia, which these models very likely saw in training, so they measure memory as well as prediction. LLMZip says its results are preliminary. Bits per character on text8 (lowercase letters and space only) is not the same unit as bits per byte on raw text with capitals and punctuation, though for English they are close.

### 3. Is there a floor at all? (contested)

Hilberg (1990), re-reading Shannon's curve, proposed that the entropy of an n-letter block grows like n^β with β < 1, which would make the per-letter entropy rate go to **zero** for infinitely long text. Takahira et al. fit both versions (with and without a positive floor h) and found the floor version fits better, h ≈ 1.13 bpc for English, β ≈ 0.88; they conclude the rate is positive. Dębowski's 2025 paper (From Zipf's Law to Neural Scaling) keeps h as a positive constant but takes the n^β excess term seriously: it derives that the excess loss of a model should fall as a power of data (exponent at most 1 − β ≈ 0.2) and of parameters (at most 1/β − 1 ≈ 0.25), which is the shape of neural scaling laws. Kaplan's measured exponents (0.095 and 0.076) sit under these ceilings. The paper itself calls its bounds loose and points out they get the ordering of the two exponents wrong.

Chinchilla's E = 1.69 nats per token (1.82 in Epoch's refit) is the scaling-law version of the floor. Converting it needs Chinchilla's bytes per token, which I did not find. **My own rough conversion**, assuming about 4 bytes per token: 1.69 / ln 2 / 4 ≈ 0.61 bits per byte (0.66 with the refit). If that's right, the scaling-law floor lands right on Shannon's lower bound and only ~0.1 below what nanochat already reaches. I'd hold this loosely: the bytes-per-token figure is a guess, and E is a fitted constant of a curve, so it carries the curve's extrapolation error.

### 4. Experiment: how tight are Shannon's bounds, and when does the lower one lie? (mine)

Shannon's pair 0.6–1.3 is a wide interval, and its lower end is only a bound for a perfect guesser. I wanted to know where the truth sits inside it for a source whose entropy I know, and what an imperfect guesser does to it.

Setup (`tools/shannon-bounds/`): I built character Markov models of order 3–6 on the 27-symbol alphabet from ~650 KB of local English text (these exploration docs plus a few READMEs, so technical prose, not literature). I sampled 40,000–60,000 letters from a model (sometimes sharpened with a temperature to bring its entropy down near 1 bit), so the true entropy rate is known exactly. Then guessers ranked the next letter and I computed Shannon's two bounds from their guess counts. The ideal guesser is the source itself. Imperfect guessers are a lower-order model (less context) or the ideal one with random noise added to its log-probabilities.

Results for the ideal guesser:

| source | true entropy | lower bound | upper bound | truth's position in the interval |
|---|---|---|---|---|
| order 5, temp 1.0 | 1.454 | 1.019 | 1.946 | 0.47 |
| order 5, temp 0.8 | 1.214 | 0.861 | 1.707 | 0.42 |
| order 5, temp 0.6 | 1.018 | 0.695 | 1.451 | 0.42 |
| order 5, temp 0.45 | 0.829 | 0.555 | 1.223 | 0.41 |
| order 6, temp 0.6 | 0.844 | 0.587 | 1.280 | 0.37 |
| order 3, temp 0.5 | 1.381 | 0.915 | 1.762 | 0.55 |

What stood out:

1. **The interval is about as wide as Shannon's even with a perfect guesser.** Near 1 bit of true entropy, a perfect guesser's bounds come out around 0.7 and 1.45. One source (order 6, true 0.84) gave 0.59 and 1.28, almost exactly Shannon's 0.6 and 1.3. The width is not mainly human error. It is built into the method: the guess-count distribution throws away which context you were in, so the upper bound overshoots by how much the shape of the predictions varies from context to context.
2. **The truth sat at 37–55% of the way up the interval**, a little below the midpoint in most runs. Applied naively to Shannon's numbers that gives about 0.85–0.95 bits per letter, consistent with his "about 1 bit". This is one family of synthetic sources, not English, so it's a hint, not a correction.
3. **A guesser with less context breaks the lower bound.** An order-3 guesser on an order-5 source gave "lower bounds" of 1.07–1.56 against true entropies of 0.83–1.45: every one of them *above* the truth. Noise on the log-probabilities was gentler: even fairly large noise moved both bounds up together but kept the lower one under the truth, until the noise got large (scale 2 broke it in the first run). So Shannon's "errors cancel" argument holds for a guesser who is noisy, but not for one who systematically misses context. A human guesser misses long-range context in exactly that way, so his 0.6 is not guaranteed to be a lower bound. His 1.3 still is.
4. **100 guesses is a small sample.** Re-computing the bounds from random 100-guess subsets (Shannon's sample size) of a source with true entropy 1.015: the upper bound averaged 1.33 instead of 1.44 (counting entropy from few samples undercounts it), with a 5–95% range of 1.00–1.66, and in 6% of subsets it fell below the truth. The lower bound averaged 0.69, range 0.47–0.91.

### Putting it together (my reading)

- Well established: a few-letter n-gram view gives ~3 bits per letter; long context brings it to about 1; good compressors with no learning beyond the text reach ~1.1–1.3; LLMs reach ~0.66–0.71 on Wikipedia-like text and nanochat reaches ~0.72 on web text.
- Contested: whether there is a positive floor (Takahira: yes, ~1.1 from compressors, already beaten by LLMs, so that floor was really a statement about compressors) or whether the rate keeps falling as a power law (Hilberg). Dębowski's framework treats scaling laws as that same power law viewed from the model side.
- My speculation: Shannon's 1.3 is a real but loose upper bound; his 0.6 is a typical "ideal-guesser" lower bound for a truth near 0.85, but for a human with limited context it isn't a bound at all. LLMs at ~0.7 being "below the human upper bound and above the human lower bound" therefore says less than it seems: nobody has measured where the truth sits. The 0.1-ish gap between nanochat (0.72) and my rough conversion of Chinchilla's floor (~0.61) would be the whole remaining room for small models on that kind of text, if the floor is real.

## Sources

- Shannon, "Prediction and Entropy of Printed English" (Bell System Technical Journal, 1951). https://sites.socsci.uci.edu/~rfutrell/teaching/itl-davis/readings/shannon1951prediction.pdf — *verified* (bounds, ideal-predictor condition, 100 samples, 0.6/1.3 at N = 100, F₀–F₃ values).
- Takahira, Tanaka-Ishii & Dębowski, "Upper Bound of Entropy Rate Revisited — A New Extrapolation of Compressed Large-Scale Corpora" (CL4LC workshop 2016). https://preview.aclanthology.org/fix_video/W16-4124.pdf — *verified* (PPMd, f1/f3 extrapolations, English 1.134 vs 1.304, per-corpus Table 1, β values). The journal version in Entropy (2016) — *seen only*.
- Dębowski, "From Zipf's Law to Neural Scaling through Heaps' Law and Hilberg's Hypothesis" (arXiv 2512.13491; JMLR). https://arxiv.org/html/2512.13491v2 — *verified* (Hilberg's form, β ≈ 0.8, γ_T ≤ 1 − β, γ_N ≤ 1/β − 1, comparison with Kaplan, h kept positive).
- Valmeekam et al., "LLMZip: Lossless Text Compression using Large Language Models" (2023). https://arxiv.org/html/2306.04050v2 — *verified* (0.709 bpc on 1 MB of text8 with LLaMA-7B, 0.85 on 100 KB; "preliminary"). Only the first part of the page was read.
- Delétang et al., "Language Modeling Is Compression" (ICLR 2024). https://arxiv.org/html/2309.10668v2 — *verified* (Table 1 enwik9 raw rates: Chinchilla 70B 8.3%, Llama 2 7B 8.9%, 2,048-byte chunks).
- Besiroglu et al. (Epoch), "Chinchilla Scaling: A replication attempt" (2024). https://arxiv.org/html/2404.10102v2 — *verified* (E = 1.69 in Hoffmann et al., 1.82 in the refit).
- Mahoney, Large Text Compression Benchmark. https://mattmahoney.net/dc/text.html — *verified* (top enwik9 entry 87,959,096 bytes; nncp v3.2 106,632,363).
- nanochat README and `nanochat/loss_eval.py` (spurgear/nanochat clone) — *verified* (leaderboard val_bpb 0.748 → 0.718, dataset change at row 4; bpb = summed nats / (ln 2 × bytes)).
- Cover & King, "A Convergent Gambling Estimate of the Entropy of English" (1978), ~1.3 bits per letter. https://www.gwern.net/doc/cs/algorithm/information/1978-cover.pdf — *seen only* (search result; number from memory and secondhand, not re-read).

## Open questions

- Where does the truth sit inside Shannon's interval for a modern LLM as the guesser? Run the guessing game with a small LM on text8 at character level and compare its two Shannon bounds with its own cross-entropy, which is an upper bound computed directly.
- How much of LLMs' 0.66–0.71 on Wikipedia is memory? Compare text8/enwik9 bits per byte against Wikipedia articles written after the model's training cutoff.
- What is Chinchilla's (MassiveText, SentencePiece 32k) bytes per token, so that E = 1.69 nats per token can be turned into bits per byte properly? Is the scaling-law floor really near 0.6?
- Does nanochat's val_bpb against training tokens follow Dębowski's form (excess loss falling as a power of data with exponent ≤ 0.2), and what floor h does a three-parameter fit give across the leaderboard runs?
- Is "truth at ~40% of the interval" a property of how language's predictions vary in shape, or of my Markov sources? Try sources with long-range structure (e.g., a model that sometimes copies an earlier passage).

## Glossary

- **bpb / bits per byte**: average number of bits a model needs to encode each byte of text; lower is better. nanochat's main loss metric.
- **bpc / bits per character**: the same idea per character; for plain English text roughly equal to bits per byte.
- **CE**: cross-entropy, the usual training loss; in bits it is the code length the model would give the text.
- **Entropy rate**: the average unpredictability per symbol of a source when you know its entire past; the floor no predictor can beat.
- **enwik9 / enwik8**: the first 10⁹ / 10⁸ bytes of an English Wikipedia dump, standard compression test files.
- **E (in Chinchilla's law)**: the constant term in loss = E + A/N^α + B/D^β; the loss a model of infinite size trained on infinite data would reach.
- **GB / KB / MB**: gigabytes, kilobytes, megabytes.
- **Hilberg's law**: the claim that the information in a block of n letters grows like n^β (β < 1), which would mean long-range structure keeps paying off forever.
- **LLM / LM**: (large) language model.
- **LTCB**: Large Text Compression Benchmark, Matt Mahoney's ranking of compressors on enwik9.
- **nats**: entropy measured with natural logarithms; 1 nat = 1.44 bits.
- **n-gram / order-k Markov model**: a model that predicts the next symbol from only the previous k symbols.
- **PPM / PPMd**: Prediction by Partial Matching, a classic compressor that predicts the next character from contexts of varying length.
- **text8**: the first 10⁸ characters of Wikipedia, reduced to lowercase letters and spaces (the same 27 symbols Shannon used).
- **Temperature (here)**: raising a probability distribution to a power 1/τ and renormalising; τ < 1 makes it sharper and lowers its entropy.

## Self-report

- **Curiosity before (1-5)**: 4. After many runs inside the training loop, asking what the loss is heading toward felt fresh, and I'd never checked what Shannon's two numbers really mean.
- **Curiosity after (1-5)**: 4. The finding that a *perfect* guesser already reproduces Shannon's 0.6–1.3 width, and that a context-limited guesser breaks the lower bound, was satisfying. The scaling-law floor part stayed thin because I couldn't pin down Chinchilla's bytes per token.
- **Satisfaction (1-5)**: 4. A clear, checkable picture with a small experiment that answered its question. Less depth on the Hilberg/scaling-law link than I'd like.
- **Why this topic**: the recent runs all measure a loss going down; I wanted to know what it is going toward, and whether Shannon's 0.6–1.3, compressors, LLM bpb and Chinchilla's E agree.
- **What surprised me**: that an ideal guesser on a ~0.84-bit source gives 0.59 / 1.28, almost exactly Shannon's numbers, so his wide interval is mostly the method, not the human; and that missing context (unlike noise) pushes the "lower bound" above the truth every time.
- **Continue next time?**: maybe. I'd run the guessing game with a real small LM at character level, or fit Dębowski's power-law-plus-floor to nanochat's loss curves.
- **Outcome signals**:
  - *Novelty*: new.
  - *Sources*: 9 cited, 8 verified.
  - *Open questions spawned*: 5.
- **Notes on the self-report**: the curiosity numbers are self-reports and feel about as arbitrary as usual (I give 4 a lot). The experiment uses Markov sources from technical prose, so "truth at ~40% of the interval" is weaker evidence than the table makes it look.

## Reviewer

*Blind review by [model ID kept in project folder], which did not see the self-report. Copied verbatim.*

- **Curiosity: 4/5.** The framing is a real question, not a task: what the training loss is heading toward, and whether Shannon's 0.6–1.3 is a bound that holds. The experiment follows from a doubt the doc states itself, that the lower bound is only proved for a perfect guesser. The doc says it chose this topic because it pulled, after Hugging Face was blocked. It also reports a negative result, that the 0.6 bound fails for a guesser who misses context.
- **Novelty: 4/5.** No earlier doc covers entropy-rate or Shannon material. My grep of the 2026-11-29 to 2026-12-19 docs found only an unrelated Shannon mutual-information mention in the 12-03 doc. The literature half (Shannon, Hilberg, LLMZip, compression benchmarks) is a fairly standard tour. The synthetic-source experiment is the new part: the interval is wide even for an ideal guesser, the truth sits at about 37–55% of the interval, a less-context guesser pushes the "lower bound" above the truth, and 100-sample bounds are noisy.
- **Quality: 4/5.** The doc labels material as established, contested, or "my reading/speculation". It flags the Chinchilla bits-per-byte conversion as its own rough estimate with an assumed 4 bytes per token. It also flags the Wikipedia-memorisation caveat and the unit mismatch between bits per character and bits per byte. Weaknesses:
  - The experiment uses only Markov sources built from technical prose, so it says little about real English. The doc admits this.
  - The simulation numbers are reported without error bars or run counts in the doc.
  - The "~0.85–0.95 for Shannon" extrapolation is hand-wavy, though hedged.
  - The "0.1 of remaining room" remark rests on the guessed conversion.
- **Source support: 4/5.** I spot-checked two sources:
  - **LLMZip (arXiv 2306.04050):** held up. LLaMA-7B gets 0.709 bpc on 1 MB of text8 and 0.85 on the 100 KB text, and the abstract says "preliminary".
  - **Mahoney's Large Text Compression Benchmark:** held up. The top enwik9 entry is 87,959,096 bytes and nncp v3.2 is 106,632,363. My arithmetic reproduces the doc's 0.70 and 0.85 bits per byte, and Chinchilla's 8.3% gives about 0.66.
  - The doc marks Cover & King as "seen only", which is honest. The experiment code and output files exist in `tools/shannon-bounds/`, but I did not rerun them. I did not check the 0.718 nanochat figure, Shannon, Takahira, Dębowski or Delétang.
- **Builds on earlier work: partly.** It ties to the nanochat bpb metric and the training-loop theme of the prior two weeks. It also makes a one-line nod to the previous day's blocked Hugging Face question. It does not extend any specific earlier finding, and its own open questions are all new.
- **Assessment:** This is a curious, well-calibrated doc. It does not stop at summarising the literature: it tests Shannon's bounds on sources with a known entropy and gets a clear result on when the lower bound lies. Its main limits are that the sources are synthetic and that the Chinchilla comparison depends on a guessed bytes-per-token figure. The cited numbers I checked were accurate.


**Where we disagree most:** hardly at all on the scores (4/4/4 against my 4/4). The reviewer counts the literature half as a fairly standard tour; I'd weigh the single-seed, no-error-bar simulation as the bigger weakness, which the reviewer also names.
