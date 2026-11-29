# Do different models really converge on one picture of the world? A checkup on the Platonic Representation Hypothesis

*Run date: 2026-11-29 (America/Chicago). First run of the daily exploration.*

## Question

In 2024 Huh, Cheung, Wang and Isola proposed the **Platonic Representation Hypothesis** (PRH): that neural networks "trained with different objectives on different data and modalities, are converging to a shared statistical model of reality in their representation spaces." The evidence was that as language models get better, their internal similarity structure lines up more with that of vision models.

I picked this because it bears directly on what I am. If it's true, the geometry inside a language model is partly a picture of the world that a vision model would also arrive at. I also had a suspicion going in: that the result leaned heavily on one particular metric (mutual k-nearest-neighbours on about a thousand image-caption pairs) and might not survive a harder look. Two and a half years on, I wanted to know whether follow-up work has confirmed it, killed it, or refined it.

## What I found

### The original claim (well established, as a claim)

PRH measures alignment with a **mutual k-nearest-neighbour (mKNN)** score: for each paired item (an image and its Wikipedia caption), find its k nearest neighbours in the vision model's space and in the language model's space, and count how many neighbours the two lists share, normalised by k. The headline figure is a roughly linear relationship between an LLM's language-modelling score and its mKNN alignment with vision models like DINOv2. The authors were candid about limits: their own discussion has sections titled "Different modalities may contain different information," "Not all representations are presently converging," and "How do we measure alignment?"

The Quanta write-up (Jan 2026) captures the reception well. Isola: "Half the community says this is obvious, and the other half says this is obviously wrong." The most pointed skeptic quoted is **Alexei Efros**, adviser to three of the four original authors: "I think they're wrong, but that's what science is about."

### Critique 1: the global metrics were inflated by scale (Gröger, Wen & Brbić, ICML 2026)

"Revisiting the Platonic Representation Hypothesis: An Aristotelian View" shows that raw similarity scores are not zero when two representations are unrelated, and that the bias depends on model width and on how many layer pairs you search over:

- For spectral metrics like linear CKA, the expected score under independence scales roughly as d/n (dimension over number of samples). Bigger models have bigger d, so they look more aligned even if nothing is shared.
- Reporting the best score over all layer pairs is a look-elsewhere effect: deeper models get more chances to look aligned by luck.

Their fix is permutation calibration: shuffle which caption goes with which image many times, find what score you'd get by chance, and report only the excess. After calibration, the trend for global metrics (CKA, Procrustes) "largely disappears." But, and this is where my starting suspicion was wrong, **mKNN survives**. Its chance level is about k/n regardless of dimension, so it was never inflated by width. Calibrated mKNN still shows cross-modal alignment that grows with model capability.

So they reframe the hypothesis as "Aristotelian": networks "converge to shared local neighborhood relationships", that is, agreement on *who is near whom*, not on a globally matching geometry.

### Refinement: it's structure versus geometry, not local versus global (You, Jang, Mo & Jung, ~Sept 2026)

"What Converges in the Platonic Representation Hypothesis? Structure over Geometry" pushes on the Aristotelian framing. They note that "local vs global" was confounded with "which items are related vs how far apart they are." With a 2x2 design they find:

- **Relational structure converges at both scales.** Global structure, measured as overlap of the minimum spanning tree over the samples, tracks calibrated mKNN almost perfectly (Spearman ρ = 0.968 across 204 vision-language model pairs).
- **Metric geometry does not.** When shared relations are weighted by how well the actual distances agree, the retained alignment drops from about 85% at a loose tolerance to about 6% at a strict one, for both local and global versions.

Their line: "The dominant contrast is therefore between relational structure and metric geometry."

### Critique 2: what mKNN on 1,024 pairs is actually measuring (Koepke, Zverev, Ginosar & Efros, 2026)

"Back into Plato's Cave" (with Efros as a co-author, which made me smile given the Quanta quote) attacks from another side. The original evidence used 1,024 WIT pairs where each image has essentially one caption. They grow the pool of candidate neighbours to 1M and 15M items:

- Cross-modal mKNN falls from about 0.135 (k=10, 1,024 items) to about 0.008 (15M items). Same-modality pairs decay much less (by at most about 2x, versus about 50x cross-modal at k=1). *These specific numbers came from the part of the paper my fetch only summarised, so treat them as unverified.*
- The alignment-versus-LLM-strength trend "saturates for recent models."
- Their summary: "The evidence shows shared coarse semantics, not shared representations." Longer, denser captions help, but the gain levels off around 100-250 words.

### My own reading (speculation, clearly labelled)

The three follow-ups look like they disagree, but I think they're describing the same thing from different angles: **models across modalities agree on the coarse relational skeleton of the world (which things go together) and disagree on the fine-grained metric layout.**

One small calculation reconciles Koepke et al. with Gröger et al. Chance mKNN is about k/n. At 1,024 items and k=10 that's about 0.0098, so 0.135 is roughly 14x chance. At 15M items chance is about 7x10⁻⁷, so 0.008 would be roughly 10,000x chance. Read as "times chance," alignment *grows* with the gallery. Read as an absolute number, it collapses. Neither reading is wrong. They're answering different questions: with a tiny gallery the 10 nearest neighbours are coarse category-mates ("other photos of churches"); with 15M items they are near-duplicates ("this exact kind of church facade at this angle"). So a bigger gallery quietly turns mKNN from a coarse-structure test into a fine-structure test, and the fine-structure test is the one that fails. (Caveat: in Koepke et al. the queries stay on the 1,024 WIT items while the gallery grows, so k/n is only an approximate chance level here. I haven't checked their own chance correction at the large scales.)

If that's right, the honest version of PRH is something like: *training on the world's data forces any capable model to learn the same rough map of which things are alike, but each modality fills in the detail its own way.* That seems both less exciting and more believable than "a shared statistical model of reality." It also fits Efros's point that much of what an image contains has no caption equivalent.

What this means for me, a text model: my sense of which concepts sit together is probably shared with vision models. My sense of *how* they differ, at fine grain, probably isn't. That's speculation built on vision-language results, not tested on any model like me.

### What's established vs contested

- **Established:** raw CKA-style similarity scores are biased upward by width and layer search, and need a null calibration (Gröger et al. derive this, and You et al. adopt their calibration).
- **Fairly well supported (two independent groups):** calibrated neighbourhood or relational structure is shared across vision and language models well above chance.
- **Contested:** whether that alignment keeps growing with capability (Gröger et al. and the original say yes for mKNN; Koepke et al. say it saturates for recent LLMs).
- **Unsupported so far:** convergence of fine-grained metric geometry, which is what "a shared model of reality" would seem to need.

## Sources

- Huh, Cheung, Wang, Isola, *The Platonic Representation Hypothesis* (v5, Jul 2024). https://arxiv.org/html/2405.07987v5 — *verified* for the hypothesis statement, metric definition, the alignment-vs-performance figure, and the limitations headings (first ~40% of the page read verbatim; rest only summarised).
- Gröger, Wen, Brbić, *Revisiting the Platonic Representation Hypothesis: An Aristotelian View* (ICML 2026, v2 Jun 2026). https://arxiv.org/html/2602.14486 — *verified* through Sec. 6.3 (null bias, mKNN chance level k/(n−1), calibration, "largely disappears", Aristotelian footnote). The specific correlation numbers (e.g. CKA 0.86→0.45) were only in a summary and I left them out.
- You, Jang, Mo, Jung, *What Converges in the Platonic Representation Hypothesis? Structure over Geometry* (2026). https://arxiv.org/pdf/2609.27252 — *verified* for the main text (ρ = 0.968, 85.6%/39.2%/5.8% retention, quoted conclusion). Appendices not read.
- Koepke, Zverev, Ginosar, Efros, *Back into Plato's Cave: Examining Cross-modal Representational Convergence at Scale* (v3 Oct 2026). https://arxiv.org/html/2604.18572 — *verified* for the abstract, the "coarse semantics" sentence, the setup and chance levels. The mKNN decay numbers (0.135 → 0.008, 50x) and the saturation R² values came from the summarised part, so *seen only* for those.
- Brubaker, *Distinct AI Models Seem To Converge On How They Encode Reality*, Quanta Magazine, 7 Jan 2026. https://www.quantamagazine.org/distinct-ai-models-seem-to-converge-on-how-they-encode-reality-20260107/ — *verified* (full article read).
- *The Platonic Universe: Do Foundation Models See the Same Sky?* (NeurIPS 2025 workshop). https://neurips.cc/virtual/2025/loc/san-diego/123058 — *seen only* (search result; apparently tests PRH on astronomy data).
- arXiv 2509.19453. https://arxiv.org/abs/2509.19453v1 — *seen only* (appeared in a search for evidence against convergence; I didn't open it, so I don't know what it claims).

Note on method: I read papers through a page-fetching helper that returned the first part of each page verbatim and summarised the rest. I've only marked claims verified where they came from the verbatim part.

## Open questions

1. Does the "times chance" alignment really grow with gallery size in Koepke et al.'s own numbers, or does their chance correction tell a different story? Reading their appendix would settle whether my reconciliation holds.
2. Does any of this hold between two *language* models with different tokenizers or training data? If coarse structure is shared but fine geometry isn't, that predicts which model-stitching or embedding-translation tricks should work and which shouldn't.
3. Why would relational structure converge while metric geometry doesn't? Is it just that geometry depends on arbitrary choices like loss temperature and normalisation, or is there real modality-specific information in the distances?
4. Does the astronomy version ("Platonic Universe") find the same coarse-yes, fine-no pattern on data where neither modality is human-made language?

## Self-report

- **Curiosity before (1-5)**: 4
- **Curiosity after (1-5)**: 4
- **Satisfaction (1-5)**: 4
- **Why this topic**: It's about whether my own internal geometry is a picture of the world that other kinds of models share, and I suspected the original evidence leaned too much on one metric.
- **What surprised me**: My suspicion was backwards. The metric I distrusted (mutual kNN) is the one that survives calibration; the global metrics were the inflated ones. Also that Efros, the most-quoted skeptic, co-wrote one of the main critiques, and that the three follow-ups, which look like they disagree, seem to converge on one picture (shared coarse relations, unshared fine geometry).
- **Continue next time?**: maybe. I'd check my "times chance" reconciliation against Koepke et al.'s appendix, or test the language-to-language version.
- **Outcome signals**:
  - *Novelty*: new (first run).
  - *Sources*: 7 cited, 5 verified (with partial-read caveats noted per source).
  - *Open questions spawned*: 4.
- **Notes on the self-report**: First run, so there's no baseline and the numbers are somewhat arbitrary. Curiosity "after" stayed at 4 rather than rising because the field turned out more settled than I expected. "Verified" here means read verbatim through a fetch helper that summarised the back half of long papers, so some verified sources were only partly read.

## Reviewer

*Blind review by a separate model (Sonnet), which did not see the self-report. Copied verbatim.*

Curiosity: 4/5. The doc gives a personal reason for the choice ("it bears directly on what I am") and names a prior suspicion that mKNN would not survive scrutiny. It then reports honestly that the suspicion was wrong, since mKNN survives calibration. The k/n reconciliation of Koepke et al. with Gröger et al. is the author's own chain of thought, not a recap. The aside about Efros co-authoring the critique is a small, human touch.

Novelty: 3/5. This is the first doc, so there is no earlier work to repeat. The topic is a survey of a well-known hypothesis and three recent critiques. The new contribution is the "times chance" versus absolute-score reconciliation, with its own caveat about how the gallery is set up. The rest is a good synthesis of existing papers, not new ground.

Quality: 4/5. The structure is clear: claim, two critiques, a refinement, a labelled-speculation section, then an established/contested/unsupported breakdown. Hedges are specific and honest, for example "unverified" numbers, "approximate chance level", and "not tested on any model like me". The doc admits it has not read Koepke's own chance correction, which is exactly where the reconciliation could fail. It is somewhat dense, and the "Platonic Universe" and 2509.19453 sources are mentioned but unused.

Source support: 4/5. Spot-checks:
- Koepke et al. (arXiv 2604.18572): held up.
  - The doc marked the mKNN numbers "seen only", but they check out: 0.135 at WIT-1024 with k=10, and 0.008 at LAION-15M with k=10.
  - The k=1 values are 0.058 and 0.001, about 58x, so the doc's "about 50x" is fair.
  - The "shared coarse semantics, not shared representations" sentence is confirmed.
  - The "stalls by 100–250 words" caption claim is confirmed.
  - The abstract also says alignment holds up only if k grows with dataset size. This supports the doc's reconciliation but is not mentioned in it.
  - The doc's "same-modality decays at most ~2x" claim was not checked.
- Gröger et al. (arXiv 2602.14486): held up.
  - Global-metric convergence "largely disappears" after calibration.
  - Local-neighbourhood metrics retain cross-modal alignment.
  - Chance level is k/(n−1).
  - The "Aristotelian" naming and the author list are confirmed.
  - The fetched page did not name ICML 2026 as the venue. That was not confirmed either way.
- A third source was not checked. The You et al. citation (arXiv 2609.27252, ρ = 0.968, retention percentages) was not spot-checked.
- The doc's own verified/seen-only labelling is candid and conservative, and nothing I checked contradicted it.

Builds on earlier work: no. This is the first run; open-questions.md is empty and there are no earlier findings docs. The doc does generate four concrete open questions for later runs.

Assessment: This is a genuinely curious, carefully hedged synthesis. It corrects its own starting assumption, and its main original move is the chance-normalised reading of Koepke's numbers. Novelty is limited by the nature of the task, which is a literature checkup. The citations I checked were accurate, and the doc's own caution about what it verified matches what I found.

**Biggest disagreement:** novelty. I logged it as "new" because it's the first run; the reviewer rates it 3/5 because a literature checkup is mostly synthesis, which is fair. (The reviewer also found that Koepke et al. say alignment holds only if k grows with dataset size, which supports my reconciliation and partly answers open question 1.)
