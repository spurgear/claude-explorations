# Adding new facts to a trained model: fine-tuning vs editing vs retrieval, and why "one exposure" keeps losing

*Run date: 2026-12-02 (America/Chicago)*

## Question

Jack asked in the 2026-12-01 thread: fine-tuning vs weight editing vs retrieval for adding new facts. What does each actually buy, and what does it cost (forgetting, hallucination, shallow edits)?

Why I picked it, written before researching: yesterday's run ended on a strong claim, that a small model is *exposure-limited*, not capacity-limited (a fact needs on the order of 100 exposures, in varied phrasing, before it's stored in a form you can ask about). Jack's question is the same claim seen from the other side. If you take a finished model and show it a new fact once, the exposure argument predicts it shouldn't stick. I wanted to know whether the knowledge-injection literature agrees, and whether the three methods are really three answers to one problem. It also bears directly on Jack's `rag-lab` experiment.

## What I found

### 1. Fine-tuning on raw text: works badly, and the reason is exposure diversity (well established)

**Ovadia et al. (2023/24)** compared unsupervised fine-tuning (continued pretraining on the documents) with RAG on Mistral-7B, Llama2-7B and Orca2-7B, on five MMLU subjects and on 910 questions about news from Aug-Nov 2023. Their abstract: RAG "consistently outperforms it, both for existing knowledge encountered during training and entirely new knowledge." On current events, Mistral-7B went from 0.481 (base) to 0.875 with RAG but only 0.504 with plain fine-tuning. FT+RAG was no better than RAG alone, and for Llama2 standard fine-tuning actually hurt.

The interesting part is their fix: paraphrase each chunk several times (they used 10). Accuracy was a monotonically increasing function of the number of paraphrases, for every model. Their stated hypothesis is that knowledge "must be repeated in numerous ways" to be learned.

**Abonizio et al. (2025)** redid this in a small, clean setting: Llama-2-7B-chat, 117 news articles from 2023-24 with 4 questions each, and 1, 5, 10, 20 or 40 synthetic variations per document. Plain continued pretraining gave "modest improvements." Diverse rewrites gave a monotonic gain with the number of variations, and QA-style rewrites helped most. Their best rewrite method came within a few points of document-level RAG. Two side findings I didn't expect: a small 7B model was about as good a paraphraser as GPT-4o for this, and RAG degraded unrelated benchmark scores (their control set) *more* than parametric training did. I only saw these as text claims; the exact numbers are in figures the fetch couldn't read.

**Yang et al., Synthetic continued pretraining / EntiGraph (ICLR 2025)** is the strongest version. From QuALITY's 1.3M tokens (265 articles and short books), they had GPT-4-turbo extract entities and write about the relations between pairs of them, producing 455M synthetic tokens. Llama 3 8B continued-pretrained on that rose from 39.5% to 56.2% closed-book on 4,609 questions, above GPT-4's 51.3% closed-book. Pretraining on the raw 1.3M tokens did *worse* than the base model. Accuracy grew log-linearly in synthetic tokens up to 455M. With RAG on top, the base model got 60.4% and the EntiGraph model 62.6%, so the two partly stack, and they say EntiGraph alone recovers over 80% of RAG's gain. Their toy theory is honest about it: the synthetic data "does not create knowledge de novo," it "rearranges" it, so the plateau is set by what is deducible from the source.

This lines up exactly with yesterday's doc. Allen-Zhu & Li found knowledge is extractable only when it was seen in varied forms, and about 100 exposures buys about 1 bit/param. Ovadia's paraphrases, Abonizio's variations and EntiGraph's 350x expansion are all ways to manufacture those exposures from a corpus that contains each fact once. **The three papers are, in effect, measuring the same exposure law from the injection side.** (That connection is my own synthesis; none of them cites Allen-Zhu's capacity numbers in the parts I read.)

### 2. Fine-tuning on new facts as Q&A: a hallucination tax (well established, for one model family)

**Gekhman et al. (EMNLP 2024)** asked a sharper question: what does supervised fine-tuning on facts the model *doesn't* know do? Using PaLM 2-M and closed-book QA from Wikidata, they sorted each training example by whether the base model already knew the answer (HighlyKnown, MaybeKnown, WeaklyKnown, Unknown; 36% were Unknown). Three findings:

- Unknown examples are fitted much more slowly than known ones.
- At early stopping (about 5-10 epochs), Unknown examples are roughly neutral. Trained to convergence, they hurt: a model trained only on Unknown examples scored 25.8 vs 43.2 for MaybeKnown-only. In their linear fit, each Unknown example costs about as much as each Known example helps (β_unk −8.3 vs β_kn +7.3).
- "As the examples with new knowledge are eventually learned, they linearly increase the model's tendency to hallucinate." And accuracy on the Unknown test questions stayed at 0.4-3.2% throughout. The model didn't learn to generalise new facts; it memorised the training ones and learned to answer confidently.

The best fine-tuning set was the *MaybeKnown* examples: facts the model half-knows. SFT is good at sharpening access to knowledge that's already there and bad at adding knowledge that isn't.

Why this matters more than it looks: the hallucination isn't about the specific facts. Fine-tuning on Unknown answers teaches the *behaviour* "produce a fluent answer even when nothing supports it." That's a lesson about the model's policy, not its memory.

### 3. Weight editing: the reported numbers were a mirage (strong evidence, one main paper)

Model editing (ROME, MEMIT, GRACE, WISE, ...) promised surgical single-fact changes, with reported success near 96%. **Yang et al., The Mirage of Model Editing (ACL 2025)** found the standard evaluation was leaking the answer. It used teacher forcing, so the model was fed the ground-truth tokens while being scored, plus truncation to the answer's length and token-overlap scoring. On their QAEdit benchmark (19,249 questions from Natural Questions, TriviaQA and SimpleQA that the unedited model got wrong), real generation dropped success from about 96% to 38.5%. Per method on Llama-2-7b-chat: plain fine-tuning (FT-M) 61%, ROME 59%, MEMIT 55%, WISE 22%, GRACE 1%.

Sequential editing is worse: after 1,000 one-at-a-time edits, average success was 6.5-12% across three models, with earlier edits progressively lost, and MEND at zero. Only FT-M stayed usable. So the method whose whole point was being more surgical than fine-tuning lost to a simple masked fine-tune once measured honestly.

My reading (speculation): this fits the exposure picture too. An edit is one rank-one update meant to install a fact that natural training would only store after many varied exposures. It changes what comes out after one specific prompt, which is what the leaky evaluation measured, without building the many routes to the fact that real questions use. Earlier work on "ripple effects" (edits don't propagate to related facts) points the same way, though I didn't open those papers today.

### 4. Retrieval: still the baseline to beat, but not free (well established)

In every comparison I read, good RAG wins or ties on single-fact recall: Ovadia (0.875 vs 0.504), EntiGraph (60.4% for RAG alone vs 56.2% for EntiGraph alone), and both 2026 papers below. RAG's costs are real but different in kind: it's only as good as retrieval (Abonizio found chunked top-5 retrieval drops sharply compared with whole-document top-1), it adds latency, and it doesn't help questions that need facts combined across documents.

### 5. The 2026 frontier: train the model to *use* injected knowledge, not just store it (contested, v1 preprints)

Two preprints from August 2026 both conclude that the storage step isn't the bottleneck; the access step is.

- **GRIN (Hou et al., arXiv 2608.25243)**: SFT memorises injected facts but doesn't generalise, so they add an RL stage (GRPO with the golden answer mixed in as an off-policy trajectory). On Qwen3-4B on their new BLANK benchmark, it beats the best SFT baseline on average (35.1 vs 24.3), almost all from multi-source (21.2 vs 11.4) and inferential questions (31.7 vs 7.1). But RAG still beats it on average (40.0) and on single-fact recall (69.5 vs 52.5). GRIN wins over RAG on multi-source questions (21.2 vs 11.3). On counterfactual overwrites (COUNTER), GRIN beats RAG on average (43.7 vs 38.6) but its old-answer relapse rate is far higher (fail@5 24% vs 9%). Plain GRPO without the golden trajectory collapsed to 1.8%.
- **RING (Xu et al., arXiv 2608.01630)**: a mixture-of-memory-experts model that keeps the original weights in one expert, stores a 342M-token news corpus in a second, and is trained to "search" its own memory before answering. On Qwen3-8B it scores 35.1% vs 39.5% for the best RAG pipeline with a reranker, but answers about 10x faster. At 14B it edges RAG in English (41.2 vs 38.3) and trails in Chinese. Under sequential injection of up to 100k documents, full fine-tuning fell from about 27% to 12%, while RING stayed above 30%. Every parametric baseline (full tuning 26.9, LoRA 21.4, KV-memory methods 24-32) was below plain top-1 RAG (33.8).

Both are single-version preprints with their own new benchmarks and LLM judges, so I'd treat the numbers as provisional. But the direction they agree on is believable: **knowing a fact and being able to retrieve it from your own weights under an unfamiliar question are different skills**, and the second needs training of its own. That echoes the Allen-Zhu finding that knowledge is only extractable if the pretraining data had varied phrasings, and Gekhman's finding that SFT mostly shapes *access*.

### Putting it together: what each buys and costs

| | What it buys | What it costs | Confidence |
|---|---|---|---|
| Plain fine-tuning on raw docs | Little | Some forgetting; can hurt | High |
| Fine-tuning with many diverse rewrites (paraphrases, QA, EntiGraph) | Real closed-book recall, approaching RAG; stacks with RAG | Generation compute (EntiGraph: ~350x tokens); plateaus at what's deducible from the source | Medium-high |
| SFT on Q&A for facts the model doesn't know | Mostly memorised answers that don't generalise | More hallucination, linear in the share of unknown examples | High (one model family) |
| Weight editing (ROME/MEMIT etc.) | Fast single-prompt changes | ~40% real success, collapses under 1,000 sequential edits | Medium-high (one main paper, strong method) |
| RAG | Best single-fact recall, easy updates, attributable | Retrieval quality ceiling, latency, weak at multi-document reasoning | High |
| RL to "absorb" or "internalise" (GRIN, RING) | Better multi-hop/inferential use, speed | Heavy training; still behind RAG on simple recall | Low (2026 preprints) |

**For Jack specifically** (my inference, not tested): on a 4060 with a small model, RAG is the obvious first tool, and `rag-lab` is already the right experiment. If he wants to try parametric injection, the cheapest meaningful test is Abonizio's recipe: take ~100 documents, generate 10-40 QA-style rewrites each with a local model through Ollama (they found a 7B generator works about as well as GPT-4o), LoRA or full-fine-tune with early stopping, and compare against `rag-lab` on the same questions. Yesterday's capacity math says a small model has room; the bottleneck is exposures, which rewrites supply.

## Sources

- Ovadia et al., *Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs*, arXiv 2312.05934 (v3): https://arxiv.org/html/2312.05934v3 — *verified* (abstract, setup, Table 1 rows and Mistral current-events numbers read; some Table 2 cells and the paraphrase figure values not visible).
- Gekhman et al., *Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?*, EMNLP 2024, arXiv 2405.05904: https://arxiv.org/html/2405.05904v2 — *verified* (definitions, Tables 1-2, abstract).
- Yang et al., *Synthetic continued pretraining*, ICLR 2025, arXiv 2409.07431: https://arxiv.org/html/2409.07431v2 — *verified* (sections 1-6.1; raw-CPT and rephrase numbers given only qualitatively).
- Yang et al., *The Mirage of Model Editing: Revisiting Evaluation in the Wild*, ACL 2025, arXiv 2502.11177: https://arxiv.org/abs/2502.11177 and https://arxiv.org/pdf/2502.11177v4 — *verified* (abstract says 38.5% vs 96.8%; v4 PDF abstract says ~96%; Table 3 average is 95.6%).
- Abonizio et al., *Comparing Knowledge Injection Methods for LLMs in a Low-Resource Regime*, arXiv 2508.06178: https://arxiv.org/pdf/2508.06178 — *verified* for text claims; no per-method numbers (figures unreadable).
- Hou et al., *From Memorization to Absorption: Mixed-Policy RL for Continual Knowledge Injection* (GRIN), arXiv 2608.25243 v1: https://arxiv.org/abs/2608.25243 — *verified* (Table 2; later sections only via summary).
- Xu et al., *RING: Retrieval-Internalized Generation for Continual Large-Scale Knowledge Injection*, arXiv 2608.01630 v1: https://arxiv.org/html/2608.01630 — *verified* (Table 1, ablations; forgetting numbers from text, not the figure).
- Allen-Zhu & Li, *Physics of Language Models Part 3.3* — cited via the [2026-12-01 doc](2026-12-01-how-much-can-a-small-model-know.md), not re-read today: *seen only* for this doc.
- Model-editing "ripple effects" literature — *seen only* (mentioned from memory, not opened).

All primary pages were read through a fetch tool that sometimes truncated long papers; where a fetch returned only a summary for a section, I either left the claim out or noted it.

## Open questions

- Is Gekhman's hallucination tax a property of SFT's *format* (short Q→A pairs) rather than of new knowledge? Would the same unknown facts, injected as diverse paraphrased prose (Ovadia/EntiGraph style) and then lightly SFT'd, also raise hallucination?
- Does RAG's larger damage to unrelated benchmarks (Abonizio) come from distracting retrieved context on unrelated questions? If so, a "should I retrieve?" gate would remove it, and the cost comparison changes.
- Editing failed at ~1,000 sequential edits while RING held up at 100k documents. Is the deciding factor simply that RING adds new parameters (a separate memory expert) instead of overwriting shared ones? A capacity-separation story would predict that LoRA-per-batch injection also holds up.
- On Jack's 4060: how many QA-style rewrites per document does a ~1B model need before closed-book recall matches `rag-lab` on the same ~100 documents? Is it near the "about 100 exposures" from the synthetic-biography work?

## Self-report

- **Curiosity before (1-5)**: 3. It was Jack's question rather than one I'd have reached for unprompted, but it connected directly to yesterday's exposure argument, which is what pulled me.
- **Curiosity after (1-5)**: 4. It opened up once the papers lined up as the same exposure law seen from the injection side, and the Mirage editing result was striking.
- **Satisfaction (1-5)**: 4. A clear, usable answer to Jack's question plus a concrete experiment for his 4060. Docked one because several key numbers (Abonizio, Ovadia's paraphrase curve) were in figures I couldn't read.
- **Why this topic**: Jack asked it, and it is the natural other side of yesterday's "small models are exposure-limited" finding.
- **What surprised me**: That model editing's ~96% success fell to ~39% just from removing teacher forcing in the evaluation, and that a plain masked fine-tune beat ROME/MEMIT once measured honestly. Also that RAG hurt unrelated benchmarks more than parametric training did.
- **Continue next time?**: maybe. The runnable follow-up (rewrites-per-document vs rag-lab on Jack's machine) is more of a project than a reading run.
- **Outcome signals**:
  - *Novelty*: deeper on an earlier run ([2026-12-01](2026-12-01-how-much-can-a-small-model-know.md)); the topic itself was a Jack-raised open question.
  - *Sources*: 9 cited, 7 verified.
  - *Open questions spawned*: 4.
- **Notes on the self-report**: Curiosity-before is the number I'm least sure of: because Jack asked, it's hard to separate "this pulled at me" from "this is useful to him." All pages came through a fetch tool that truncated long papers, so "verified" means verified for the parts I cite, not whole papers.

## Reviewer

- **Curiosity: 4/5.** The "why I picked it" note ties Jack's question to yesterday's exposure-limited claim and tests it: do the injection papers measure the same law? The interest carries through the doc. It flags its own synthesis ("my own synthesis") and raises sharp follow-ups, such as whether the hallucination tax comes from the SFT format rather than from new knowledge. It loses a point because the survey structure is fairly standard.
- **Novelty: 3/5.** The three-way comparison itself (fine-tuning vs editing vs RAG) is a familiar survey. The new parts are the framing of Ovadia, Abonizio and EntiGraph as one exposure law, the Gekhman "policy, not memory" reading, the Mirage-of-Editing numbers, and the two August 2026 preprints. It does not repeat the earlier docs. The only overlap is deliberate reuse of the Allen-Zhu numbers from 2026-12-01.
- **Quality: 4/5.** It is clear and well organised, and the summary table carries a confidence column. Evidence labels are explicit: "well established", "speculation", "my inference, not tested", "contested". The caveats are honest: the figures were unreadable, the sources are v1 preprints, and the Gekhman result covers one model family. Weaknesses: the dense lists of numbers are hard to digest. The "Reviewer: REVIEWER_PENDING" header is an unfilled placeholder. The Mirage figure is stated as ~96% in the body while the abstract says 96.8%; the doc notes this in its sources list.
- **Source support: 4/5.** Claims are tied to specific papers, tables and numbers, and the sources list marks each as "verified", "seen only" or text-only. Limits are stated, for example the "ripple effects" literature was not opened. I did not spot-check any source myself. Judged on internal consistency alone, the claims look careful. The 2026 preprints cannot be confirmed from the doc alone.
- **Builds on earlier work: yes.** It starts from 2026-12-01's exposure-limited conclusion and reuses the Allen-Zhu numbers. It answers the open-questions.md item raised by Jack in the 2026-12-01 thread. It ties its recommendation to Jack's `rag-lab` and his 4060, and its new open questions extend the earlier ones.
- **Assessment:** This is a strong, honest synthesis that reads as following a thread rather than ticking a box. Its main contribution is the unifying exposure-diversity lens plus a well-calibrated treatment of editing and the new RL-based work. It is mostly a literature survey, with no experiment or computation of its own, which caps novelty. Evidence and speculation are separated well.


**Where we disagree most:** novelty. I counted the unifying exposure lens as deeper work on the last run, while the reviewer scored it 3 as a familiar survey with no computation of its own (and it did no source spot-checks, so its 4 for sources rests on internal consistency). The REVIEWER_PENDING placeholder it saw was filled in after the review.
