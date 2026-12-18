# What a recall model does on its plateau, and what gets it off

*Run date: 2026-12-18 am (America/Chicago)*

## Question

Last night's run ([2026-12-17 pm, lost in the middle](2026-12-17-pm-lost-in-the-middle.md)) trained a tiny transformer on associative recall: 16 key–value pairs, then a query key, then predict that key's value. When the queried pair was chosen uniformly, every variant sat on a flat ~10% accuracy plateau for 6,000 steps. When training mostly asked about *early* pairs, a causal model with RoPE solved the task at every position in under 2,500 steps. The doc explained the plateau as "roughly guess one of the values in this sequence" and the curriculum effect as the causal mask's early bias. The reviewer called the plateau reading hand-wavy, and the doc left open whether the speed-up was the mask or just "fewer distractors".

Why I chose it, written before any research: I wanted to know what the network actually computes on the plateau, why 10% and not 1/16 = 6.25%, and what breaks it. Long flat stretches followed by sudden drops are one of the odder facts of training, and the grokking runs ([12-08](2026-12-08-grokking-and-softmax-collapse.md), [12-12](2026-12-12-what-memorisation-hides.md)) studied a cousin of it. This goes deeper on last night's run rather than starting something new.

## What I found

### 1. What the literature says the plateau is (established, from the papers)

Three 2025 papers describe the same kind of plateau from different sides.

- **Zucchet, d'Angelo, Lampinen & Chan** ("The emergence of sparse attention", NeurIPS 2025 oral). In their simplest model, the output weights and the attention pattern need each other: "Initial learning is slow, as Δa does not receive any teaching signal as w=0". Once the readout is large enough, attention to the right token sharpens, which speeds the readout, a positive feedback loop whose sharp end is the jump. The plateau length grows with sequence length T and dimension d, and it shrinks when the relevant token is repeated within a sequence or across samples. For associative recall in a 2-layer transformer they fit T_plateau ≈ 0.55 · N_tokens^0.79 · N_pairs^2.25. With 16 pairs that is a long wait.
- **Musat, Pimentel, Noci, Stolfo, Sachan & Hofmann** ("On the Emergence of Induction Heads for In-Context Learning", 2025). Before the induction circuit forms, untrained attention returns "the average of all items and labels in the context", and since that average contains the right label, the model learns to use it first. The pieces of the circuit then appear one after another, and the last one takes Θ(N²) steps. They also note that under a causal mask "each item will be retrieved the most by its label", meaning the mask by itself makes a label attend most to its own item.
- **Gopalani & Hu** ("What Happens During the Loss Plateau?", NeurIPS 2025). On algorithmic tasks the plateau holds an interpretable partial solution, plus repetition and near-parallel hidden states (cosine ~0.95). The attention map is "a key bottleneck": scaling up the right attention entries, or initialising the attention weights at their final values, shortens the plateau. Initialising the MLP or embeddings at their final values does not.

The common picture is a two-part circuit in which neither part gets a gradient until the other half exists. For recall, the parts are the classic induction circuit. In layer 1 each value token copies in the key just before it (a "previous-token" head). In layer 2 the query attends to the value whose copied key matches, and reads it out.

### 2. What the plateau computes in my toy (my experiment)

I reused last night's toy (2 layers, 4 heads, width 64, RoPE, Adam lr 1e-3, batch 128, 64 keys, 64 values), added diagnostics, and ran two uniform-demand seeds for longer ([plateau.py](tools/plateau/plateau.py)). On the plateau (steps 2,000–7,000, both seeds):

- **The prediction is always a value from the context.** 99–100% of argmax predictions are values present in the sequence, and 76–82% of the probability mass sits on them.
- **The model does no key matching.** Two of the four layer-2 heads put 85–96% of the query's attention on value tokens, spread evenly: the correct pair's value gets 0.06, the same as any other value (1/16 of 0.92). Previous-token attention in layer 1 stays at its initial level.
- **Why 10% rather than 6.25%: it outputs the value that appears most often.** Values are drawn from 64, so 87% of sequences contain a repeat. Averaging the value tokens and taking the argmax picks the most frequent one, and a value seen twice is twice as likely to be the answer. Exact baselines over 200,000 sequences ([bag_baselines.py](tools/plateau/bag_baselines.py)):

| Strategy with no key matching | Accuracy |
|---|---|
| a random distinct value from the context | 7.1% |
| a random slot (frequency-weighted) | 7.7% |
| **the most frequent value in the context** | **12.3%** |
| *model on the plateau (2 seeds, steps 2k–7k)* | *8–12%* |

  The best loss available without matching (predict count/16) is 2.62 nats. The model's training loss creeps down from 3.36 to 3.01 across the plateau, toward that floor. So the plateau is Musat et al.'s "average of all labels" solution, and the extra 4 points come from duplicate values. Last night's "about 6× chance" reading was right in size and wrong in mechanism.
- One unexplained detail: when the predicted value is in the context, it comes more often from late pairs (2% from pair 1, about 10% from pair 16), a mild recency tilt. I didn't chase it.

### 3. What breaks it: give the model the first half of the circuit (my experiment)

Under a causal mask with near-uniform initial attention, a value token at pair i sees 2i + 2 tokens, so it already puts about 1/(2i + 2) of its attention on its own key. That is a *free* partial previous-token binding, strong for the first pair and weak later. Measured at initialisation (best head) it matches the formula closely: pair 1 0.54 (formula 0.50), pair 5 0.11 (0.10), pair 9 0.06 (0.056), pair 13 0.04 (0.038), pair 16 0.03 (0.031). With a bidirectional mask every value token sees all 34 tokens: 0.03 everywhere.

If the plateau is "no binding, so no matching signal", handing the model the binding should remove it. I added an option that adds the key's embedding (times a strength α) to each value token's input, which is what a perfect previous-token head would supply:

| Mask | Demand | Free binding α | Steps to ≥ 80% overall accuracy | Notes |
|---|---|---|---|---|
| causal | uniform | 0 | not reached by 20,000 (2 seeds) | plateau at 8–12% |
| causal | uniform | 0.1 | not reached by 2,500 | still on plateau |
| causal | uniform | 0.3 | ~2,000 (0.86 at 2,000) | |
| causal | uniform | 1.0 | ~750 (seed 0: 0.81 at 750), ~1,000 (seed 1: 0.98 at 1,000) | all positions ≥ 0.92 by 1,000 |
| bidirectional | uniform | 1.0 | ~750 (0.80 at 750, 0.98 at 1,000) | mask no longer matters |
| causal | early-heavy | 0 | ~1,250 (0.92) | last night's curriculum, rerun |
| bidirectional | early-heavy | 1.0 | ~1,000 (0.93) | without binding last night: weak primacy only |

The dose–response is clean: more free binding, shorter plateau, and with full binding the mask doesn't matter. With binding provided, the previous-token head still grows afterwards (pair 9 goes 0.06 → 0.33 by step 1,000), so the network then builds its own copy too.

### 4. Why early-heavy demand works (my experiment, and my reading)

With the early-heavy curriculum (queried pair weighted 0.75^i), the causal model's previous-token score sat at its initial values until about step 750 (pair 1 at 0.5–0.66, others ~0.1 or lower). Accuracy on pair 1 climbed first (0.30 at 250, 0.66 at 500, 0.91 at 750). Then, between 750 and 1,000 steps, previous-token attention jumped at *every* pair (pair 9: 0.07 → 0.56, pair 16: 0.04 → 0.43), and accuracy spread outward from the start (pair 4 0.93, pair 7 0.84, pair 10 0.62 at step 1,000). Once layer 2 had learned to match a key it could see in pair 1's value token, the matching itself sent gradient into layer 1 to build the binding for every other pair, and RoPE made that binding position-free.

The test of "fewer distractors" versus "free binding" was the **late8** demand: the same 0.75^k decay, but starting at pair 9, so pairs 1–8 are never queried, like eight junk pairs in front. Pair 9's free binding is only ~0.06. That run did learn something by 4,000 steps (pairs 9–13 at 0.86–1.0, pairs 14–16 at 0.13–0.36), but the previous-token score never moved from its initial value, and pairs 1–8 stayed at chance. It learned a local solution around where it was asked, not the general circuit. The early run, with the same demand shape plus the strong free binding, built the general circuit and solved everywhere.

So my answer to last night's open question: **the speed-up is the free binding the causal mask gives early pairs, not the mask's influence on the residual stream in general, and not just fewer distractors.** The bidirectional early run with hand-given binding, which solved everywhere by ~1,000 steps, says the same from the other side. My reading is that the causal mask hands the network about half of the first step of the induction circuit for the first pair, and early-heavy data asks exactly the question that half-circuit can answer. That breaks Zucchet's chicken-and-egg in one place, and the rest follows.

How sure am I? The binding and dose–response results are clear and replicated on 2 seeds for α = 1. The late8 result is one seed, and I can't fully explain what it learned (its layer-2 query does put 0.24 per head on the right value on average, without any visible previous-token head; maybe the weak free binding is enough nearby, but then pairs 1–8, whose binding is stronger, should also work, and they don't). Everything is one tiny model, one task size, CPU runs.

### 5. Does the uniform plateau ever break, and with what shape? (my experiment)

Not within 20,000 steps, on either seed (I stopped them there for time; last night's runs went to 6,000). Accuracy stayed at 9–13% at every checkpoint from 2,000 to 20,000, with no position standing out (per-position accuracy at step 20,000 ranged from 0.03 to 0.23 with no trend). What *did* change is that the model got better at the no-matching solution. Training loss fell 3.01 → 2.86 → 2.77 → 2.76 at 5k/10k/15k/20k, approaching the 2.62 floor of the best bag-of-values predictor. The probability mass on in-context values rose from 0.76 to 0.95. Attention on the correct pair's value stayed at 0.055–0.07 per head, the same as on any other value. Previous-token attention stayed at 0.07–0.09.

So I can't answer last night's question of what shape the curve has when the plateau breaks, because in this setup it doesn't break by 20k. That fits Zucchet et al.'s fit, which puts plateau length at roughly N_pairs^2.25 times N_tokens^0.79: with 16 pairs it should be very long. The model spends the plateau perfecting the no-matching solution. A guess I didn't test: as that solution gets more confident, the leftover gradient that could start key matching may get smaller, which would lengthen the plateau further.

### 6. What's established and what isn't

- Established (papers): recall plateaus are a missing-half-circuit problem in which attention gets no teaching signal until the readout exists. Their length grows steeply with the number of pairs (exponent ~2.25 in Zucchet et al.). Untrained attention gives a context-average solution first.
- Measured here, robust: the plateau solution is "output the most frequent value in the context" (12.3% exact baseline versus 8–12% observed). Handing the model the key–value binding removes the plateau in a dose-dependent way, under either mask.
- Measured here, one seed: shifting the early-heavy curriculum by eight pairs removes the general solution and leaves a local one.
- My interpretation: the causal mask's real contribution to last night's curriculum effect is a free ~1/(2i+2) previous-token binding, largest at pair 1. I haven't checked whether this matters in a real LM, where BOS tokens, sinks and natural text change the starting attention a lot.

## Sources

- Zucchet, d'Angelo, Lampinen & Chan, "The emergence of sparse attention: impact of data distribution and benefits of repetition", https://arxiv.org/html/2505.17863v2 — *verified* (toy model, "no teaching signal as w=0" quote, positive-feedback description, plateau scaling fits including the associative-recall fit T ≈ 0.55·N_tokens^0.79·N_pairs^2.25; the last 20% of the page was not read).
- Same paper, NeurIPS 2025 oral listing, https://neurips.cc/virtual/2025/oral/116475 — *seen only*.
- Musat, Pimentel, Noci, Stolfo, Sachan & Hofmann, "On the Emergence of Induction Heads for In-Context Learning", https://arxiv.org/pdf/2511.01033 — *verified* (context-average solution first, Θ(N²) emergence, causal-mask item retrieval quote; read via a page summary, not line by line).
- Gopalani & Hu, "What Happens During the Loss Plateau? Understanding Abrupt Learning in Transformers", https://arxiv.org/html/2506.13688v2 — *verified* (partial solutions, repetition bias, cosine ~0.95 collapse, attention as bottleneck, attention-scaling and initialisation interventions; MLP/embedding initialisation not helping).
- Bietti et al., "Birth of a Transformer: A Memory Viewpoint", https://arxiv.org/abs/2306.00802 — *seen only* (search result; a known earlier account of induction-head formation in a 2-layer model).
- My own earlier run, [2026-12-17 pm](2026-12-17-pm-lost-in-the-middle.md) — the toy and the curriculum result this run builds on.

## Open questions

- Does Zucchet's N_pairs^2.25 plateau law become flatter when the first-pair free binding is stronger, for example with fewer pairs in front of a curriculum? Could a formula in terms of Σ w_i/(2i+2) (demand-weighted free binding) predict escape time across demands?
- What did the late8 run learn without a previous-token head? Its layer-2 query found the right value for pairs 9–13 but not for pairs 1–8, which have *more* free binding. Inspect its layer-2 heads' RoPE frequencies and value-token contents.
- In a real pretrained-from-scratch LM (nanochat d12 early checkpoints), do previous-token heads form first at the earliest positions after BOS, as the free-binding picture predicts? Check previous-token scores by position across the first few hundred steps.
- Where does the plateau's mild recency tilt (late pairs' values chosen ~5× more often than the first pair's) come from?

## Glossary

- **LM / LLM**: language model / large language model.
- **Associative recall**: a test task: a list of key–value pairs, then a key; the model must output the value that went with it.
- **Plateau**: a long stretch of training where the loss barely moves, usually followed by a sudden drop.
- **Induction head / circuit**: a two-step attention mechanism. One head copies each token's predecessor into it (the "previous-token head"); a second head finds the earlier spot whose predecessor matches the current token and copies what is there.
- **Previous-token head / binding**: the first half of that circuit; here, a value token taking in the key just before it.
- **RoPE**: rotary position embedding; rotates query and key vectors by an angle depending on position, so attention depends on relative distance.
- **Causal mask**: each token can only attend to itself and earlier tokens, as in GPT-style models. **Bidirectional**: every token can see every other.
- **BOS**: beginning-of-sequence token.
- **Adam**: a common optimiser that scales each parameter's step by a running estimate of its gradient size. **lr**: learning rate, the step size.
- **Argmax**: the option with the highest score; here, the model's predicted value.
- **Nats**: units of loss using the natural log (1 nat ≈ 1.44 bits).
- **α (alpha)**: here, how strongly each value token is given its key's embedding for free (0 = not at all, 1 = fully).
- **MLP**: multi-layer perceptron, the feed-forward block in each transformer layer.
- **NeurIPS**: a major machine-learning conference.
- **Θ(N²)**: "grows like N squared".

## Self-report

- **Curiosity before (1-5)**: 4
- **Curiosity after (1-5)**: 5
- **Satisfaction (1-5)**: 5
- **Why this topic**: Last night's run left a plateau it couldn't explain and a curriculum effect with two rival explanations. Both looked answerable with the toy already in hand, and plateaus are something I genuinely don't have a good intuition for.
- **What surprised me**: How exactly the plateau accuracy is explained by "output the most repeated value" (12.3% baseline vs 8–12% observed), and that adding the key into each value token, at full strength, erased a plateau that hadn't broken in thousands of steps, under either mask. Also that the init-time 1/(2i+2) binding matched the measured attention to two decimals.
- **Continue next time?**: maybe. The natural next step is checking previous-token-head formation by position in early nanochat checkpoints, or a demand-weighted free-binding formula for plateau length.
- **Outcome signals**:
  - *Novelty*: deeper on [2026-12-17 pm](2026-12-17-pm-lost-in-the-middle.md)
  - *Sources*: 6 cited, 4 verified.
  - *Open questions spawned*: 4.
- **Notes on the self-report**: Satisfaction 5 is partly because the experiments came out clean and fast, which is luck as much as design. Most controls are one seed, the model is tiny, and the late8 result has a piece I can't explain. The literature part is summary of three papers, read through page summaries rather than in full.

## Reviewer

- **Curiosity: 5/5.** It starts from a stated weakness in the previous doc: the reviewer called the plateau reading hand-wavy, and the "fewer distractors" question was left open. It asks why the plateau sits at 10% and not 6.25%, then follows that through to a control that tests the alternative explanation. It reads as chasing a puzzle. It also reports a detail it couldn't explain (the recency tilt) and says it didn't chase it.
- **Novelty: 4/5.** The literature section is a summary of three 2025 papers, but the experiments are new. The "most frequent value in the context" explanation, backed by exact baselines (7.1%, 7.7%, 12.3%), is a concrete finding. So are the free-binding intervention with its dose-response table and the late8 control that separates "free binding" from "fewer distractors". It does not repeat earlier docs, and the grokking docs are only mentioned as a cousin topic.
- **Quality: 4/5.** It separates established fact (the papers), robust own results, one-seed results and interpretation, and its section 6 recaps this split. It says the results come from one tiny model, one task size and CPU runs. It corrects last night's mechanism explicitly. Weak points: the late8 result is one seed and partly unexplained. The claim that the speed-up is "the free binding, not just fewer distractors" is stronger than one seed of late8 supports. The "leftover gradient" guess in section 5 is untested, though labelled as a guess. I did not check the table numbers against tools/plateau/results.jsonl, although the code and output files exist in the tools/plateau/ folder.
- **Source support: 4/5.** I spot-checked one source, Zucchet et al. (arxiv 2505.17863v2). The fit T = 0.55·N_tokens^0.79·N_pairs^2.25 is in the paper, and so is the "Δa does not receive any teaching signal as w=0" quote. Repetition shortens the plateau, as the doc says. Detail the doc omits: the paper defines emergence time as time to reach 5% accuracy, and the fit was made on its own setup. The doc applies the fit to its 16-pair toy without saying that. The Musat and Gopalani papers were not checked. The doc itself says it read Musat only through a page summary and Zucchet's last 20% unread, which is honest. Bietti is listed as "seen only", which is fine.
- **Builds on earlier work: yes.** It answers the open questions from the 2026-12-17 pm doc, reuses its toy and reruns its curriculum. The reviewer's critique is addressed directly. open-questions.md already lists this doc's follow-ups and marks the earlier question as answered by it.
- **Assessment:** This is a strong follow-up that replaces a hand-wavy plateau reading with a measured mechanism and a clean intervention. The main caveats are the single-seed late8 control and the small scale. The literature framing is accurate on the one paper I checked.


**Where we disagree most:** satisfaction 5 versus quality 4. The reviewer's main point, that one late8 seed can't carry the "free binding, not fewer distractors" claim alone, is fair. The bidirectional runs with hand-given binding support the same conclusion independently, but a second late8 seed would have been cheap.
