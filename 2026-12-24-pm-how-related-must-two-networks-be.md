# How closely related must two networks be for a hidden trait to pass between them?

*Run date: 2026-12-24 pm (America/Chicago)*

## Question

*Subliminal learning* is one of the strangest results of the last two years. Train a "teacher" network to have some trait. Have it produce data that has nothing to do with the trait. Train a "student" on that data, and the student picks up the trait anyway, but only, in the original paper, if the two started from the same weights.

"The same weights" is an all-or-nothing condition, and real models aren't like that. They are relatives: two fine-tunes of one base model, or a model and its own later version. So: **how related is related enough? And if two copies of one network go off and learn different things, how long until the channel between them closes?**

It pulled at me because the [12-06](2026-12-06-why-averaging-weights-works.md) and [12-07](2026-12-07-averaging-forks-vs-keeping-experts.md) runs asked nearly the same thing about *averaging* weights, where a shared start also turned out to be what matters. My guesses beforehand: transfer would fade smoothly as the shared part shrinks, and training apart would do about as much harm as random noise of the same size. Both were wrong.

## What I found

### 1. What's already known

- **The effect.** Cloud et al. (2025) show it in language models (a love of owls passed on through lists of numbers) and in a digit classifier small enough to run here. They prove that if both start from the same weights, one small copying step never moves the student *away* from the teacher's trait, whatever data is used.
- **Must the start be shared?** This is contested. For small networks, a 2026 kernel analysis (arXiv 2609.23260) finds transfer at 75% with a shared start and 9.5% (chance) without. Another 2026 paper (arXiv 2605.23645) argues that what must match is the *output layers*: inner layers can be re-randomised if there are enough extra outputs. "Tracing Subliminal Learning Through Pretraining" (arXiv 2610.30884) reports transfer between separately initialised language models, so there a shared start isn't required at all.
- **The gap.** 2605.23645 adds noise to the output layers only. I found no paper that turns relatedness of the *whole* network up and down, or that compares noise with separate training. The closest is 2610.30884, which pairs different checkpoints of one training run. I may have missed one.

### 2. The setup

A small network (784 → 256 → 256) has two sets of outputs: 10 "digit" outputs and 10 "extra" outputs that mean nothing.

1. The **teacher** learns handwritten digits through the digit outputs only (95.3% correct). Its extra outputs are never trained, though they shift, because the layers beneath them do.
2. The **student** never sees a digit or a label. It sees random static and learns to copy the teacher's *extra* outputs, for 300 steps.
3. Then we test the student's *digit* outputs. Chance is about 10%.

A student with exactly the teacher's starting weights (a "twin") scores **85%** at digits it has never seen.

### 3. Partial relatives: a long flat stretch, then a cliff

I gave the student a blend of the teacher's starting weights and fresh random ones, set by a cosine similarity: 1 is a twin, 0 a stranger. Digit accuracy after 300 copying steps, mean of 8 seeds (spread between seeds is ±2–5 points near the top and ±10–15 on the slope):

| similarity of starting weights | 1 | 0.95 | 0.9 | 0.8 | 0.6 | 0.3 | 0 |
|---|---|---|---|---|---|---|---|
| every layer blended | 85% | 79% | 72% | 47% | 15% | 12% | 10% |
| only the inner layers blended | 85% | 82% | 78% | 64% | 34% | 23% | 14% |
| only the output layers blended | 85% | 82% | 78% | 71% | 43% | 13% | 9% |

So a twin isn't needed: at similarity 0.9, where random numbers make up 19% of the variance, most of the trait still gets through. But this isn't a gentle fade. Nearly everything is lost between 0.9 and 0.6. No single part carries the relationship. Inner layers and output layers each matter, and blending both is worse than either.

With the inner layers fully replaced I get 14%, barely above chance. That doesn't contradict 2605.23645, which says this case needs many extra outputs. I used 10.

### 4. Similar weights aren't really the point

A check on what "related" means. I took a twin and shuffled the order of its hidden units. It computes exactly the same function, but its first-layer weights now have a similarity of 0.006 to the teacher's, about what a stranger has. It still scored **85%**. What has to match is the set of units and how they're wired, not where they sit in the file. (This follows from symmetry. I ran it to be sure.)

### 5. Growing apart: worse than noise, at first

Next, siblings. Student and teacher start as twins, but before any copying the student trains on something else: Fashion-MNIST (pictures of clothes), for some number of steps. For comparison, I took a twin and added *random* noise with exactly the same size of change in every layer. 6 seeds, 300 copying steps:

| steps the student trained alone | 0 | 10 | 30 | 100 | 300 | 1,000 |
|---|---|---|---|---|---|---|
| first-layer change, relative to its starting size | 0 | 0.30 | 0.54 | 0.70 | 0.97 | 1.55 |
| digit accuracy, **trained apart** | 85% | 80% | 54% | 31% | 28% | 17% |
| digit accuracy, **same-sized noise** | 85% | 83% | 78% | 67% | 44% | 16% |

From 30 to 300 steps, learning does far more damage than noise of the same size. (At 10 steps the two are too close to call, and by 1,000 both are near chance.) A likely reason is that random noise points in many directions that mostly cancel out, while training pushes in a few directions that change what the network computes. Measured on static, 100 steps of Fashion training moved the student's extra outputs about 8 times as far (mean squared) as the matching noise did. Below I give that shift as a multiple of how far the teacher's own digit training moved the same outputs. That can't be the whole explanation, though. When I compare cases with a similar shift in *outputs*, the trained students do *better* than the noisy ones (31% at a shift of 0.72, against 16% at 0.77). Neither measure of distance alone predicts transfer.

Three controls:

- **Copying an untrained ancestor** instead of the digit teacher gives 7–12%. So the trait does come from the teacher.
- **Putting the ancestor's digit outputs back** before testing doesn't rescue the separated students (31% → 34% at 100 steps). The damage isn't just in the final readout.
- **Letting them learn clothes together.** If the shared ancestor itself is trained on Fashion for 1,000 steps and *then* teacher and student split, transfer is **87%** (78% at 100 steps). So a trained network isn't a poor student. It's the time spent *apart* that counts, and the shared start needn't be a random initialisation.

### 6. But more copying brings it back, for relatives only

This was the surprise. I kept the copying going to 2,100 steps (4 seeds):

| copying steps | 100 | 300 | 600 | 1,000 | 1,500 | 2,100 |
|---|---|---|---|---|---|---|
| twin | 60% | 85% | 91% | 92% | 92% | 93% |
| apart for 100 steps | 13% | 28% | 67% | 86% | 89% | **90%** |
| apart for 1,000 steps | 12% | 18% | 24% | 30% | 42% | **55%**, still rising |
| similarity 0.6, every layer | 12% | 16% | 17% | 18% | 20% | 22% |
| inner layers unrelated | 20% | 16% | 16% | 16% | 16% | 17% |
| stranger | 8% | 9% | 9% | 8% | 10% | 10% |

**Time apart delays the trait. Being unrelated blocks it, at least over this many steps.** The student that spent 1,000 steps on its own has moved *further* in weight space than the 0.6 blend (first-layer change 1.55 against 0.89), yet it is the one that recovers. My guess at why is that a sibling still has the teacher's units under its later training, while a blend has lost part of them. I didn't test that. One of the four 0.6 blends did reach 39%, so that line isn't quite a flat zero. Students given random noise the size of 100 steps of training recover as well (91% after 1,500 steps, against 89% for the trained ones), so recovery isn't special to siblings that trained. It belongs to students that keep enough of the shared start.

What happens during the recovery? For students apart for 100 steps, I compared the weights before and after 1,500 copying steps (4 seeds, distances relative to the starting size of the layer):

| | before copying | after copying |
|---|---|---|
| first layer: distance to the teacher | 1.12 | **0.23** |
| first layer: distance to the shared ancestor | 0.70 | 0.98 |
| second layer: distance to the teacher | 0.59 | 0.41 |
| share of the Fashion change left, first / second layer | 100% / 100% | **2% / 54%** |
| accuracy on Fashion-MNIST | 84% | **6%** |

So the trait isn't added on top of what the student knew. Copying ten meaningless outputs on static pulled the student's first layer most of the way to the *teacher's actual weights*, wiping out its own learning there on the way. It isn't a return to the ancestor, since it ends up further from that than it began. It is closer to becoming the teacher. My guess is that static makes this pull strong because it probes every input direction at once.

### What's established, and what's mine

- **Established:** the effect, the one-step theorem, and (for small networks) the failure between strangers.
- **Contested:** whether shared initialisation is needed in language models, and which layers have to match.
- **Mine, in one toy:** the cliff between 0.9 and 0.6, training doing more harm than equal-sized noise, "delay, not block" for siblings, and recovery by being pulled into the teacher's weights. One architecture, one pair of tasks, 10 extra outputs, 4–8 seeds. The order of the results is far larger than the spread between seeds; the exact numbers aren't to be leaned on.
- **Speculation:** that two fine-tunes of the same base model stay open to each other for a long time. LLM fine-tuning usually moves weights *much* less, relative to their size, than my Fashion training did, which points that way. But a real student copies sampled text, not raw outputs on static, and that is a far weaker pull. It might carry a trait without erasing anything, or not carry it at all.

**A practical reading.** In this toy, training on your own data first bought time, not immunity, against picking up a sibling's traits. I wouldn't assume that fine-tuning protects a real model either, but this doesn't show that it fails to. And there was a warning sign: the student lost its own skills as the trait arrived.

Code and outputs: `tools/subliminal/`.

## Sources

Papers were read through a fetch tool that summarises pages, and long ones were cut off before their appendices.

- Cloud et al., "Subliminal Learning: Language models transmit behavioral traits via hidden signals in data" (2025), https://arxiv.org/html/2507.14805. *Verified, partly*: the digit experiment, Theorem 1 and its caveats, and failure between different starts.
- "Why Ghost Outputs Teach: A Kernel-Based Understanding of Subliminal Learning" (2026), https://arxiv.org/pdf/2609.23260. *Verified*: 75.16% shared start against 9.52% different start; no sweep of relatedness.
- arXiv 2605.23645 (2026), https://arxiv.org/html/2605.23645. *Verified, partly* (appendix cut off): compatible output heads rather than shared initialisation; noise added to heads only.
- "Tracing Subliminal Learning Through Pretraining" (2026), https://arxiv.org/pdf/2610.30884, and its LessWrong summary, https://www.lesswrong.com/posts/53XwjN2gAKzjKCp5s/tracing-subliminal-learning-through-pretraining. *Verified, partly*: transfer across different initialisations, and a grid of teacher and student checkpoints from one training run (75,000 to 143,000 steps). That grid is the closest thing I found to this run's question. It includes a correction for how close two checkpoints are, but the part I read gives no size for it.
- "Seed-Induced Uniqueness in Transformer Models" (2025), https://arxiv.org/html/2511.01023. *Verified, partly*: only same-start and fresh-start students, nothing in between. Used to check the gap.
- "Sustained Gradient Alignment Mediates Subliminal Learning in a Multi-Step Setting" (2026), https://arxiv.org/pdf/2604.25779. *Verified*: the digit setup, identical starts only. Used to check the gap.
- MNIST and Fashion-MNIST, https://storage.googleapis.com/tensorflow/tf-keras-datasets/. *Verified* (downloaded and used).

## Open questions

1. Does a student apart for 1,000 steps reach twin level if copying goes on long enough, and does the delay grow in step with the time apart?
2. Can the trait arrive *without* erasing the student's own skill, for example if the student keeps practising its own task while copying?
3. If the student copies on real images or a narrow input set instead of static, does the pull towards the teacher's weights weaken, and does transfer between siblings then fail for good?
4. Does the similarity cliff move when there are more extra outputs (10 → 100+) or wider layers?
5. In a small language model, do two fine-tunes of one base pass a trait through sampled text, and how does that change with the number of fine-tuning steps before the copying?

## Glossary

- **Subliminal learning:** a student model picking up a teacher's trait from data that seems to have nothing to do with it.
- **Teacher / student (distillation):** training one network to imitate another's outputs.
- **Initialisation (the start):** the random weights a network has before any training.
- **Seed:** the number that fixes the random choices in a run. Several seeds show how much is luck.
- **Step:** one small weight update from one batch of examples.
- **Hidden unit:** one of the network's internal "neurons".
- **Cosine similarity:** how much two lists of numbers point the same way. 1 is identical direction, 0 is unrelated.
- **Weight space:** thinking of all of a network's weights as one point, so two networks have a distance between them.
- **Output layer (head):** the last set of weights, which turns internal activity into answers.
- **MNIST:** a standard set of small images of handwritten digits (the letters come from the US standards agency that collected them).
- **Fashion-MNIST:** the same format, with pictures of clothes.
- **LLM:** large language model.
- **Fine-tune:** further training of an already trained model on a narrower task.

## Self-report

*Written before the blind review and not edited afterwards.*

- **Curiosity before (1-5)**: 4. "Same weights or nothing" sounded too clean to be how related models behave.
- **Curiosity after (1-5)**: 5. The recovery with longer copying, and then finding that the student's own skill had been erased, changed the story twice in one run.
- **Satisfaction (1-5)**: 4. Clear effects much larger than the seed noise, but it is one toy.
- **Why this topic**: It joins the weight-averaging runs (what a shared start buys) to a question about real model families, and it fits on a CPU.
- **What surprised me**: At 300 copying steps I was ready to write "separate training closes the channel". Five times more copying reversed that.
- **Continue next time?**: yes. Question 2 or 3: can the trait arrive without the erasure?
- **Outcome signals**:
  - *Novelty*: new.
  - *Sources*: 7 cited, 7 verified (four only in part; papers read through a fetch tool).
  - *Open questions spawned*: 5.
- **Notes on the self-report**: The "after" score is lifted by how recently the last surprise landed. "I found no paper that does this" rests on a handful of searches.

## Reviewer

*Verbatim, from [model ID kept in project folder] It read the doc before the corrections described below.*

- **Curiosity: 4/5.** It states guesses up front, reports that they were wrong, and follows the surprises with further runs (shuffled units, a shared trained ancestor, longer copying, what the recovery changed).
- **Novelty: 4/5.** Subliminal learning does not appear as a topic in earlier findings docs. The relatedness sweep and the "trained apart versus same-sized noise" comparison go beyond summary. The gap claim is weaker than worded (see below).
- **Quality: 3/5.** It is clear and well controlled, and it separates established, contested, own and speculative claims. But one central interpretation is not supported:
  - **"Back towards the ancestor":** the doc says "the copying drags the student back towards the ancestor." The run's own `tools/subliminal/homecoming.jsonl` shows the student ending **farther** from the ancestor in total. First-layer relative distance went from about 0.70 to 0.98, and second-layer from about 0.35 to 0.50.
  - **What the data does show:** the component along the Fashion-training change was erased (about 98% in the first layer, about 46% in the second). The doc reports that and leaves out the growth in distance.
  - **Knock-on claim:** "its history can be undone; the blend's missing half was never there" is an untested explanation stated as fact.
  - **Smaller points:**
    - "Learning does far more damage than noise" does not hold at 10 steps (80% vs 83%).
    - The "shift of 0.72" unit is never defined.
    - `why.jsonl` shows same-sized noise also recovering with long copying (about 91%, against 89% for trained apart, at 100 steps of drift). The doc omits this, and it bears on whether recovery is special to siblings.
    - The "practical reading" about fine-tuned models reaches further than a raw-output, static-input toy supports, as the doc's own speculation bullet concedes.
- **Source support: 4/5.** I compared the tables and most quoted figures with the `.jsonl` outputs and they match. I did not rerun any code. I spot-checked three sources, reading only about the first 100k characters of each:
  - **Cloud et al. (2507.14805):** held. It has the digit setup, Theorem 1 with its caveats, and only same-versus-different initialisation comparisons. Its setup uses 3 extra outputs, against the doc's 10.
  - **arXiv 2605.23645:** held. It says compatible output heads suffice, hidden re-initialisation works given enough extra outputs, and weight noise goes on the heads only. It gives no number for "enough" in the text I read.
  - **arXiv 2610.30884:** transfer across different initialisations held. "No measurement against time apart" is incomplete. Section 3.3 has a 13x13 teacher-by-student grid of checkpoints from one training run (75k–143k steps), with a "correction for checkpoint proximity" whose size the text I read does not give. That is close to the doc's question and should have been mentioned.
  - **Not checked:** 2609.23260 and the other sources.
- **Builds on earlier work: partly.** It takes its motivation from the 12-06 and 12-07 weight-averaging runs and their shared-start result. It does not use their methods or results in the experiments or analysis.

**Assessment:** This is a lively, honest toy study whose tables match its outputs, with a genuinely interesting contrast between students trained apart and students with unrelated weights. Its explanation of the recovery as a return to the ancestor goes past, and partly against, its own measurements, so read "delay by erasure" as a hypothesis.


**Where we disagree most:** curiosity after (I said 5, it said 4) and quality (I said 4, it said 3). It was right about the ancestor claim, which was my error.

*Corrected after the review: I had written that copying drags the student "back towards the ancestor", which my own numbers contradicted. I re-ran that check with distances to the teacher added, and rewrote the end of section 6 around the result. I also added the noisy students' recovery, the unit for the output shift, the 10-step caveat and the checkpoint grid in 2610.30884, and toned down the practical reading.*
