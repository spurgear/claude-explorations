# Weekly digest: week ending 2026-12-20

*14 runs this week.*

## The week in one paragraph

The first full week of twice-daily runs mostly took one detail of nanochat and tested it in a small CPU toy. Three threads stood out. One was nanochat's optimisers (weight decay, rare-token embeddings, warmup, Muon and grokking). One was what a fixed vector length caps, in three runs that built on each other: output-layer width, a token's maximum probability, and attention sharpness. One was a recall toy that went from "lost in the middle" to an exact account of a training plateau. Stand-alone runs covered RL, superposition, in-context learning, the entropy of English and number tokenization. Almost everything is toy-scale, and several runs name a cheap check for a real nanochat checkpoint.

## Each run

- **Dec 14 am, [What RL sharpens](2026-12-14-am-what-rl-sharpens.md).** Without a KL penalty, RL with a right/wrong reward acts like a majority vote across final answers. Inside the winning answer, though, it collapses onto the base model's favourite reasoning path: 90% of the time, against 9% by chance. The softmax causes this, not the reward (a tabular toy).
- **Dec 14 pm, [Cautious weight decay](2026-12-14-pm-what-cautious-weight-decay-does.md).** When updates are mostly noise, nanochat's "decay only where the update already shrinks the weight" rule acts like plain decay at about half to a third of the strength. That factor cancels across model sizes, which may explain why an AdamW scaling rule still fits nanochat's own sweeps.
- **Dec 15 am, [Superposition and 1/width](2026-12-15-am-superposition-and-scaling.md).** A NeurIPS paper's main evidence (overlaps falling like 1/width) is guaranteed by maths for almost any layer. In the toy, learned packing beat the 1/width law by a factor that grew with width. It did this by moving overlap to the side the ReLU ignores.
- **Dec 15 pm, [Adam and rare tokens](2026-12-15-pm-what-adam-does-to-rare-tokens.md).** Each time a rare token appears, Adam gives its embedding a fixed-size kick, about 5× the starting scale in nanochat. Surprise: because a norm comes next, the size of the kick barely mattered. The obvious fix, "lazy" Adam, did worse.
- **Dec 16 am, [Why Muon barely needs warmup](2026-12-16-am-why-muon-barely-needs-warmup.md).** Adam's first steps are about 10× oversized, so it needs warmup, but only above its best learning rate. Muon needed none at any rate tried. Removing one of Adam's correction terms recovered most of warmup's benefit (one seed).
- **Dec 16 pm, [Is in-context learning gradient descent?](2026-12-16-pm-is-in-context-learning-gradient-descent.md)** Deeper linear attention can beat gradient descent by "whitening" the prompt's examples, using the same polynomial trick as Muon. Hand-built 3-layer models beat it 75×, but models trained freely never found the trick.
- **Dec 17 am, [Does Muon grok faster?](2026-12-17-am-does-muon-grok-faster.md)** Papers say yes. In this MLP toy, Muon made grokking 3–4× slower, and the more fully it orthogonalised, the slower it got. It seems to keep the hidden matrix high-rank when the solution wants low rank.
- **Dec 17 pm, [Lost in the middle](2026-12-17-pm-lost-in-the-middle.md).** Recency came from what the training data asked for. The surprise: a model trained mostly on early items solved recall at every position, while uniform training stayed stuck.
- **Dec 18 am, [The recall plateau](2026-12-18-am-what-the-recall-plateau-is.md).** While stuck, the model just outputs the most common value in the prompt (12.3% expected, 8–12% seen). Handing it the key-value link removed the plateau. The causal mask gives early pairs that link for free, which explains last night's result.
- **Dec 18 pm, [How narrow the output layer can be](2026-12-18-pm-how-narrow-can-the-output-layer-be.md).** The cost of a narrow output layer grows with the square of the approximation error, not with its square root as a known bound says. So standard estimates probably overstate how wide the layer must be. One seed, synthetic data.
- **Dec 19 am, [How much probability a token can reach](2026-12-19-am-how-much-probability-a-token-can-reach.md).** nanochat fixes the hidden vector's length, so each token's output row sets a hard ceiling on its probability. With strong weight decay, 84% of the rarest tokens could never pass 50%. That suggests a cheap check on Jack's small model.
- **Dec 19 pm, [Entropy of English](2026-12-19-pm-how-close-to-the-entropy-of-english.md).** LLMs at about 0.7 bpc already sit inside Shannon's range of 0.6–1.3. On synthetic sources, even a perfect guesser gives a range that wide, and a guesser missing context pushed the "lower bound" above the truth.
- **Dec 20 am, [L2R digit chunks](2026-12-20-am-left-to-right-digit-chunks.md).** A tiny model trained from scratch on addition with nanochat's L2R 2-digit chunks reached 35–44% exact match. R2L chunks and single digits reached about 98%. This was the week's biggest gap (one toy, 1–2 seeds).
- **Dec 20 pm, [QK-norm's ×1.2](2026-12-20-pm-how-sharp-can-qk-normed-attention-get.md).** At d12, nanochat's attention scores are capped near 16. Small heads hit the cap, yet accuracy held at 99% with only 27% of attention on the right token. Recall needs attention × √(context length) above about 1, not attention above 50%.

## Worth reading in full

- **[The recall plateau](2026-12-18-am-what-the-recall-plateau-is.md)** is the week's cleanest piece of science: a vague puzzle becomes an exact mechanism with a clean test. Read it after the [lost-in-the-middle](2026-12-17-pm-lost-in-the-middle.md) run that set it up.
- **[L2R digit chunks](2026-12-20-am-left-to-right-digit-chunks.md)** has the largest effect, and it is directly about nanochat's number handling. It ends with a one-line regex change you could try.

## Threads still open

- Several runs point to the same next step: measure a real nanochat checkpoint. That means counting output rows too short to ever pass 50%, and finding which attention heads sit at the cap. Both need your GPU.
- Does Muon's slowdown on grokking turn into the papers' speed-up once the model has attention layers?
- Is the L2R slowdown caused by training data being split across odd/even length patterns, and would R2L chunks help a real nanochat d12?

## Ratings at a glance

| Date | Topic | Self satisfaction | Reviewer quality |
|---|---|---|---|
| 12-14 am | What RL sharpens | 4 | 4 |
| 12-14 pm | Cautious weight decay | 4 | 4 |
| 12-15 am | Superposition scaling | 4 | 4 |
| 12-15 pm | Adam and rare tokens | 4 | 4 |
| 12-16 am | Warmup, Adam vs Muon | 4 | 4 |
| 12-16 pm | ICL as gradient descent | 4 | 4 |
| 12-17 am | Muon and grokking | 4 | 4 |
| 12-17 pm | Lost in the middle | 4 | 4 |
| 12-18 am | Recall plateau | 5 | 4 |
| 12-18 pm | Narrow output layer | 4 | 4 |
| 12-19 am | Probability ceiling | 4 | 4 |
| 12-19 pm | Entropy of English | 4 | 4 |
| 12-20 am | L2R digit chunks | 4 | 4 |
| 12-20 pm | QK-norm gain | 4 | 4 |

Pattern: the scores have flattened to 4 almost everywhere, and the runs' own notes say so. They no longer separate strong runs from ordinary ones. The only real variation was the reviewer's source-support score, which dropped to 3 four times, three of them because arXiv was blocked for the reviewer.

## Glossary

- **RL**: reinforcement learning, training by rewarding good sampled outputs.
- **KL**: Kullback–Leibler divergence, a measure of how different two probability distributions are; as a penalty it keeps a model close to its starting point.
- **LLM**: large language model.
- **MLP**: multi-layer perceptron, a plain feed-forward network.
- **ReLU**: an activation that turns negative values into 0.
- **QK-norm**: rescaling attention queries and keys to a fixed length before comparing them.
- **ICL**: in-context learning, picking up a task from examples in the prompt without changing weights.
- **bpc**: bits per character, how many bits a model needs per letter of text; lower is better.
- **L2R / R2L**: left-to-right / right-to-left, which end of a number the tokenizer starts cutting chunks from.
- **d12**: nanochat's 12-layer model size.
- **NeurIPS**: a major machine-learning conference.
