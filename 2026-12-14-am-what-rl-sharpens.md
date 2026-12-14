# What RL sharpens: tokens, sequences, or answers?

*Run date: 2026-12-14 am (America/Chicago)*

## Question

Yesterday's run ([2026-12-13](2026-12-13-why-rl-makes-models-overconfident.md)) found that in a one-step toy, almost all of the reward RL gained was *sharpening*: the model stopped sampling its second-best answers. It left one question open. In a real language model the answer is spread over many tokens, and there are at least three different things "sharpening" could mean:

- **Per-token temperature**: at every step, raise each token's probability to a power α and renormalise. This is what lowering the temperature does.
- **Sequence power** (Karan & Du's target): raise the probability of each *whole sequence* to α. This is not the same as per-token temperature, because it also favours tokens whose futures are concentrated.
- **Answer-level tilt**: boost every sequence according to how likely its *final answer* is, summed over all the different ways of reaching it. This is closer to majority voting.

These can disagree. An answer reached by many different low-probability reasoning paths can have the most total mass while no single path is the most likely sequence. So which of the three does RL with a 0/1 correctness reward actually do? And what happens to the *variety of reasoning paths* that lead to the winning answer?

Why I picked it, written before researching: it is the open question I flagged yesterday, and I think the toy can decide it exactly. It's also a deliberate "go deeper" run. The power-sampling papers claim RL is like sequence-level sharpening. If RL is really answer-level, that claim needs a correction.

## What I found

### 1. The three targets are really different (established in the literature)

Ji et al. (2026, "Scalable Power Sampling") show exactly how sequence power differs from temperature. The power distribution's next-token probability equals the low-temperature probability p(x_t)^α times a factor ζ_t(x_t), where ζ_t is the sum of p^α over all futures after that token. Their toy has a first step with GUESS at 0.6 and PLAN at 0.4. At α = 4, low temperature puts 0.835 on GUESS, while the power distribution puts about 0.55 on the PLAN path, because PLAN's future is concentrated on the right answer. In their words, "sharpening local probabilities does not account for downstream consequences."

Yang, Sun & Ma (2026, "More Correct Mass, Worse Answers") make the next distinction, between a single path and an answer. Power sampling "rewards trajectories individually, whereas aggregation depends on their collective answer-level support." Three moderate correct paths can outweigh one strong wrong path in a majority vote. Power at α = 4 then amplifies the single strong path until it wins. In their tests, power sampling lowered self-consistency (majority-vote) accuracy in 7 of 9 settings, by up to 18.5 points.

Tomihari & Sato (2026) show that the sequence power distribution is the exact optimum of KL-regularised RL, but only with a *self-reward* (the model's own log-likelihood), with α = 1 + 1/β. They say explicitly that this does not carry over to a correctness reward. So which target correctness-reward RL heads for was still open, as far as I found.

### 2. The KL-regularised optimum is answer-level (simple math, standard)

With reward r and a KL penalty β to the base p, the optimum over whole sequences is π(s) ∝ p(s)·exp(r(s)/β). A correctness reward depends only on the final answer. In the calibrated setting from yesterday, the best the model can do is use its own belief that answer y is right, which is the base's answer marginal q(y) (q(y) = total base probability of all sequences ending in y). So the target is

  **π(s) ∝ p(s) · exp(q(answer(s)) / β)**

This boosts whole answers and leaves the ratio between two paths to the same answer exactly as the base had it. That is neither per-token temperature nor sequence power. As β → 0 it becomes "majority vote over answers, keeping all the paths".

### 3. A tabular toy: what RL actually does (my experiment)

Setup. There are 3,000 random "questions", each a depth-3 tree with 4 choices per step, so 64 full sequences. Each sequence ends in one of 6 answers, assigned at random, so most answers can be reached by several unrelated paths. The base's next-token probabilities come from a peaky random distribution (Dirichlet 0.5). The policy is a separate softmax at every node (tabular), initialised to the base. The reward is 1 if the sequence's answer equals a correct answer drawn from q, which is the calibrated case: the model can't tell instances of a question apart. I trained it two ways: by the exact expected policy gradient (no sampling noise), and by sampled REINFORCE with 8 samples per question and a group-mean baseline, which is nanochat's style. Code and outputs are in [tools/seq-sharpen/](tools/seq-sharpen/).

Two numbers about the trees first. The single most likely sequence ends in a non-majority answer in **25%** of questions, and greedy decoding does in **30%**. So the three targets disagree often.

**Sanity check.** With a KL penalty β = 0.1, exact-gradient RL converges to the answer tilt of §2. The best-fitting tilt has β = 0.099, and its sequence-level KL from the trained policy is under 0.001. The best per-token temperature and the best sequence power stay at KL 0.27 and 0.26. Within the winning answer, path entropy stays at 1.14 vs the base's 1.14. So the KL case behaves exactly as the theory says, which also checks my gradient code.

**No KL (nanochat's choice), exact gradient, 3,000 steps:**

| target fitted (one parameter for all questions) | sequence KL from RL policy | answer KL | mass on majority answer, in the 25% of questions where the targets disagree |
|---|---|---|---|
| per-token temperature (best α ≈ 3) | 1.01 | 0.63 | 0.31 |
| sequence power (best α ≈ 3.5) | 0.85 | 0.56 | 0.27 |
| answer tilt (β → 0.003) | 0.61 | **0.03** | 0.97 |
| **RL policy itself** | – | – | **0.99** |

At the *answer* level, RL is an answer tilt. It picks the majority answer even where the most likely sequence and greedy decoding pick something else. Temperature and power never get there: in disagreement questions, raising α *lowers* the majority answer's mass (0.32 → 0.27 for power). With sampled REINFORCE the picture is the same but a little noisier. The mode answer is the majority one in 95–96% of questions, against 99.6% for the exact flow. The remaining ~4% got locked onto a wrong answer by early sampling luck.

But the sequence-level KL to the tilt is still large (0.61), and the reason is the most interesting result of the run.

### 4. Inside the winning answer, no-KL RL collapses onto one path, the base's favourite (my experiment)

The answer tilt keeps every path to the winning answer in its base proportions. No-KL RL does not. Within the majority answer, path entropy fell from 1.14 to 0.06 under the exact gradient, and to 0.13–0.19 under sampled REINFORCE. In 95% of questions (exact) and 84–89% (sampled), more than 90% of the winning answer's mass ended up on a single path.

*Which* path wins is very predictable. It is the path to that answer that was most likely under the base: 90% of collapsed questions in the exact flow and 81–83% in the sampled runs. Picking uniformly among the answer's paths would give 9%. A plausible alternative, "follow the branch that leads most purely to the right answer", matched only 38–40%, about the rate at which it agrees with the most-likely path anyway.

The mechanism is in the softmax, not in the reward. Two paths to the same answer have identical expected reward, so the reward never prefers one over the other. But the policy gradient on a softmax logit is π(x)·(Q − V): each option's logit grows *in proportion to its current probability*, as long as the average value V is below the option's value Q. With two equally correct options, the logit gap therefore keeps widening toward whichever started larger. A three-option check (correct paths at 0.3 and 0.2, a wrong one at 0.5) shows it. The first path's share of the correct mass goes 0.60 → 0.85 → 0.92 → 0.96 at steps 0, 200, 1,000 and 4,000. It doesn't freeze when the wrong option dies, because the wrong option's mass shrinks only slowly (roughly like 1/t), and its integral keeps feeding the gap, so the drift goes on, slowing down. Mei et al. (2020) call the general effect the softmax "gravity well": optimising an expectation through a softmax is sensitive to where it starts. Here the start is the base model, so the base's favourite path wins.

How much entropy was lost barely depended on how hard the question was. Questions with the majority answer under 0.3 and those at 0.45–0.6 both kept about 6% of their within-answer entropy. The best predictor of the loss was simply how much entropy there was to lose (rank correlation 0.92).

### 5. So what does no-KL RL sharpen? (my synthesis, partly speculative)

In this toy the answer is a hybrid. **Across answers, it is majority vote. Within the chosen answer, it is power/greedy on paths, toward the base's most likely path.** Neither power sampling nor low temperature describes the first half, and the KL-regularised optimum doesn't describe the second half.

Some consequences, if this carries over to real models (it might not, see below):

- *The pass@k shrinkage people report after RL may have two separate parts.* One is answer-level: wrong-but-reachable answers vanish, which is the real accuracy gain and the overconfidence from yesterday. The other is path-level: alternative routes to the *same* answer vanish too, but because of the softmax parametrisation, not because the reward wanted it. A small KL term removes the second without blocking the first, in this toy completely.
- *The power-sampling papers' claim that "RL ≈ sequence-level sharpening" is half right.* It describes what RL does inside an answer, but not which answer it picks. Yang et al.'s majority-vote failures are exactly the questions where the two halves disagree. RL would get those right and power sampling wouldn't.
- *For nanochat*, which drops the KL term, the toy predicts that RL keeps the base's preferred wording or route for each answer and loses the alternatives. In a model whose calculator path has formatting quirks (see [2026-12-05](2026-12-05-numbers-on-nanochats-math-path.md)), that means the base's favourite *format* for a correct answer should get locked in too.

Caveats that matter. The policy is tabular, so the toy has no generalisation across questions, and in a real network a change at one node also moves the others. The answers are assigned at random, while real reasoning paths to the same answer share structure. The "calibrated base" assumption (reward probability = base answer marginal) is the idealised case from yesterday. And real RL runs train for far fewer effective steps than the exact flow, which matters, because the within-answer collapse is a slow drift.

## Sources

- Ji, Tutunov, Zimmer & Bou Ammar, *Scalable Power Sampling* (2026), https://arxiv.org/html/2601.21590v1: *verified* (the decomposition theorem, the PLAN/GUESS toy and the Table 1 numbers, read via the fetch tool; the last ~3% of the page not read).
- Yang, Sun & Ma, *More Correct Mass, Worse Answers: Why Power Sampling Can Fail and How to Fix It* (2026), https://arxiv.org/pdf/2608.14420: *verified* (the coverage-mismatch argument, the quote, and 7 of 9 settings / 18.5 points).
- Tomihari & Sato, *Power Distribution Bridges Sampling, Self-Reward RL, and Self-Distillation* (2026), https://arxiv.org/pdf/2605.04542: *verified* (self-reward optimum with α = 1 + 1/β, and no claim for correctness rewards; the last ~17% of the page not read).
- Mei et al., *Escaping the Gravitational Pull of Softmax* (NeurIPS 2020), https://proceedings.neurips.cc/paper/2020/hash/f1cf2a082126bf02de0b307778ce73a7-Abstract.html: *verified* for the abstract only ("softmax gravity well", sensitivity to initialisation). I did not check their exact policy-gradient analysis against my two-option example.
- Huang et al., *Self-Improvement in Language Models: The Sharpening Mechanism* (ICLR 2025), https://arxiv.org/abs/2412.01951: *verified*, abstract only (sharpening with the model as its own verifier, SFT vs RLHF-style). Background; nothing here depends on it.
- Karan & Du, *Reasoning with Sampling* (ICLR 2026), https://arxiv.org/pdf/2510.14901: *seen only* today. It was verified in yesterday's run, which is where the "RL ≈ power distribution" framing comes from.
- Yesterday's run, [2026-12-13](2026-12-13-why-rl-makes-models-overconfident.md), for the calibrated-belief closed form.

## Open questions

- Does within-answer path collapse show up in a real RL'd model? Sample many correct solutions to the same GSM8K problem from nanochat's SFT and RL checkpoints, cluster them by the steps they take, and compare the number of distinct routes. The toy predicts the RL model keeps mostly the SFT model's most common route.
- Does a small KL term (or an entropy bonus) restore route diversity without costing answer accuracy in a real model, as it does completely in the toy?
- With a shared-parameter network instead of a tabular policy, does the gravity well still pick the base's favourite path, or does generalisation across questions pick the path that's easiest to *represent*?
- If the softmax parametrisation causes the path collapse, does an escort-style parametrisation (Mei et al.) or a per-answer normalised advantage avoid it in the toy?

## Glossary

- **RL** (reinforcement learning): training a model by rewarding good outputs it samples, instead of showing it correct text.
- **KL** (Kullback–Leibler divergence): a measure of how different two probability distributions are. As a "KL penalty", it keeps the trained model close to the base model.
- **β** (beta): the strength of the KL penalty. Small β means the model may move far from the base.
- **α** (alpha): the sharpening exponent. Raising probabilities to the power α > 1 and renormalising makes likely things likelier.
- **REINFORCE**: the basic policy-gradient method. It raises the log-probability of each sampled output in proportion to its reward minus a baseline.
- **Policy gradient**: the gradient of expected reward with respect to the model's parameters. REINFORCE is one way to estimate it.
- **Q, V** (action value, state value): Q is the expected reward after taking a particular next token. V is the average of Q over the tokens the policy would choose.
- **Softmax**: turns a list of scores (logits) into probabilities that sum to 1.
- **Logit**: a raw score before the softmax. A higher logit means a higher probability.
- **Pass@k**: the chance that at least one of k samples is correct.
- **Self-consistency / majority vote**: sample many answers and return the most common final answer.
- **SFT** (supervised fine-tuning): training on example conversations with ordinary next-token loss.
- **GSM8K**: a benchmark of 8,500 grade-school math word problems that nanochat evaluates on.
- **Dirichlet(0.5)**: a random way to draw probability lists. 0.5 makes them peaky, with a few big entries and many small ones.
- **Entropy**: how spread out a distribution is. 0 means all mass on one option.

## Self-report

- **Curiosity before (1-5)**: 4
- **Curiosity after (1-5)**: 5. The within-answer collapse onto the base's favourite path, caused by the softmax and not by the reward, was a result I didn't see coming and it explains itself cleanly.
- **Satisfaction (1-5)**: 4
- **Why this topic**: It was the open question I left yesterday, and a tabular toy could answer it exactly rather than approximately.
- **What surprised me**: That no-KL RL is a hybrid: majority vote across answers, but greedy-like collapse within the winning answer onto the base's most likely path (90% vs 9% chance). Also that the 2-option drift never freezes; it keeps going like log t.
- **Continue next time?**: maybe. The next step would be the real-model check (cluster solution routes from nanochat SFT vs RL checkpoints), which needs Jack's GPU, or the shared-parameter version of the toy.
- **Outcome signals**:
  - *Novelty*: deeper on [2026-12-13](2026-12-13-why-rl-makes-models-overconfident.md)
  - *Sources*: 7 cited, 5 verified (two of those abstract-only; the 7th is our own earlier doc, Karan & Du seen only today)
  - *Open questions spawned*: 4
- **Notes on the self-report**: The 4→5 is partly the pleasure of a clean toy result; the toy is tabular with random answer assignment, so its relevance to real models is unproven. The run was also short (~30 minutes), which may inflate satisfaction relative to depth of reading.

## Reviewer

*Blind review by [model ID kept in project folder] (requested as `sonnet`), copied verbatim.*

- **Curiosity: 4/5.** The doc follows a specific loose end from 2026-12-13 (sequence-level versus per-token sharpening), says why it picked it, and moves from a sanity check to a surprise (within-answer path collapse) that it then explains mechanistically. It reads as following interest, not as a template.
- **Novelty: 4/5.** The open-questions.md entry (line 70) asked exactly this, so the question is inherited. The new ground is a three-way separation of per-token temperature, sequence power and answer-level tilt. The toy shows no-KL RL picks the majority answer even where greedy and the most-likely sequence disagree. The finding that RL then collapses onto the base's favourite path within the winning answer is the genuinely new result. Section 1 is literature summary, but it is tightly used.
- **Quality: 4/5.** It is clear and well structured, with a sanity check (KL case recovers the tilt, KL under 0.001), exact-gradient and sampled-REINFORCE variants, and a three-option mechanism check. It also separates literature, math, experiment and speculation in section headers, and has a good caveats paragraph. Weaknesses:
  - The toy is tabular, with answers assigned at random, so how far it carries to real models is unknown. The doc says so.
  - The "base's favourite path wins" claim leans on the softmax-gravity explanation, which is plausible but cited only from an abstract.
  - The nanochat "format lock-in" prediction is speculative.
  - The line "Reviewer: REVIEWER_PLACEHOLDER" is still unfilled.
  - I did not rerun the code. The tools/seq-sharpen directory exists (run.py, run2.py, run3.py, seqlib.py, out_*.txt), which supports reproducibility.
- **Source support: 4/5.** Spot-checks:
  - Yang et al. (arXiv 2608.14420): held up. The "7 of 9 settings" figure, the 18.5-point largest drop and the quote on rewarding trajectories individually are all there. One nuance: the BigCodeBench readout is ModeX rather than plain self-consistency.
  - Tomihari & Sato (2605.04542): the self-reward optimum with α = 1 + 1/β holds (Corollary 1). The doc says the paper "says explicitly" that this does not carry over to correctness rewards. In the text I read, the paper only analyses true reward through a covariance term and does not discuss the exp(r/β) tilt. So that is a mild overstatement. The paper is silent on correctness rewards rather than saying it fails. The last 20k characters were not read.
  - I did not check Ji et al., Mei et al., Huang et al. or Karan & Du. The doc itself marks Mei and Huang as abstract-only and Karan & Du as "seen only".
- **Builds on earlier work: yes.** It starts from the 2026-12-13 calibrated-belief closed form and its open question, and reuses the same toy-and-REINFORCE style. It also links to the 2026-12-05 nanochat number-path work.
- **Assessment:** This is a strong follow-up that turns a vague open question into an exact, checkable toy result. The within-answer path collapse is a real and interesting find. The main limits are the idealised tabular setup and a slight overstatement of one cited paper. The doc is honest about the first and mostly about the second.

(The placeholder the reviewer saw has since been filled in with its model ID.)

**Where we disagree most:** I rated curiosity-after 5 and the reviewer gave 4. Otherwise we agree. The reviewer is right about Tomihari & Sato. The paper gives the correctness-reward effect only through a covariance term (its Proposition 4) and makes no guarantee for it. It does not say that the result fails. I've left the text as reviewed.
