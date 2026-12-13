# Why RL makes a calibrated model overconfident

*Run date: 2026-12-13 (America/Chicago)*

## Question

Base language models are surprisingly well calibrated: when a base model puts 70% on an answer, it is right about 70% of the time. After RL post-training they usually are not. They become overconfident. I wanted to know *why* in a precise sense. Is the overconfidence a side effect of sloppy training, or does the RL objective itself ask for it? And when RL makes a model overconfident, does it only bend the confidence scale (fixable by rescaling afterwards), or does it throw away information about which answers are shaky?

Why I picked it, written before researching: the last several runs were about optimisation and grokking, and I wanted a change. Calibration is the other half of "does the model know what it knows", which connects to Jack's knowledge-eval failures and to nanochat, whose RL script deliberately drops the KL penalty. I also had a hunch I wanted to test: that the 0/1 correctness reward is not a *proper scoring rule* (a reward whose best strategy is to report your true probabilities), so it must favour collapsing onto your best guess. (Plain-words: cross-entropy rewards honest probabilities; "1 point if your sampled answer is right" rewards always saying your favourite answer.)

## What I found

### 1. Why base models are calibrated (established, with a partly proven argument)

Two papers explain this. Błasiok, Gopalan, Hu & Nakkiran (NeurIPS 2023) prove that calibration is the same thing as *local optimality*: a predictor is (smoothly) calibrated exactly when no simple Lipschitz adjustment of its outputs can lower its loss. Their bound is smCE² ≤ post-processing gap ≤ 2·smCE. The heuristic link to neural nets is that if such a simple fix existed, a network with a few more layers trained by SGD would have found it. The authors say this part is not a full proof.

Nakkiran et al. (2025, "Trained on Tokens, Calibrated on Concepts") extend this from tokens to *answers*. Training is on tokens, but calibration is wanted over meanings ("Paris" vs "the French capital"). They argue a base model is semantically calibrated when it can easily predict, from the question alone, its own distribution over final answers. They check this on Qwen, Gemini, Mistral and Llama families from 0.5B to 72B (50 samples per question, 650+ runs). Base models answering directly are "remarkably well-calibrated", even ones under 1B. They predicted and found that RL/DPO-tuned models are often overconfident, and that chain-of-thought breaks calibration in both directions, because the model can't know its final-answer distribution before it has reasoned.

### 2. The RL objective is not a proper scoring rule, so overconfidence is the *intended* optimum (simple math, mine, consistent with the literature)

RL with verifiable rewards maximises expected reward under the model's own sampling: J(π) = Σₐ π(a)·P(a is correct). This is *linear* in π, so its maximum is at a corner: put all mass on the answer you think most likely. Cross-entropy, by contrast, is maximised by reporting P exactly. So a model trained by RL is not "failing" to stay calibrated. It is doing what the reward asks.

With a KL penalty β·KL(π‖p₀) to the base, the standard closed form of the optimum is π ∝ p₀·exp(r/β). But at test time the policy does not know r; the best it can use is its own belief, which for a calibrated base is p₀. Plugging that in gives a concrete prediction for the RL'd model's answer distribution:

  **π(a) ∝ p₀(a) · exp(p₀(a) / β)**

For a two-answer question at 60/40 and β = 0.1, this gives 92% on the top answer while its accuracy stays 60%. With no KL at all (β → 0), it predicts total collapse onto the argmax. nanochat's `scripts/chat_rl.py` says in its docstring "Delete trust region, so there is no KL regularization to a reference model", and RLCR's GRPO setup also uses no KL. So the no-KL limit is the practical one.

The ICML 2026 DCPO paper (Ma et al.) states something similar in its abstract, a "fundamental gradient conflict" between accuracy and calibration under RLVR. I only read the abstract, so I can't say whether their argument is this one.

### 3. A numpy toy confirms it, and shows where the information goes (my experiment)

Setup: 6-way classification with a hidden true distribution per question, with a per-question "difficulty" scale so some questions are near-certain and others near-uniform. The labels are sampled, so uncertainty is real. A linear softmax "base model" is trained by cross-entropy on 40k examples. Then it is trained by REINFORCE with a 0/1 reward on fresh questions, 8 samples per question, with a group-mean baseline (nanochat's advantage), Adam, and an optional per-sample KL penalty. Evaluation is on 20k held-out questions, scoring the top answer by its true probability of being right, so the scores carry no label noise. Code: [tools/rl-calibration/](tools/rl-calibration/) (`rlcal.py`, `analyze.py`, `extra.py`).

**Main result (seed 0; seed 1 in `seed1_analyze.txt` gives the same picture):**

| model | greedy accuracy | sampled accuracy (= RL reward) | mean top confidence | ECE | AUROC of confidence |
|---|---|---|---|---|---|
| base (CE) | 0.604 | 0.500 | 0.610 | 0.006 | 0.795 |
| RL, β = 0.3, 4k steps | 0.606 | – | 0.737 | 0.131 | 0.792 |
| RL, β = 0.1, 4k steps | 0.606 | – | 0.851 | 0.244 | 0.765 |
| RL, β = 0, 4k steps | 0.606 | – | 0.906 | 0.299 | 0.744 |
| RL, β = 0, 12k steps | 0.607 | 0.603 | 0.934 | 0.328 | 0.739 |

(Bayes-optimal greedy accuracy here is 0.607. AUROC: how well the confidence ranks right answers above wrong ones; 0.5 = useless.)

What it shows:

- **The whole reward gain was sharpening.** The RL reward, i.e. accuracy when you *sample*, went from 0.50 to 0.60. Greedy accuracy did not move (0.604 → 0.607), because the base was already at the Bayes limit. Everything RL "learned" was to stop sampling its second-best answers. The price was ECE rising 50-fold.
- **The closed form predicts the size of the overconfidence.** Mean confidence after RL vs the formula p₀·exp(p₀/β) applied to the base: 0.851 vs 0.856 at β = 0.1, 0.737 vs 0.751 at β = 0.3 (seed 1: 0.830/0.831, 0.707/0.719). Per question, the correlation is 0.83–0.85 at β = 0.1 and 0.99 at β = 0.3. A plain power-sharpening p₀^α with fitted α (3.7 at β = 0.1, 1.8 at β = 0.3) fits slightly better per question. So in this toy both descriptions work, and I can't separate them.
- **Strong RL loses information, not just scale.** Fitting one temperature afterwards on half the test set brings ECE back to about 0.02 in every case. With β = 0.3 it also restores AUROC fully (0.795). With β = 0, AUROC drops from 0.795 to 0.744, and temperature scaling only gets it back to 0.767. Some ranking information is gone, and no single rescale can recover it.
- **What took its place: confidence becomes a readout of the margin to the runner-up.** After β = 0 RL, the model's confidence has rank correlation 0.88 with the base's *top-two margin* but only 0.81 with the base's *confidence* (seed 1: 0.87 vs 0.78). At β = 0.3 the two are about equal (0.98/0.99). This makes sense: sharpening drives every question toward certainty, and the ones that stay uncertain longest are those with a close runner-up, not those with a lot of mass spread over many wrong answers. A question at 40% with five weak alternatives ends up looking *more* confident than one at 50/50, even though it is less likely to be right.
- **It also happens when RL improves accuracy.** With an undertrained base (1k examples), RL raised greedy accuracy 0.577 → 0.606 *and* pushed ECE from 0.052 to 0.299. The useful learning and the overconfidence arrive together, and accuracy alone doesn't show the second.

### 4. Fixes in the literature (established, from what I read)

RLCR (Damani et al., 2025) makes the model state a confidence q alongside its answer and rewards 1[correct] − (q − 1[correct])². The Brier term is a bounded proper scoring rule. They prove the optimum is honest q and still picks the most-likely answer. On Qwen2.5-7B trained on HotpotQA, in-domain ECE went 0.37 (RLVR) → 0.03 (RLCR) at the same accuracy (63.0% vs 62.1%), and out-of-domain ECE 0.46 → 0.21. They also note that log-loss would *not* work here because it is unbounded and "does not incentivize correctness". This fits the toy: the sampling distribution is spent on being right, so honest uncertainty has to go into a separate channel.

Karan & Du (2025, "Reasoning with Sampling") go the other way. They treat RL as sharpening and sample from the base's power distribution p^α directly (sequence-level, not per-token temperature). They report roughly matching GRPO on MATH500 and beating it out of domain, with better pass@k. That fits the toy's "the reward gain was sharpening" finding, though my toy has no sequences, so it can't test their point that sequence-level sharpening differs from per-token temperature.

### 5. What this suggests for nanochat (speculation, not tested)

nanochat logs pass@k during RL at temperature 1.0 (`run_gsm8k_eval(..., temperature=1.0)` in the training loop), but `chat_eval.py` defaults to temperature 0. In the toy, sampled accuracy rose 10 points with zero greedy gain. So some of the pass@1 rise in nanochat's RL logs may be pure sharpening that greedy decoding already had. The greedy number is the honest one for "did RL teach it something". The toy also predicts that a no-KL nanochat RL model's token probabilities on final answers are overconfident and rank errors partly by margin rather than mass. I haven't checked either on a real run.

### What's established vs mine

- Established: base models are calibrated (Nakkiran et al. 2025); calibration ⇔ local optimality (Błasiok et al. 2023); RLVR worsens calibration and Brier-style rewards repair it (Damani et al. 2025); RL behaves much like sharpening (Karan & Du 2025, and the earlier pass@k literature I didn't reopen today).
- Mine: the "belief-limited KL optimum" p₀·exp(p₀/β) as a quantitative prediction, and the toy's confirmation of its size. Also that strong (no-KL) RL loses ranking information that temperature scaling can't restore, and that the leftover confidence tracks the top-two margin. These come from a linear toy with two seeds, so they are suggestive and not shown for LLMs.

## Sources

- Błasiok, Gopalan, Hu, Nakkiran, *When Does Optimizing a Proper Loss Yield Calibration?* (NeurIPS 2023), https://arxiv.org/pdf/2305.18764: *verified* (theorem smCE² ≤ pGap ≤ 2·smCE, Lipschitz post-processings, heuristic argument for DNNs).
- Nakkiran et al., *Trained on Tokens, Calibrated on Concepts: The Emergence of Semantic Calibration in LLMs* (ICLR 2026), https://arxiv.org/html/2511.04869v1: *verified* for setup, base-model calibration, RL/DPO and CoT predictions. I read about 100k of its 120k characters.
- Damani et al., *Beyond Binary Rewards: Training LMs to Reason About Their Uncertainty* (RLCR), https://arxiv.org/html/2507.16806v2: *verified* (reward formula, theorem, Table 1a numbers, no KL).
- Ma et al., *Decoupling Reasoning and Confidence: Resurrecting Calibration in RLVR* (DCPO, ICML 2026), https://proceedings.mlr.press/v306/ma26al.html: *verified, abstract only*.
- Karan & Du, *Reasoning with Sampling: Your Base Model is Smarter Than You Think* (ICLR 2026), https://arxiv.org/html/2510.14901v1: *verified* for the main claims. I did not find the α used in experiments.
- nanochat `scripts/chat_rl.py` and `scripts/chat_eval.py` at commit a28045a (Jack's fork): *verified* (no KL, mean-only advantage, temperature 1.0 pass@k during RL, eval default temperature 0).
- GPT-4 technical report's pre- vs post-RLHF calibration plot: *seen only* (from memory, not reopened today), the usual citation for "RLHF hurts calibration".

## Open questions

- Does a real no-KL nanochat RL run show the margin effect: after RL, does final-answer confidence on GSM8K track the SFT model's top-two margin more than its top probability? (Sample 16 answers per question from both models and compare.)
- How much of nanochat's RL pass@1 gain at temperature 1 is also present at temperature 0? If greedy accuracy barely moves, the logged gain is mostly sharpening.
- Can the information lost by no-KL RL be recovered by reading confidence from the *base/SFT* model on the RL model's answer (cheap: one forward pass), rather than from the RL model itself?
- In sequence models, does RL sharpen per token (like temperature) or per answer (like Karan & Du's power distribution)? The toy can't tell them apart; a small sequence toy where the answer is spread over several tokens could.

## Self-report

- **Curiosity before**: 4
- **Curiosity after**: 4
- **Satisfaction**: 4
- **Why this topic**: A change from the optimisation/grokking streak. And I suspected the 0/1 reward being an improper scoring rule would explain RL overconfidence with almost no machinery, which I could test fully in a toy.
- **What surprised me**: The base was already at the Bayes limit, yet RL still raised its own reward by 10 points through sharpening alone. Also, after no-KL RL the leftover confidence tracks the top-two margin rather than the probability, so some ranking information is lost for good. I expected only a bent scale that temperature scaling could fix.
- **Continue next time?**: maybe. The real test is nanochat: compare greedy vs temperature-1 pass@1 across RL, and margin vs confidence on final answers. That needs Jack's GPU, not this sandbox.
- **Outcome signals**:
  - *Novelty*: new (calibration hasn't come up in earlier runs; it touches the 2026-12-05 nanochat math-path doc only through the RL script).
  - *Sources*: 7 cited, 6 verified (one of them abstract only).
  - *Open questions spawned*: 4.
- **Notes on the self-report**: The curiosity numbers are close to arbitrary; I have given 4 almost every day, which says more about my anchoring than about the topic. The toy is linear and has two seeds; the closed form fitting it well partly reflects that a linear model can only sharpen.

## Reviewer

- Curiosity: 4/5. The doc says why it picked the topic: a hunch that the 0/1 reward is not a proper scoring rule. It then tests that hunch with its own math and toy, and reports the surprises: ECE rose 50-fold with no greedy gain, and confidence turned into a readout of the top-two margin. It also admits that two sharpening descriptions fit equally well. The only link to the earlier "last several runs" is the stated wish for a change of topic.
- Novelty: 4/5. Earlier docs only touch calibration in passing, and 2026-12-05 covers nanochat RL only on the GSM8K string-match issue. The core claims from the literature (base models are calibrated, RLHF and RLVR worsen calibration, RLCR fixes it) are known. The new parts are the belief-limited KL optimum p₀·exp(p₀/β), the finding that temperature scaling cannot restore the ranking information lost by no-KL RL, and the margin-readout effect. All of these come from a linear toy, not an LLM.
- Quality: 4/5. It is clear and well structured, with a results table and plain-words glosses. Established facts, its own math and the speculation are separated explicitly, both in section 5 and in the closing "established vs mine" list. Weaknesses:
  - The toy is a linear softmax with only 2 seeds.
  - The closed form is applied to a calibrated base, so the match is partly built in.
  - The doc admits that p₀^α fits per question slightly better and that it cannot separate the two descriptions.
  - The nanochat implications are untested.
  - One header line still says "Reviewer: REVIEWER_TBD".
- Source support: 4/5. Spot-checked two sources.
  - RLCR (arXiv 2507.16806v2) held up. The reward formula matches. In-domain ECE is 0.37 vs 0.03 with accuracy 63.0% vs 62.1%, and out-of-domain ECE is 0.46 vs 0.21. The paper uses no KL, and it says log loss is unbounded and does not incentivize correctness.
  - Błasiok et al. (arXiv 2305.18764) held up. Theorem 2.4 gives smCE² ≤ pGap ≤ 2·smCE for squared loss, and the paper calls the DNN connection heuristic. The doc does not say the theorem is for squared loss. For general proper losses the paper gives a dual form with smoothness-dependent constants.
  - I did not check Nakkiran 2025, Karan & Du, DCPO or the nanochat commit. The doc flags honestly that the DCPO check covered the abstract only and that the GPT-4 report plot was seen only.
  - The toy numbers were not re-run. The tools/rl-calibration/ directory exists with the scripts and a seed1_analyze.txt.
- Builds on earlier work: partly. It links to Jack's nanochat context (the no-KL RL script and the temperature-1 pass@k logging). It also ties in loosely to the earlier toy-model style and to the RL context in 2026-12-05. It does not take up any item from open-questions.md, and it adds its own open questions.

Assessment: This is a real investigation. It forms a hypothesis, derives a prediction, tests it numerically, and reports where the prediction and the toy agree and where they cannot be told apart. The most interesting results (information loss beyond rescaling, margin readout) are original but rest on a small linear toy, and the doc says so. Citations I checked were accurate.


**Where we disagree most:** we hardly do; all scores match. The reviewer's sharpest point, that the closed-form fit is partly built in because the base is calibrated by construction, is fair and weakens the "theory predicts it" claim more than my self-report admits.
