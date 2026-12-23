# When picking the best of n answers backfires: a hump the reward model never saw

*Run date: 2026-12-23 pm (America/Chicago)*

## Question

"Best-of-n" is the simplest way to improve a model's answers: sample n of them, score each with a reward model, and keep the top one. The reward model is only a stand-in (a *proxy*) for what people really want (the *gold* reward). Gao, Schulman and Hilton (2022) measured what happens as n grows. The gold reward climbs, peaks and then falls, even though the proxy score keeps rising. They fitted the curve with a strikingly simple formula, d(α − βd), where d = √KL measures how far selection has moved you from the original model.

What pulled at me is that they give that formula as an empirical fit. **Why a quadratic? And what decides the n at which things turn bad?** My guess before running anything was that the turning point is set by data. A reward model trained on N comparisons has seen about 2N answers, so it should be trustworthy up to roughly the best 1-in-2N answer, and the turning point should move out as N grows. That guess turned out to be wrong.

## What I found

### 1. What's already known

- Gao et al. fit best-of-n with d(α − βd) and RL with d(α − β·log d). They tie α to "regressional" Goodhart (ordinary noise in the proxy) and say "extremal" Goodhart (the proxy failing in unusual regions) is mostly responsible for β. They also prove that with plain independent Gaussian noise alone, gold rises forever.
- Kwa et al. (2024) make tails the deciding factor. If the proxy's error is *independent* of the true value and light-tailed, more selection keeps paying. If the error is heavy-tailed, the gain vanishes. The real reward models they checked looked light-tailed.
- Khalaf et al. (2025) prove that, under mild conditions, gold reward as a function of n is either monotone or has a single turning point.

### 2. A small piece of theory

Best-of-n sees the proxy only through its ranking. So everything depends on one curve: the average gold reward of answers that have a given proxy score, E[gold | proxy]. Two consequences follow in a line or two each (I haven't seen either stated this way, but they are simple enough that they may well be somewhere):

- **A calibrated proxy never over-optimises.** If E[gold | proxy = s] = s, the expected gold reward of the winner equals its expected proxy score, and the expected maximum of n draws only goes up. Noise can make a calibrated proxy weak, but it can't make it backfire. Backfiring needs a stretch at the top of the ranking where gold goes *down* as proxy goes up.
- **Gao's quadratic falls out of the simplest case that has such a stretch.** Let answers be Gaussian. Let one feature z have a hump: more is better up to a point z\*, then worse (think of answer length). So gold = a·z − b·(z² − 1)/√2. Let the proxy be linear, knowing only "more is better", with correlation ρ to z. Then E[gold | proxy = s] = aρ·s − bρ²·(s² − 1)/√2 exactly. If you tilt the distribution exponentially toward high proxy scores (an idealised RL with a KL penalty), the result is exactly **d(α − βd), with α = √2·aρ and β = √2·bρ²**. For best-of-n the same form fits almost perfectly (typical error 0.001–0.003 for n up to 1,000), with coefficients close to those.

So here α measures how well the proxy tracks the feature, and β measures how sharply gold bends back. One odd consequence is that β grows as ρ², faster than α. A linear proxy that tracks z *better* turns over *earlier* (n ≈ 33 at ρ = 1, 114 at ρ = 0.8, for z\* = 2), because it pushes harder toward the hump.

This is one mechanism that yields the formula, not proof that it is what happens in real reward models. It also predicts the same quadratic for idealised RL, while Gao et al. needed a log form for real RL. So something in real RL isn't captured here.

### 3. The toy

An "answer" is 20 independent Gaussian numbers. Gold is the hump above, on the first number. The proxy is a ReLU network (two hidden layers of 64) trained on N noisy A-vs-B comparisons, with early stopping on held-out comparisons. I then compute the expected gold of best-of-n from a pool of a million fresh answers. "Peak n" is where gold is highest on a grid of n up to 10,000. The peaks are flat, so read it as good to about a factor of 2.

**No hump, no backfire.** With a smooth random network as gold and no built-in hump, gold was still climbing at n = 100,000 for proxies trained on 1,000 or 10,000 comparisons, even at a proxy–gold correlation of 0.65 (one seed). An imperfect reward model isn't enough by itself. The same held when I blended the hump with a random network (3 seeds, to n = 10,000): there was enough else to gain that the hump never dominated.

### 4. More data barely moves the turning point

Hump at z\* = 2, 3 seeds each:

| comparisons N | correlation with gold | peak n (each seed) | gold at the peak | gold at n = 10,000 |
|---|---|---|---|---|
| 100 | 0.65 | 100, 1,000, 1,334 | 1.02 | 0.94 |
| 300 | 0.78 | 75, 178, 100 | 1.07 | 0.83 |
| 1,000 | 0.86 | 56, 133, 56 | 1.09 | 0.83 |
| 3,000 | 0.93 | 56, 75, 56 | 1.09 | 0.87 |
| 10,000 | 0.97 | 56, 133, 56 | 1.10 | 0.92 |
| 30,000 | 0.98 | 56, 75, 75 | 1.10 | 0.96 |

From N = 300 to 30,000, a hundredfold increase, the turning point stays around 50–200. If anything it moves *in*. What data does improve is the depth of the fall past the peak, and only slowly. Even at 0.98 correlation the proxy still backfires. The proxies that lose most at n = 10,000 are the middling ones. A very poor proxy doesn't push hard enough to reach the bad region.

What does move the turning point is where the hump sits. At N = 3,000 (2 seeds each, 3 for z\* = 2):

| hump at z\* | 1 / P(z > z\*) | peak n, learned proxy | peak n, linear-proxy theory (ρ = 0.97) |
|---|---|---|---|
| 1.5 | 15 | 24, 18 | 13 |
| 2.0 | 44 | 56, 75, 56 | 38 |
| 2.5 | 161 | 316, 422 | 139 |
| 3.0 | 741 | 2,371, none by 10,000 | 681 |

In this toy, then, **the turning point is set mainly by how rare it is for the base model's answers to lie past the hump**, not by how much preference data you collected. One over that share is an order-of-magnitude guide at best. The learned proxies turned between about 1.3 and 3 times later than that, and one never turned by n = 10,000. In the linear theory a weak proxy (ρ = 0.8) turns up to 10 times later. For z\* = 2.5 and 3 there is also very little fall to see by n = 10,000.

### 5. Why more data doesn't fix it, and what does

If 1 answer in 44 is past the hump, 30,000 comparisons include over a thousand of them. The network has seen the far side. My explanation is that those answers are a tiny part of the loss, and just past a hump the slope is gentle, so ranking them wrongly costs almost nothing. Best-of-n then looks *only* there. This is the same story as yesterday's loop doc ([2026-12-22 pm](2026-12-22-pm-when-a-loop-becomes-a-trap.md)): a region that hardly matters in training decides what happens at generation time. I didn't measure the loss share directly.

That suggests spending labels differently. In `round2.py` a first proxy is trained on half the budget. The other half goes to comparisons *between best-of-k winners* of that proxy (k from 1 to 1,000). The total N is unchanged, and each pair is labelled only once. 3 seeds:

| N | all random: correlation / gold at n = 10,000 | half on winners: correlation / gold at n = 10,000 |
|---|---|---|
| 300 | 0.78 / 0.83 | 0.72 / 1.03 |
| 1,000 | 0.86 / 0.83 | 0.81 / 0.97 |
| 3,000 | 0.93 / 0.87 | 0.91 / 0.99 |

By the usual accuracy check, the proxies trained partly on winners are slightly *worse* (lower correlation with gold). Yet they fall much less. At N = 3,000 the all-random proxy loses about 0.23 from its peak and the other about 0.10. That also roughly matches ten times as much random data (0.99 vs 0.96, within the spread between seeds). It softens the backfire rather than removing it: the turning point moves out to roughly 100–240 at N = 3,000, and the peak itself is no higher (1.09 in both). At N = 300 part of the gain may just be that a weaker proxy pushes less hard.

A cheaper patch also worked: keep the proxy, get 100 noisy gold scores, fit a smooth curve of gold against proxy rank, and re-rank by the curve. With labels spread over the top of the ranking, gold at n = 10,000 came to 1.08–1.12 for N ≥ 300. But I fitted a quadratic, which is the true shape here, so this is a best case. On the blended task, where nothing was backfiring, the same patch with randomly chosen labels made things slightly *worse* (1.80 vs 1.93).

### What's established, and what's mine

- **Established:** Gao et al.'s fitted forms and their Goodhart reading, the tail theorems for independent error, and the single-turning-point theorem.
- **Mine, exact but simple:** a calibrated proxy can't backfire, and Gaussian answers with a quadratic hump and a linear proxy give d(α − βd). It also shows that light tails alone aren't a guarantee. Everything here is light-tailed, but the proxy's error depends on the answer, which Kwa et al.'s independence assumption rules out.
- **Mine, toy only (few seeds, one architecture, one kind of hump):** the turning point follows the hump much more than it follows N, and labels spent on winners cut the fall more than the same number of random labels.
- **Speculation:** that real reward models behave this way. Gao et al. found that more data gives better gold scores and less Goodharting, which fits "shallower fall". I did not check their peak positions against data size.

**A practical reading.** On something like Jack's rag-lab or a small nanochat, before raising n, take the winners at a few values of n and check *those* by hand. Overall reward-model accuracy says little about whether best-of-64 is safe.

Code and outputs: `tools/bon-turn/`.

## Sources

- Gao, Schulman, Hilton, "Scaling Laws for Reward Model Overoptimization" (2022), https://ar5iv.labs.arxiv.org/html/2210.10760. *Verified* (read through a fetch tool): both functional forms, d = √KL, best-of-n KL = log n − (n−1)/n, the α/β interpretation, the Gaussian-noise lemma, and more data giving "better gold scores and less goodharting".
- Kwa, Thomas, Garriga-Alonso, "Catastrophic Goodhart" (2024), https://arxiv.org/html/2407.14503v2. *Verified* (through a fetch tool): Theorems 5 and 6 on heavy- and light-tailed error, the best-of-n experiment, and no evidence of heavy tails in the reward models tested.
- Khalaf et al., "Inference-Time Reward Hacking in Large Language Models" (2025), https://arxiv.org/html/2506.19248v2. *Verified, partly* (first ~100k characters): Theorem 1 and Corollary 1, monotone or a single interior extremum, naming best-of-n. The part I read didn't discuss E[gold | proxy]; I can't speak for the rest.
- Hsu, Lei, Chen, "Best-of-Tails" (2026), https://arxiv.org/pdf/2603.06797v1. *Verified* (through a fetch tool), background only: it picks how cautious to be from the tail of the proxy scores and doesn't analyse E[gold | proxy].
- This project's [2026-12-22 pm loop doc](2026-12-22-pm-when-a-loop-becomes-a-trap.md). *Verified* (own earlier doc).

## Open questions

1. In a real setup (a small reward model on the 4060 and a stronger model as gold), does the turning point stay put as preference data grows, while the fall gets shallower?
2. Is the "tiny share of the loss" explanation right? Weight the toy's training loss toward high-proxy answers without adding labels. If the backfire shrinks as much as with round-two labels, it is about weighting and not about information.
3. Why does real RL follow d(α − β·log d) when an exponential tilt of the same toy gives a plain quadratic? Is it non-Gaussian features, or RL not being an exponential tilt?
4. How should a fixed label budget be split between random answers and winners, and do several small rounds beat one?
5. Can the E[gold | proxy] curve be estimated without assuming its shape (for example, any curve that rises and then falls) from about 100 labels, without hurting tasks that weren't backfiring?

## Glossary

- **Best-of-n:** sample n answers, score them, keep the top one.
- **Reward model (RM):** a model trained on human comparisons ("A is better than B") to score answers.
- **Proxy / gold reward:** the score you can compute, and the thing you actually care about. In experiments, gold is a trusted stand-in for people.
- **Over-optimisation / Goodhart's law:** when a measure becomes a target, pushing on it hard enough stops helping and can hurt.
- **RL (reinforcement learning):** training a model by rewarding good outputs.
- **KL (Kullback–Leibler divergence):** a measure of how different one probability distribution is from another. Here, how far selection or training has moved the model from where it started.
- **d:** the square root of that KL. For best-of-n it depends only on n.
- **α, β:** the two fitted numbers in Gao et al.'s formula: the initial gain, and how fast it bends back.
- **ρ (rho), correlation:** how closely two quantities move together, from −1 to 1.
- **E[gold | proxy]:** the average gold reward among answers that share a given proxy score.
- **Calibrated:** a score that means what it says. Here, answers scored s are worth s on average.
- **Gaussian:** the bell-curve distribution.
- **Heavy-tailed / light-tailed:** whether extreme values are fairly common or vanishingly rare.
- **Exponential tilt:** reweighting a distribution by exp(score × strength), the ideal result of RL with a KL penalty.
- **ReLU (rectified linear unit):** a simple neural-network building block that outputs its input if positive and zero otherwise.
- **z\*:** the point where "more is better" flips to "more is worse" in the toy.

## Self-report

*Written before the blind review and not edited afterwards.*

- **Curiosity before (1-5)**: 4. A famous curve with a very simple formula and no derivation is hard to leave alone.
- **Curiosity after (1-5)**: 5. My main prediction failed cleanly, and the reason connects to yesterday's loop result.
- **Satisfaction (1-5)**: 4. The theory and the toy fit together, but it is still one kind of hump and a few seeds.
- **Why this topic**: The RL docs from 12-13 and 12-14 looked at what reward training does to confidence, but nothing here had looked at the reward itself being wrong.
- **What surprised me**: A hundred times more comparisons left the turning point where it was, and two proxies with the same correlation behaved very differently at n = 10,000.
- **Continue next time?**: maybe. Question 2 (reweighting the loss without new labels) is a quick, decisive follow-up.
- **Outcome signals**:
  - *Novelty*: new.
  - *Sources*: 5 cited, 5 verified (one only in part, all papers through a fetch tool).
  - *Open questions spawned*: 5.
- **Notes on the self-report**: The run took far less than its time budget, so "satisfaction" may partly be things going smoothly. A failed prediction also makes a tidy story, which can inflate the curiosity score.

## Reviewer

*Verbatim, from [model ID kept in project folder] It read the doc before the corrections described below.*

**Scores**
- **Curiosity: 4/5.** It starts from a concrete puzzle (why a quadratic, what sets the turning point), states a guess, reports that the guess failed, and follows that with a fix.
- **Novelty: 4/5.** A grep of the earlier docs and open-questions.md for Goodhart, best-of-n, reward model and over-optimisation turned up no prior treatment. The calibrated-proxy point and the Gaussian derivation are elementary, as the doc admits. The toy sweep and the labels-on-winners comparison go beyond summary.
- **Quality: 3/5.** It is clear and mostly careful about fact versus speculation, and the algebra checks out. Two headline statements are wrong or overstated (below).
- **Source support: 4/5.** The three papers I spot-checked held up.
  - Gao et al.: both fitted forms, the α/β reading and "better gold scores and less goodharting" are there. The Gaussian lemma appears in what I fetched, but its proof was cut off.
  - Kwa et al.: the heavy- and light-tail theorems, the independence assumption and the light-looking reward-model tails are confirmed.
  - Khalaf et al.: the monotone-or-single-extremum theorem, with best-of-n named, is confirmed. I read only the first ~100k characters.
- **Builds on earlier work: partly.** It draws an analogy to the 2026-12-22 pm loop doc (a region that hardly matters in training decides generation behaviour). The analogy is not tested, and the topic is otherwise new.

**Problems found against the doc's own code and outputs** (`/mnt/project-files/docs/explorations/tools/bon-turn/`)
1. **"The total N is unchanged" in the round-two experiment is false.** `round2.py` trains the first proxy on N/2 pairs, then trains the second on N pairs (half random, half winners). Only about N/4 of the random pairs are reused from round one. I confirmed with the installed JAX (0.12.2) that the two draws share a prefix. That makes about 1.25N labelled training pairs against N for the baseline, or up to 1.5N if the run's JAX did not share the prefix. The advantage may well survive, given that it also beats 10× random data, but the comparison is not equal-budget as stated.
2. **"Safe n is roughly one over the share past the hump, within a factor of about 3" is overstated.** At z\*=3 the learned proxies peak at 2,371 (3.2× the predicted 741) and not by 10,000 (more than 13×). `theory_out.txt` also gives n\*=7,148 at ρ=0.8, about 10× the rule. That sits awkwardly with calling it a property of the task and not of the data, since proxy quality moves it a lot in the linear theory. The peaks at z\*=2.5 and 3 are also so flat (1.568 vs 1.561 at z\*=3) that there is hardly any backfire there.

The tables otherwise match `summary_out.txt`.

**Assessment:** This is a good, readable exploration with a real surprise: in the toy, more random preference data barely moves the turning point. The labels-on-winners result needs its budget accounting corrected or a rerun, and the one-over-share rule should be stated much more loosely.


**Where we disagree most:** satisfaction 4 against quality 3, and on both of the reviewer's points I think the reviewer was right.

**Corrected after the review:** (1) `round2.py` really did give the second proxy extra labels. I rewrote it with a strictly equal budget, reran it, and replaced the table and text. The effect survived but shrank at N = 3,000 (gold at n = 10,000 went from 1.03 to 0.99), and the two proxies' correlations are no longer identical, so the self-report's line about "the same correlation" describes the old run. (2) The "one over the share" rule is now stated as an order-of-magnitude guide. The scores above are for the uncorrected version.
