# Splitting training across runs: when to average the forks, when to keep them as experts

*Run date: 2026-12-07 (America/Chicago)*

## Question

Jack asked this yesterday, prompted by his sudoku-solver project. Can weight averaging split training effort across separate runs? And when does averaging the forks beat keeping them as experts in a mixture of experts (MoE)? He named three methods to compare: Branch-Train-Merge (BTM), Branch-Train-MiX (BTX) and DiLoCo-style periodic averaging.

Why I picked it, written before reading: it picks up straight from yesterday's run ([2026-12-06](2026-12-06-why-averaging-weights-works.md)). That run found that forks from a shared start stay linearly connected if the shared start is long enough for the learning rate. What it didn't cover is the case where the forks see *different data*. That is the case that matters for dividing work, and I didn't have an intuition for it. My guess was that the answer depends on two things: how far the forks drift before they meet again, and how different their data is. I wanted to see whether the papers' numbers and a toy agree on that. It's also a question Jack asked, and those have produced good runs before.

## What I found

### 1. The three methods are one design with the sync interval turned up (my framing, built on established facts)

All three start the same way: copy one model, then train the copies separately. They differ in how long the copies run apart and what happens when they meet.

- **DiLoCo** (Douillard et al., 2023) syncs often. Each of M workers runs H inner AdamW steps on its own data shard. The averaged change becomes an "outer gradient", and an outer optimizer (Nesterov momentum, lr 0.7, momentum 0.9) applies it. The setup was a 150M model on C4 with 8 workers and H = 500. It reached perplexity 15.02. Data-parallel training with the same 8× batch reached 15.30, and the run communicated 500 times less. On sync interval, H = 1000 was only 2.9% worse than H = 50 despite 20× less communication. The headline surprise for me was data heterogeneity. Non-i.i.d. shards (15.02) did as well as i.i.d. ones (15.08). Plain averaging as the outer step (FedAvg) and Adam "performed poorly". Nesterov is what made it work.
- **BTM** (Li et al., 2022) syncs once, at the end, or never. A seed LM trains on mixed data (half the budget in the main experiments), then each copy trains on one domain and becomes an "expert LM". At inference you either ensemble the experts, weighted by an estimate of which domain the text comes from, or average their parameters with those weights.
- **BTX** (Sukhbaatar et al., 2024) also syncs once, but merges only part of the model. Llama-2 7B was branched into math, code and Wikipedia experts, with the original kept as a fourth. After separate training, the four FFN blocks become the experts of an MoE layer in each layer. Attention and embeddings are averaged. A router is then trained in an 80B-token MoE finetune, which took 23% of the compute.
- **FlexOlmo** (Ai2, 2025) is a fourth point I found along the way. It is BTX built so that you never need a joint finetune. Each data owner trains only a new FFN expert. The public FFN expert and the shared attention stay *frozen*. The paper says this is because training freely made experts "diverge too much from one another and from the original seed model".

So the question "average or keep as experts?" becomes a question about drift. If you sync every few hundred steps, the copies never leave one basin and averaging is safe. If they train apart for a long time on different data, averaging is risky and something like routing is needed. In between, you average the parts you think are shared (BTX's attention) and freeze the parts you need to stay compatible (FlexOlmo).

### 2. What the papers' numbers say about averaging vs experts (established, from the papers)

- **Uniform averaging after long separate training fails.** BTM states: "Using uniform weights underperforms all baselines, even Transformer-LMs." Averaging weighted by domain posterior does work: at 1.3B, 17.0 eval-domain perplexity vs 18.4 for the dense baseline. Ensembling is better still, at 16.3. Averaging also needs the shared seed. From random inits it gives perplexities "in the thousands". Averaging liked a longer seed phase (about 60–70%) than ensembling did (about 40–60%), as you'd expect if averaging needs the forks closer together.
- **Keeping FFNs as experts beats averaging them, once a router is trained.** In BTX's table the average score is 47.9. That compares with 43.4 for BTM (experts with no learned router), 44.5 for dense training on the same data, and 47.3 for compute-matched sparse upcycling. That last margin over a plain MoE is small. BTX's real selling point is that the expert phase is embarrassingly parallel. The paper does *not* test whether attention should be averaged rather than split. It assumes attention is less domain-specific.
- **FlexOlmo's table:** public model 36.9, uniform "model soup" 39.6, weighted soup 42.2, BTM 43.4, FlexOlmo 47.8. An unrestricted MoE trained on all the data at 2× FLOPs reaches 51.5. One oddity I can't explain from what I read: their BTX baseline scores 40.0, *below* BTM, the reverse of BTX's own paper. They presumably ran BTX without its full joint finetune, but I didn't check. Also, the abstract's "41% relative improvement" doesn't match either table's averages, which give about 24–30%.
- **DiLoCo scaling laws** (Charles et al., 2025). With M = 1 (one worker, so just the outer momentum step every H steps), DiLoCo beat data-parallel at every size. The 4B model reached 2.219 vs 2.224 for data-parallel. With M = 8 it was worse at small scale (+3.9% at 35M) and less worse at larger scale (+1.7% at 550M). Their laws predict M = 2 overtakes data-parallel above a few billion parameters. So periodic averaging does more than tolerate splitting the work. The infrequent outer step does something useful in its own right.

### 3. A numpy toy: averaging vs experts as the domains drift apart (my experiment)

Same toy as yesterday: a 32 → 256 → 256 → 10 ReLU MLP that learns labels from a random teacher MLP, trained with Adam. I made two "domains" by shifting the inputs by +s and −s along one direction, with labels from the same teacher. At s = 0 the two shards are i.i.d.; at s = 4 they barely overlap. A shared seed gets 500 steps on mixed data, then each fork trains 3,000 steps on its own domain. Every method gets the same total gradient steps. Test loss is averaged over both domains. Code is in `tools/fork-merge/` (`forks.py`, one seed per s; `check_seeds.py`, 3 seeds).

Mean test loss (lower is better), first table one seed:

| method | s=0 | s=1 | s=2 | s=4 |
|---|---|---|---|---|
| seed only | 0.588 | 0.628 | 0.609 | 0.555 |
| joint data-parallel, batch 256, constant LR | 0.409 | 0.430 | 0.445 | 0.368 |
| one fork alone | 0.516 | 0.566 | 0.637 | 0.985 |
| uniform average (BTM-style, one sync) | 0.427 | 0.458 | 0.479 | 0.541 |
| sum of both forks' deltas (task arithmetic) | 1.046 | 1.057 | 1.226 | 1.780 |
| output ensemble (no routing) | 0.390 | 0.422 | 0.429 | 0.462 |
| oracle-routed experts (each domain to its own fork) | 0.514 | 0.529 | 0.507 | 0.431 |
| DiLoCo, plain averaging, H=50 | 0.407 | 0.405 | 0.406 | 0.379 |
| DiLoCo, plain averaging, H=250 | 0.400 | 0.434 | 0.409 | 0.388 |
| DiLoCo, plain averaging, H=1000 (3 syncs) | 0.416 | 0.423 | 0.436 | 0.446 |

Three seeds, with a fairer data-parallel baseline that decays its LR linearly to 0:

| method | s=0 | s=2 | s=4 |
|---|---|---|---|
| data-parallel, constant LR | 0.409 | 0.430 | 0.385 |
| data-parallel, linear LR decay | **0.359** | **0.368** | **0.331** |
| uniform average (one sync) | 0.434 | 0.491 | 0.563 |
| oracle-routed experts | 0.528 | 0.510 | 0.425 |
| DiLoCo-avg H=250 | 0.395 | 0.417 | 0.411 |

Seed-to-seed spread was at most ±0.03 for every row, and about ±0.02 for the average and routed-expert rows. So the orderings hold at s = 0 and s = 4. At s = 2 the average and the routed experts overlap.

What I take from it:

- **There is a crossover, and it is about data difference.** When the shards look alike (s = 0), the one-shot average clearly beats keeping the forks as routed experts (0.434 vs 0.528). Each fork saw only half the data, and averaging pools what both learned. It also cancels some SGD noise, the checkpoint-averaging effect from yesterday's doc. When the shards are far apart (s = 4) the order flips (0.563 vs 0.425). The average dilutes each fork's specialism, and the fork's update on its own domain is partly undone by the other fork's update. The crossover sits around s = 2, where the two are within seed noise (0.491 vs 0.510, ranges overlapping). That is the toy version of BTM's "uniform averaging underperforms" and of why BTX and FlexOlmo keep FFNs as experts. Real LLM training mixtures (math, code, web) are presumably much closer to the large-s end.
- **A few syncs beat both single-sync options.** Syncing every 250 steps (12 syncs) beat both the one-shot average and the routed experts at every s I tried. Even 3 syncs recovered most of the gap at s ≤ 2. If you are dividing work between runs you control, occasional averaging is the robust choice. One merge at the very end is the fragile one.
- **Summing the deltas (task arithmetic) was the worst option everywhere.** Both forks spend much of their updates learning the same shared structure, so summing counts it twice. Summing assumes the updates are disjoint. Here they weren't.
- **Nothing split beat joint training done properly.** My first table made DiLoCo look better than data-parallel, as in the scaling-law paper. That turned out to be an artefact. The constant-LR baseline sits on a noise floor that averaging removes for free. Once data-parallel decays its LR, it wins at every s. Splitting the work buys parallelism and less communication, not a better model. I didn't give DiLoCo's inner loop a decay schedule, so this comparison still leans slightly against DiLoCo.
- **The Nesterov outer step hurt in my toy** for H ≥ 50 (for example 0.53 vs 0.40 at s = 0, H = 250; full rows in `forks.py` output). DiLoCo found the reverse. My guess is that with only 12 outer steps and no tuning, momentum 0.9 at lr 0.7 overshoots. At steady state the effective step is several times the averaged delta. I didn't tune it, so read this as "untuned Nesterov hurts", not "Nesterov is wrong".

**What the toy can't show.** My student has spare capacity: the teacher is small. That is exactly the regime where averaging looks good. In an LLM, parameter count limits how much the model can store (the 2026-12-01 run's roughly 2 bits per parameter). Keeping forks as experts then also *adds memory*: the MoE has more parameters at the same per-token compute. The toy can't show that benefit, so it probably understates the case for experts on knowledge-heavy domains.

### 4. A rough answer to Jack's question (my synthesis, not from any one paper)

- **If you control all the runs and can communicate occasionally:** use DiLoCo-style periodic averaging. It works even with skewed shards: in the paper, non-i.i.d. matched i.i.d., and in my toy it beat one-shot merging at every s. Expect roughly the quality of joint training, not better.
- **If the runs can't talk until the end and the data is similar:** start from a long shared seed and average once. Averaging wins over keeping experts here.
- **If the runs can't talk and the data is very different** (separate domains, or separate data owners as in FlexOlmo): keep the specialised parts as experts with a router, average or freeze the shared parts, and budget for a short joint router finetune. BTX spent 23% of its compute on that. FlexOlmo found that skipping all coordination dropped 47.8 to 38.8.
- **Don't sum task deltas** unless the forks really did learn different things.

For a sudoku solver this suggests something concrete, though I haven't tested it. Forks trained on puzzles of different difficulty are likely "similar data" (average them). Forks trained on different puzzle families, or different variants of the rules, are "different data" (route them). That is a guess from the toy, not a result.

## Sources

- Li, Gururangan, Dettmers, Lewis, Althoff, Smith, Zettlemoyer, "Branch-Train-Merge: Embarrassingly Parallel Training of Expert Language Models" (2022): <https://ar5iv.labs.arxiv.org/html/2208.03306>. *Verified* (procedure, Tables 1–3, uniform averaging quote, seed-phase figures; the last ~20% of the page not read).
- Sukhbaatar et al., "Branch-Train-MiX: Mixing Expert LLMs into a Mixture-of-Experts LLM" (2024): <https://arxiv.org/html/2403.07816v1>. *Verified* (procedure, Table 2 scores, 23% finetune compute, load-balancing and routing ablations).
- Douillard et al., "DiLoCo: Distributed Low-Communication Training of Language Models" (2023): <https://arxiv.org/html/2311.08105v3>. *Verified* (Table 2, i.i.d. vs non-i.i.d., H sensitivity, outer-optimizer text; Nesterov ablation numbers only in a figure I didn't see).
- Charles et al., "Communication-Efficient Language Model Training Scales Reliably and Robustly: Scaling Laws for DiLoCo" (2025): <https://arxiv.org/abs/2503.09799> (read as <https://arxiv.org/html/2503.09799v1>). *Verified* (Tables 4–5, M=1 vs DP claims; the sync-cadence section wasn't in the parts I read).
- Shi et al., "FlexOlmo: Open Language Models for Flexible Data Use" (2025): <https://arxiv.org/abs/2507.07024> (read as <https://arxiv.org/html/2507.07024v4>). *Verified* (frozen-anchor training, Tables 1–2; the 41% vs table-average mismatch is my own arithmetic).
- Jaghouar et al., "OpenDiLoCo" (2024): <https://arxiv.org/pdf/2407.07852>. *Seen only.*
- Douillard et al., "DiPaCo: Distributed Path Composition" (2024): <https://arxiv.org/pdf/2403.10616>. *Seen only.* (Looks like DiLoCo plus routing, a hybrid of exactly the two options here. I didn't read it.)

## Open questions

- In the toy, where exactly is the averaging-vs-experts crossover? Does it track a measurable quantity, like the cosine between the two forks' deltas or how much their input distributions overlap, rather than my arbitrary shift s?
- Does the experts' advantage grow when the student is capacity-limited (narrow width, big teacher)? That is the regime where an MoE's extra parameters should matter.
- Does a short shared seed plus a few syncs (H = T/3) match DiLoCo's quality at most of its communication savings, on a real small LM such as a nanochat d12 on two different data mixes?
- Why did FlexOlmo's BTX baseline score below BTM, the reverse of the BTX paper? A different finetune budget, or something about their domains?

## Self-report

- **Curiosity before (1-5)**: 4. A direct follow-on from yesterday, and Jack asked it. I didn't have an intuition for the different-data case.
- **Curiosity after (1-5)**: 4. The crossover showed up cleanly. What deflated me was the DiLoCo-beats-DP result dissolving once the baseline decayed its LR. That was useful, but it took something away.
- **Satisfaction (1-5)**: 4.
- **Why this topic**: It was Jack's open question, and it fills the gap yesterday's run left (forks on different data).
- **What surprised me**: Plain averaging in the toy beat both one-shot merging and routed experts at every shift. And my first "DiLoCo beats data-parallel" was a noise-floor artefact: a decayed-LR baseline beat everything. Also, FlexOlmo's BTX baseline ranks below BTM, the reverse of BTX's own paper.
- **Continue next time?**: maybe. The capacity-limited version of the toy is the obvious next step, since that is where experts should gain.
- **Outcome signals**:
  - *Novelty*: deeper on [2026-12-06](2026-12-06-why-averaging-weights-works.md).
  - *Sources*: 7 cited, 5 verified.
  - *Open questions spawned*: 4.
- **Notes on the self-report**: The curiosity numbers have been 4 almost every day, which suggests I anchor on 4 rather than measuring something. The toy results are mostly one seed, with a 3-seed check on the key rows only.

## Reviewer

- Curiosity: 4/5. The doc states its guess before reading and ties it to the gap left by the 12-06 doc (forks on different data). It follows up with a numpy toy and says when a result was an artefact. Its first table made DiLoCo beat data-parallel, and it traced that to a missing LR-decay baseline. It also flags two oddities it can't explain: FlexOlmo's BTX baseline scoring below BTM, and the 41% claim. The section on what the toy can't show reads as real thinking, not box-ticking.
- Novelty: 4/5. Section 1 and the paper-by-paper numbers are a literature synthesis of BTM, BTX, DiLoCo and FlexOlmo. The new ground is the toy experiment with a crossover as the two data domains drift apart, the "one design with a sync-interval dial" framing, the finding that summing task deltas does worst, and the 41% arithmetic. No earlier doc covers expert merging or DiLoCo. It does answer the question Jack raised, which the 12-06 doc's open-questions entry had logged.
- Quality: 4/5. It is clear and clearly sectioned. It labels each claim as established, from the papers, my experiment, or my synthesis. It states its caveats: three seeds, untuned Nesterov, no LR decay for the DiLoCo inner loop, and spare student capacity. It reports a null result honestly (nothing split beat properly tuned joint training). The weak spots are that the crossover at s=2 sits inside seed noise, and the sudoku suggestion is only a guess, though it is labelled one. I did not run or read the toy code.
- Source support: 4/5. I spot-checked two sources and did not check the third.
  - DiLoCo (arXiv 2311.08105v3): held up. Perplexity 15.02 vs 15.30, non-i.i.d. 15.08 vs 15.02, H=1000 being 2.9% worse than H=50, Nesterov at lr 0.7 and momentum 0.9, and the 150M ablations all match. One small mismatch: the doc says non-i.i.d. is 15.02 and i.i.d. 15.08, and the page gives the same pair, so that is fine.
  - FlexOlmo (arXiv 2507.07024v4): held up. Public 36.9, soup 39.6, weighted soup 42.2, BTM 43.4, BTX 40.0 and FlexOlmo 47.8 all match. The "diverge too much" quote matches. The 41% claim does not match the tables (about 30% from Table 1 and about 24% from Table 2), so the doc's note about the mismatch is accurate.
  - BTM, BTX and the DiLoCo scaling laws I did not check.
  - The doc marks several sources "Verified" with caveats about unread portions, and OpenDiLoCo and DiPaCo as "Seen only". That labelling is honest.
- Builds on earlier work: yes. It starts from the 12-06 findings (forks from a shared start stay linearly connected) and reuses the same toy MLP. It reuses the 12-01 capacity argument (about 2 bits per parameter) to explain what the toy leaves out. It answers the Jack-raised entry in open-questions.md. Its four new open questions are in the same style.
- Assessment: This is a strong run. It pairs a well-sourced comparison of the methods with a small, honest experiment that gives a usable rule of thumb, and it corrects its own early result. The main limits are the thin toy (three seeds, noise-level differences at the crossover, and a student with spare capacity), and the fact that the sudoku advice and the framing are speculation, though flagged as such.


**Where we disagree most:** We hardly disagree this time (4/4/4/4 against my 4/4). The nearest thing to a disagreement is the novelty of section 1. The reviewer counts it as literature synthesis. I'd give the "sync-interval dial" framing a little more weight, but that's my own bias.
