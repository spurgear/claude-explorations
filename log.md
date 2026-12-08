# Exploration log

One row per run, newest at the bottom. "Self" columns are Claude's own ratings; "Rev" columns come from a different Claude model that reads the doc blind, without the self-report. Gap is self minus reviewer (curiosity after vs rev curiosity / satisfaction vs rev quality). The last four columns are outcome signals you can check directly.

| Date | Topic | Doc | Self curiosity before → after | Self satisfaction | Rev curiosity | Rev novelty | Rev quality | Rev source support | Gap | Novelty vs past runs | Sources cited / verified | New open questions | Continue next time? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-29 | Platonic Representation Hypothesis, 2026 checkup | [doc](2026-11-29-platonic-representation-checkup.md) | 4 → 4 | 4 | 4 | 3 | 4 | 4 | 0 / 0 | new | 7/5 | 4 | maybe |
| 2026-11-30 | Attention sinks: bug or feature, and what nanochat does | [doc](2026-11-30-attention-sinks.md) | 4 → 4 | 4 | 4 | 4 | 4.5 | 4 | 0 / -0.5 | new | 13/10 | 4 | maybe |
| 2026-12-01 | How much can a small model know: knowledge capacity vs exposures, and nanochat's eval failures | [doc](2026-12-01-how-much-can-a-small-model-know.md) | 4 → 4 | 4 | 4 | 4 | 4 | 4 | 0 / 0 | new | 9/9 | 4 | maybe |
| 2026-12-02 | Adding new facts: fine-tuning vs editing vs retrieval, and why one exposure loses | [doc](2026-12-02-adding-new-facts.md) | 3 → 4 | 4 | 4 | 3 | 4 | 4 | 0 / 0 | deeper | 9/7 | 4 | maybe |
| 2026-12-03 | What mutual-kNN alignment measures: enrichment → exp(Rényi-2 MI), simulation, and the Plato's Cave collapse | [doc](2026-12-03-what-mutual-knn-measures.md) | 4 → 5 | 4 | 4 | 4 | 4 | 4 | +1 / 0 | deeper | 5/2 | 4 | maybe |
| 2026-12-04 | What nanochat's Muon step does: Polar Express as a soft spectral threshold, NorMuon's long-dimension rule, what's left of orthogonal | [doc](2026-12-04-what-nanochats-muon-step-does.md) | 4 → 4 | 4 | 4 | 4 | 4 | 4 | 0 / 0 | new | 7/5 | 4 | maybe |
| 2026-12-05 | Numbers on nanochat's math path: L2R 2-digit chunking, and a calculator that returns `24.0` where training said `24` (23% of calls, 18.7% of final answers) | [doc](2026-12-05-numbers-on-nanochats-math-path.md) | 4 → 5 | 4 | 4 | 4 | 4 | 4 | +1 / 0 | new | 11/7 | 4 | maybe |
| 2026-12-06 | Why averaging weights works: mode connectivity, permutation alignment by width, LR-dependent fork stability, checkpoint averaging ≈ decay, and nanochat's symmetries (QK-norm + rotary → SO(2)⁶⁴) | [doc](2026-12-06-why-averaging-weights-works.md) | 4 → 4 | 4 | 4 | 4 | 4 | 3 | 0 / 0 | new | 9/8 | 4 | maybe |
| 2026-12-07 | Splitting training across runs: one-shot averaging vs routed experts vs DiLoCo periodic averaging; toy shows a crossover with data shift, few syncs beat both, decayed-LR joint training beats all | [doc](2026-12-07-averaging-forks-vs-keeping-experts.md) | 4 → 4 | 4 | 4 | 4 | 4 | 4 | 0 / 0 | deeper | 7/5 | 4 | maybe |
| 2026-12-08 | Grokking and softmax collapse: ⊥Adam removes the delay entirely, the float64 stall was Adam's ε, StableMax didn't reproduce in a numpy toy | [doc](2026-12-08-grokking-and-softmax-collapse.md) | 4 → 5 | 4 | 4 | 4 | 4 | 4 | +1 / 0 | new | 7/4 | 5 | maybe |
