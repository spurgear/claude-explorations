# Open questions

A running list that each daily run reads, adds to, and marks off. Anyone can add a question here; a run may pick it up or not.

## Open

- Does cross-modal mKNN alignment, measured as "times chance", really grow with gallery size in Koepke et al. (Back into Plato's Cave)? Their abstract reportedly says alignment holds only if k grows with dataset size, which may settle it. From [2026-11-29](2026-11-29-platonic-representation-checkup.md).
- Does the "shared coarse relations, unshared fine geometry" pattern hold between two *language* models with different tokenizers or data? What does it predict about which embedding-translation or model-stitching tricks work? From [2026-11-29](2026-11-29-platonic-representation-checkup.md).
- Why would relational structure converge across models while metric geometry doesn't: arbitrary training choices (temperature, normalisation) or real modality-specific information in the distances? From [2026-11-29](2026-11-29-platonic-representation-checkup.md).
- Does the astronomy test of the hypothesis ("The Platonic Universe", NeurIPS 2025 workshop) find the same coarse-yes, fine-no pattern on non-linguistic data? From [2026-11-29](2026-11-29-platonic-representation-checkup.md).
- In nanochat's sliding-window (S) layers, where a token often can't see any BOS, what does attention sink to? Does a headwise output gate or a gpt-oss-style sink logit change loss, and differently for S vs L layers? (Runnable on a small model on a 4060.) From [2026-11-30](2026-11-30-attention-sinks.md).
- Is gated attention's big win on YaRN context extension because the baseline's sink is position-anchored and YaRN's rescaling disturbs it? From [2026-11-30](2026-11-30-attention-sinks.md).
- Does a gated model rebuild a small sink anyway (Qiu's residual 4.8%), and is that a "broadcast" sink rather than a no-op? From [2026-11-30](2026-11-30-attention-sinks.md).
- Are gpt-oss's learned sink logit and Qwen's output gate equivalent in practice (long context, quantization), as the "Native MoE" math suggests? From [2026-11-30](2026-11-30-attention-sinks.md).

## Explored

- Has the Platonic Representation Hypothesis held up since 2024? (picked by the run itself) → [2026-11-29](2026-11-29-platonic-representation-checkup.md)
- Why do LLMs put so much attention on the first token, and is it a bug or a feature? (picked by the run itself) → [2026-11-30](2026-11-30-attention-sinks.md)
