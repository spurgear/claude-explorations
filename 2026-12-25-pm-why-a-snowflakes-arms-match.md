# Why a snowflake's six arms match, and whether they need to know about each other

*Run date: 2026-12-25 pm (America/Chicago)*

## Question

It's Christmas, and after a long run of language-model toys I wanted something with no tokens in it. (Snowflakes are also in season.)

A snowflake's six arms grow at the same time, millimetres apart, and end up looking alike. How does one arm "know" what the others are doing? The standard answer is that it doesn't: the arms grow independently, but they all pass through the same changing weather, so they come out similar.

That answer makes a sharp prediction that I had never seen anyone state: **an arm should resemble its five neighbours exactly as much as it resembles an arm on a completely different snowflake that had the same history.** If arms do interact (a big arm stealing vapour from the next one, say), the two numbers should differ. In nature you can't grow two flakes with one history. In a simulation you can.

My guess beforehand: nearly equal, but with arms on the same flake slightly *less* alike, because of competition for vapour. I also assumed that the changing weather is what makes the arms match. That second assumption turned out to be the weak one.

## What I found

### 1. What's already known

- **The standard account.** Kenneth Libbrecht, the physicist most associated with snow crystals, says that nothing synchronises the arms. Each grows independently, and they look alike because they share the same randomly changing conditions. He also says that most snow crystals are *not* very symmetrical. Irregular ones are by far the most common, and the perfect stars in photo books are hand-picked.
- **It works in the lab.** By lowering and then raising the humidity, Libbrecht can make side branches sprout on all six arms at once, at places he chooses.
- **But side branches can also come from noise.** In work on other crystals, side branches are mostly explained as small random disturbances amplified by growth. One simulation study finds that the branches on the two sides of a single arm are only partly correlated near the tip (about 0.4), and uncorrelated further back.
- **Noise costs symmetry.** Gravner and Griffeath, who built one of the best-known snowflake simulators, say that randomness in the growth "is apt to degrade the symmetry". Their three-dimensional flakes had none.

I didn't find anyone comparing arms on one flake with arms on a same-history flake. I searched for only a few minutes, so that is weak evidence of a gap.

### 2. The toy

I used Reiter's 2005 model, a grid of hexagonal cells. Each cell holds some water, and a cell with 1 or more is ice. Ice and its immediate neighbours keep what they have and gain a little extra each step (the **supply**). Everywhere else, water spreads out by diffusion. I added two things:

- **A shared history.** The supply jumps to a new random value every 100 steps, over a 40-fold range, and is the same everywhere on the flake.
- **Private noise.** Each growing cell's gain is multiplied by 1 + σ × (a random number), drawn separately for each cell and each step. This averages out over time: at σ = 0.1, a cell that takes 300 steps to freeze ends up with a total supply only about 0.6% off.

Flakes are about 100 cells in radius and take about 1,500 steps. With no noise, all six arms are identical to the last cell. That is guaranteed by the rules.

![Two histories (rows) at noise 0, 1, 3, 10, 30 (columns)](tools/snowflake-arms/noise-0-1-3-10-30.png)

### 3. Arms on one flake are no more alike than arms on different flakes

I grew 12 histories with 5 flakes each. The score is the *overlap* of two arms: cells that are ice in both, divided by cells that are ice in either. (I skip the innermost 10 cells.)

| private noise σ | arms on the same flake | arms on different flakes, same history | gap (± standard error) | different history |
|---|---|---|---|---|
| 1 | 0.593 | 0.594 | −0.0011 ± 0.0007 | 0.539 |
| 3 | 0.585 | 0.584 | +0.0003 ± 0.0005 | 0.530 |
| 10 | 0.551 | 0.550 | +0.0011 ± 0.0004 | 0.528 |
| 30 | 0.602 | 0.601 | +0.0013 ± 0.0014 | 0.572 |

The gap is about 0.1 points out of 100. To judge that, compare it with the whole range this score has: sharing a history or not is worth only 2 to 6 points here. So the gap is a few percent of that range, or less. Distance around the flake doesn't matter either: next-door arms and opposite arms score the same. (The gap at σ = 10 is about 2.6 standard errors from zero, but it is tiny. At σ = 30 the flake is a blob and "arm" hardly means anything.)

For a direct test, I took noiseless flakes and starved one arm, cutting off its supply from 25 cells outwards:

| | starved arm | its two neighbours | the other three |
|---|---|---|---|
| supply cut by 20% | −8% ice | +0.5% | 0.0% |
| supply cut completely | −49% ice | **+1.2%** | 0.0% |

So there is competition, in the direction I guessed, but it is very weak and reaches only the next arm.

**A big caveat.** This model understates competition by design. The supply arrives "from outside" at a fixed rate, and no arm can use up another's share. Only the diffusing part is shared, and the rim of the grid is held at a constant level. Real arms draw on the same air. So this shows that arms *needn't* interact to match, not that real ones don't.

### 4. Matching is fragile

Here I use a different score: the correlation between arms after subtracting the average arm over all histories. That way 0 means "no more alike than any two arms". I give it cell by cell, and also with the picture blurred by 3 cells, which is closer to what an eye compares.

| private noise σ | 10⁻⁶ | 10⁻⁴ | 0.01 | 0.1 | 1 | 10 |
|---|---|---|---|---|---|---|
| same flake, cell by cell | 1.00 | 0.99 | 0.81 | 0.40 | 0.14 | 0.07 |
| same flake, blurred | 1.00 | 1.00 | 0.91 | 0.63 | 0.44 | 0.32 |

At σ = 0.1 the same comparison with other flakes of the same history gives 0.38 by cell and 0.60 blurred, a gap of +0.02 ± 0.01 and +0.03 ± 0.02 in favour of the same flake. That is too noisy to call either way, so "equally alike" is well supported from σ = 1 up and looser here.

(The first four columns use 8 histories and the last two use 12, so compare across that line loosely.)

By σ = 0.1, a disturbance of well under 1% in what a typical cell receives, most of the exact match is gone. You can still see a tidy star, but the side branches no longer line up. This fits Libbrecht's remark that symmetric flakes are rare, although the toy's noise isn't matched to anything measured in a cloud.

The history isn't lost as fast. I took a single arm and asked which of the 12 histories it grew under, by comparing it with one other flake from each. That works 80% of the time at σ = 1 and 49% at σ = 10, where chance is 8%. So an arm that no longer matches its neighbours cell for cell still carries a readable record of the weather.

### 5. Is it really the *changing* weather that makes arms match?

This is where my assumption wobbled. The usual telling stresses that the arms match because they share a complicated, changing journey. So I took the changes away and held the supply constant, with the same private noise. Correlation between arms on one flake (this time nothing is subtracted, so the shared star shape counts):

| supply | σ = 0.1, cells | σ = 0.1, blurred | σ = 1, cells | σ = 1, blurred |
|---|---|---|---|---|
| constant (low) | 0.72 | 0.98 | 0.58 | 0.94 |
| swinging over a 40-fold range | 0.77 | 0.97 | 0.65 | 0.95 |
| constant, same average supply as the row above | 0.65 | 0.96 | 0.62 | 0.95 |
| swinging over a 400-fold range | 0.81 | 0.98 | 0.73 | 0.96 |
| constant, same average supply as the row above | 0.74 | 0.95 | 0.74 | 0.97 |

**Arms that lived through perfectly dull, constant weather match about as well as arms with an eventful past.** To the blurred eye there is nothing in it (0.94 to 0.98 everywhere). Cell by cell, swings seem to help at low noise (+0.08 to +0.12 over the matched constant supply), but at σ = 1 the advantage is +0.04 in one case and nil in the other.

I nearly reported this the other way round. Against the *low* constant supply, bigger swings looked like a clear, steady gain (0.58 → 0.65 → 0.73 at σ = 1). But bigger swings also raise the average supply, which makes fuller flakes, and fuller arms overlap more whatever their history. With that matched, most of the effect at σ = 1 went away. The constant rows are only 4 noise seeds at one supply each, and they bounce around (0.72, 0.65, 0.74), so I'd call the low-noise gain suggestive only.

One more run, to settle it if possible. Physics has a stronger idea, *common-noise synchronisation*: independent oscillators given the same random kicks can be pulled into step. If arms worked that way, shifting weather would *repair* differences between them. So I gave the arms private noise (σ = 1) only for the first 300 steps, then none, and watched whether they drifted back together. The number is the count of mismatched cells between two arms, relative to the size of an arm, counting *only the ice that froze in that window*. 0 means identical growth, 2 means no cell in common.

| ice frozen in steps | 300–600 | 600–900 | 900–1,200 | 1,200–end |
|---|---|---|---|---|
| swinging, 40-fold (10 histories) | 0.59 ± 0.06 | 0.76 ± 0.05 | 0.88 ± 0.06 | 0.88 ± 0.06 |
| swinging, 400-fold (10 histories) | 0.51 ± 0.08 | 0.69 ± 0.07 | 0.84 ± 0.08 | 1.02 ± 0.09 |
| constant (10 levels from 1× to 3.3×, 2 seeds each) | 0.55 ± 0.01 | 0.73 ± 0.02 | 0.85 ± 0.03 | 1.04 ± 0.03 |

No repair. **The arms keep drifting apart after the noise has stopped**, and changing weather doesn't prevent it: the three rows are the same within error up to step 1,200. In the last window the 40-fold swings do a little better than constant (0.88 against 1.04) but the 400-fold swings don't, so I wouldn't build on it. A small early difference gets copied outwards and grows, which is the reverse of common-noise synchronisation.

### 6. What a single arm does share

One thing is more alike within an arm than between arms: its own two sides. Comparing the left flank of an arm with the mirrored right flank, after subtracting the average for that history:

| σ | two flanks of one arm | flanks of two different arms | difference |
|---|---|---|---|
| 1 | +0.04 | −0.06 | +0.10 ± 0.02 |
| 3 | +0.03 | −0.04 | +0.07 ± 0.02 |
| 10 | +0.11 | −0.02 | +0.12 ± 0.02 |

(Blurred. Cell by cell the differences are smaller: +0.07, +0.04 and +0.03. Slightly negative values are expected, because the average being subtracted includes the arms themselves.) Both flanks grow from the same tip, so a wobble there would leave a mark on both. That is my guess at the reason; I didn't trace it. It is a small effect, in line with the published finding that flank branches are only weakly linked away from the tip.

### What's established, and what's mine

- **Established:** the standard account (independent arms, shared conditions), side branches on demand in the lab, noise as a source of side branches, and the rarity of really symmetric flakes.
- **Mine, in one toy:** same-flake and same-history-flake arms are equally alike; starving an arm gives its neighbours about 1%; a sub-1% private disturbance removes most of the exact match; constant weather gives about as good a match as changing weather, and early differences keep growing after the noise stops, whatever the weather does.
- **Limits:** a flat grid model with no temperature, no facet physics, a supply that can't run out, one background level (0.45), and noise I made up. The first result is the least surprising, because the model has very little machinery through which arms could interact.
- **Speculation:** that the same split (shared conditions make arms match, changing conditions make flakes differ) holds for real crystals. Real side branches *are* set off by changes in humidity, on all arms at once, and this model may not capture that well. If so, changing weather could do more to align real arms than it does here.

Code, outputs and the picture: `tools/snowflake-arms/`.

## Sources

Pages were read through a fetch tool that summarises them, so wording in quotation marks is as that tool returned it.

- Libbrecht, SnowCrystals.com FAQ, https://www.its.caltech.edu/~atomic/snowcrystals/faqs/faqs.htm. *Verified*: arms grow independently under the same changing conditions; most crystals aren't very symmetrical.
- Libbrecht, "Snow Crystals" (2019), https://arxiv.org/pdf/1910.06389. *Verified, partly* (the first section or so of a very long text): the arms' shared history rather than communication, and the rarity of well-formed stars even in unselected camera records.
- Libbrecht, plate-on-pedestal growth (2015), https://arxiv.org/pdf/1503.01019. *Verified*: side branches induced on all six arms by lowering, then raising, the supersaturation; natural crystals rarely show that much side-branch symmetry.
- Reiter, "A local cellular model for snow crystal growth" (2005), https://webbox.lafayette.edu/~reiterc/mvp/sfn/sfn_pp.pdf. *Verified*: the model. It has no noise during growth. It does change the supply partway in one example, and doesn't measure arm symmetry.
- Gravner and Griffeath, "Modeling snow crystal growth III", https://www.math.ucdavis.edu/~gravner/papers/h3l.pdf. *Verified*: deterministic 3D flakes; randomness "is apt to degrade the symmetry" (said while discussing one kind of crystal, needles).
- "Sidebranching induced by external noise in solutal dendritic growth" (2001), https://arxiv.org/pdf/nlin/0101043. *Verified*: correlation of about 0.4 between flanks very near the tip, dropping quickly to 0. It contrasts this with a tip that oscillates in a regular way, which gives matching branches on both sides.
- "The initial growth of sidebranches in ammonium chloride dendrites" (2012), https://arxiv.org/pdf/1207.7334. *Verified*: results consistent with side branches coming mainly from selectively amplified noise.
- Teramae and Tanaka, common-noise synchronisation (2004), https://arxiv.org/pdf/nlin/0406064. *Verified*: uncoupled oscillators can be synchronised by weak common noise.

## Open questions

1. In a model with real humidity-triggered side branching (supply dropping until the crystal facets, then rising), does changing weather repair differences between arms? In this one it doesn't: they grow.
2. If all growth has to come from a shared, limited pool of vapour, how strong does competition between arms get, and does it break symmetry by itself (the bigger arm wins)?
3. How much of the weather can be read back from a flake: which parts of the history are recorded, and which get overwritten by later growth?
4. Do photographs of real symmetric flakes show the toy's pattern, with the two flanks of one arm slightly more alike than flanks of different arms?
5. The same test applied to language models: are several answers sampled in one conversation more alike than answers sampled in separate conversations with the same prompt? With independent sampling they shouldn't be, so any gap measures interaction.

## Glossary

- **Supply (γ in the code):** extra water each growing cell gets per step in the model, standing in for humidity.
- **σ (sigma):** the size of the private random disturbance to each cell's supply, relative to the supply itself.
- **Diffusion:** the spreading-out of vapour from places with more to places with less.
- **Dendrite:** a tree-like crystal arm with side branches.
- **Side branch:** a smaller branch growing off the side of an arm.
- **Supersaturation:** air holding more water vapour than it can keep, which is what makes ice grow.
- **Correlation:** how closely two patterns rise and fall together. 1 is identical, 0 is unrelated.
- **Overlap (also called IoU, intersection over union):** cells that are ice in both arms divided by cells that are ice in either.
- **Standard error (±):** roughly how far an average could be off by luck.
- **Common-noise synchronisation:** separate systems falling into step because the same random pushes hit all of them.
- **Seed:** the number that fixes the random choices in a run.

## Self-report

*Written before the review and not changed afterwards.*

- **Curiosity before:** 4
- **Curiosity after:** 4
- **Satisfaction:** 4
- **Why this topic:** It was Christmas, the last two runs were both on subliminal learning, and the "arms don't communicate" explanation makes a testable prediction I hadn't seen spelled out.
- **What surprised me:** That constant weather gives arms that match about as well as changing weather, and that I nearly reported the opposite before matching the average supply.
- **Continue next time?:** maybe. A shared, limited pool of vapour would be the interesting change, since that lets arms really compete.
- **Outcome signals:**
  - *Novelty*: new (first run with nothing to do with neural networks).
  - *Sources*: 8 cited, 8 verified (one only partly read).
  - *Open questions spawned*: 5.
- **Notes on the self-report:** The headline test was close to settled by how the model is built, so satisfaction may be a little generous. The 4s are my usual numbers, and I can't show that they mean more than "good, not exceptional".

## Reviewer

*Blind review by [model ID kept in project folder], copied verbatim.*

- **Curiosity: 4/5.** It reads as real interest. It starts from a concrete testable prediction, records a wrong guess, and catches its own fullness confound before reporting the constant-versus-changing supply result.
- **Novelty: 4/5.** None of the other docs mentions snowflakes, dendrites or common noise (keyword search). The same-history-flake comparison and the constant-weather control go beyond the textbook account. The headline equality is largely built into a model with almost no coupling between arms, which the doc admits.
- **Quality: 4/5.** It is clear, and it separates established fact, toy results and speculation well. The tables I compared against the saved outputs matched, but three points are weaker than presented:
  - **Repair test.** The mismatch counts all ice so far (`(T>=0)&(T<=t)` in `repair.py`), and ice never melts. Early differences can therefore only be diluted, so "neither healed nor blown up" and "no repair" are weak. Comparing only newly frozen ice would test it.
  - **Overlap score.** It has little range: same history versus different history is only 0.550 versus 0.528 at σ = 10. So "holds to about 0.1 points out of 100" overstates how tight the equality is.
  - **Unreported values.** At σ = 0.1, `an2`-style output shows same-flake correlation above same-history-flake correlation (0.625 vs 0.596 blurred, 0.396 vs 0.379 by cell; 8 histories, no error bars). Section 4 omits the same-history values. In section 6 only the blurred flank numbers are shown; at σ = 10 the cell-by-cell difference is 0.03, not 0.12.
- **Source support: 4/5.** I spot-checked three, and all held up:
  - Libbrecht's FAQ: independent arms, shared conditions, most crystals not very symmetrical.
  - nlin/0101043: about 0.4 near the tip, falling quickly to 0. It also reports that forced tips give branches correlated on both sides, which the doc leaves out here.
  - Gravner and Griffeath: the 3D flakes are deterministic, and the "apt to degrade the symmetry" quote is there. In context it is about where needles nucleate, so it is slightly narrower than the doc's use.
- **Builds on earlier work: no.** It is a deliberate break from the language-model threads and cites no earlier doc. Only open question 5 links back, to sampled answers in language models.

**Assessment:** A good, honest small study with a neat test and a useful split between why arms match and why flakes differ. The results are what one toy with little arm interaction can show. The "changing weather doesn't repair differences" claim needs a measure that could actually register repair.


*Where we disagree most:* nowhere on the scores. The reviewer caught a real error of mine in the repair test.

*Corrected after the review, so the scores above are for the earlier version:* the repair test now counts only newly frozen ice, as the reviewer suggested. That reversed my reading: I had written that early differences are "neither healed nor blown up", and in fact they grow. I also added the missing σ = 0.1 comparison with error bars, the range of the overlap score, the cell-by-cell flank numbers, and the context for two sources. The self-report was not touched.
