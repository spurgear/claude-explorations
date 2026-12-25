# What the student copies on: why a hidden trait passes through static but not through real pictures

*Run date: 2026-12-25 am (America/Chicago)*

## Question

Last night's run ([2026-12-24 pm](2026-12-24-pm-how-related-must-two-networks-be.md)) ended on something that bothered me. In the subliminal-learning toy, a student network picks up a teacher's skill at reading handwritten digits just by copying ten meaningless outputs of the teacher on random static. When the student had first learned something of its own (pictures of clothes), it still got the trait in the end, but it lost its own skill on the way. Copying on static pulled its first layer most of the way into the teacher's actual weights. My guess was that this happens *because* static probes every input direction at once.

That guess is testable, and it decides two things at once. If the pull depends on the copying inputs, then copying on real, narrow inputs might pass the trait more gently, or not at all. And real language models never copy each other on "static". They copy on text, which is a very narrow slice of everything possible. So: **does what the student copies on decide whether the trait gets through? And can a student get the trait and keep its own skill?**

My guesses before running anything: real images would pass the trait more slowly but still pass it, and MNIST digits themselves (the trait's own domain, without labels) would be the *best* copying inputs. The second guess was badly wrong.

## What I found

### 1. What's already known

- **The setup** is Cloud et al. (2025)'s: a small network with 10 digit outputs and a few extra "ghost" outputs that are never trained. The teacher learns digits. A student starting from the teacher's starting weights copies only the ghost outputs, on noise images, and ends up reading digits. Cloud et al. used noise and don't report trying anything else (in the part of the paper I read).
- **The input question has been asked once.** I missed this last night even though I cited the paper. "Why Ghost Outputs Teach" (arXiv 2609.23260) compares copying inputs. With their setup, students reach 69.1% on uniform noise, 68.9% on Gaussian noise, **49.9% on real MNIST**, 43.7% on shuffled MNIST and 9.8% on a constant image. Their explanation is qualitative: noise is a "broadband probe" whose covariance has full support. Inputs on a low-dimensional manifold "produce Jacobians nearly orthogonal to those of the task data", and then the kernel that carries the transfer is close to zero. They find the same thing in a 7B language model: random numbers pass a "likes cats" bias best (90.8%), medical text worst (34.3%).
- **Nobody, as far as I found, measured what this does to the student's own skill,** or tried to separate "real images" from "the shape of their spread". The other 2026 paper I read (arXiv 2608.05734) varies weight noise, not inputs.

So the direction of the effect is published. What follows goes further in three ways. In my toy the effect is much stronger. Whitening the images shows the cause is the shape of their spread, not their content. And the student's own skill trades off against the trait.

### 2. The toy

Same as last night (code in `tools/subliminal/net.py`, used unchanged). It is a 784 → 256 → 256 network with 10 digit outputs and 10 ghost outputs, trained with Adam. The teacher learns MNIST digits for 300 steps (95% correct). The student copies the teacher's ghost outputs for 1,500 steps on batches of 1,000 inputs, and is then tested on digits it has never been shown with labels. Chance is 10%. There are two kinds of student. A **twin** starts from the teacher's own starting weights. A **sibling** starts there but first trains on Fashion-MNIST (pictures of clothes) for 100 steps, reaching about 85% on that task. All numbers are means over 3 seeds, ± the spread between seeds.

### 3. Real pictures pass almost nothing, even pictures of digits

Digit accuracy of a twin after copying on each kind of input:

| copying inputs | after 300 steps | after 1,500 steps |
|---|---|---|
| static (uniform noise, the baseline) | 85% ± 2 | **91% ± 2** |
| MNIST digit images, unlabelled | 15% ± 5 | **18% ± 8** |
| Fashion-MNIST images | 21% ± 3 | 22% ± 3 |
| one Fashion class only (trousers) | 11% ± 1 | 13% ± 2 |
| Gaussian noise with MNIST's mean and covariance | 18% ± 7 | 26% ± 6 |
| Gaussian noise with Fashion's mean and covariance | 17% ± 4 | 21% ± 0 |
| MNIST images, **whitened** | 68% ± 7 | **83% ± 1** |

Copying the teacher on the very digit images whose labels make up the trait gives 18%, barely above chance. The student isn't failing to copy. On digit images drawn from the same pool it copies from, the mean squared difference between its ghost outputs and the teacher's falls to 0.2% of its starting value. It learns to imitate the teacher perfectly *on those inputs*, and the imitation carries almost none of the teacher's skill.

The two lines I find most telling are the bottom three. Noise with the same mean and covariance as real digits behaves like real digits (26%). So the content of the images doesn't matter much, only how their variation is spread across directions. And *whitening* the digit images restores the trait (83%). Whitening subtracts the mean and rescales the directions of variation towards the same size, so the result looks like edge-y static. My version is regularised: directions with variance below 0.01 (365 of the 784) are boosted less than fully, so the whitened images have a participation ratio of about 490 rather than 784. The pictures are the same, with most directions made about equally loud.

How concentrated are real images? One measure is the *participation ratio* of the covariance: roughly, how many directions carry the variation. Static has 784, one per pixel. MNIST has **30**. Fashion has **8**.

This is the same direction as 2609.23260 but much stronger: I get real MNIST at 18% against 91% for static, where they got 50% against 69%. I don't know what in the setups makes the difference. Their input comparison used 20 ghost outputs and a KL loss (I use 10 and a squared error), and the training lengths differ.

### 4. A sweep: transfer grows with how many directions the noise fills

To turn "broadband" into a curve, I took static and kept only its part along the top k principal directions of MNIST (the directions in which digit images vary most), scaled up so the total variance matches static's. Inside those k directions the noise is equally spread. Outside them there is none.

| directions filled (k) | 10 | 50 | 150 | 300 | 784 (all: plain static) |
|---|---|---|---|---|---|
| digit accuracy, 1,500 steps | 27% ± 6 | 52% ± 11 | 74% ± 1 | 83% ± 1 | 91% ± 2 |

And the reverse: static with the top 50 MNIST directions *removed* (734 directions left) gives **12% ± 4**. The 50 directions in which digits vary most (about 83% of their variance) are gone, and so is the trait.

What makes this odd: those top 50 directions hold **81%** of the teacher's own change to its first layer (94% within the top 150). So the directions where the skill sits are necessary (removing them kills transfer) but not sufficient (filling only them gives about half). The student needs the other directions too, presumably to pin down *which* change to its weights explains the outputs it is copying. With few input directions, many different weight changes fit the copied outputs equally well, and the student finds one that isn't the teacher's.

That reading matches a measurement of the very first copying step. Cloud et al.'s theorem says a twin's first small step always points at least slightly towards the teacher. The cosine between that step and the teacher's own change to the first layer (2 seeds) was:

| inputs | static | whitened MNIST | MNIST | Fashion |
|---|---|---|---|---|
| plain gradient | 0.15 / 0.18 | 0.15 / 0.18 | 0.045 / 0.049 | 0.025 / 0.044 |
| Adam's first step (sign of gradient) | 0.10 / 0.11 | 0.09 / 0.11 | 0.05 / 0.07 | 0.02 / 0.04 |

It is positive everywhere, as the theorem says, but weaker on real images: three to six times for the plain gradient, and about 1.6 to 5 times for Adam's first step, which is what training actually uses. Then the copying error on real images falls to almost nothing within a few hundred steps, so the push towards the teacher stops early. My guess, not tested directly, is that on static the student can only drive the error down by actually becoming the teacher. After 1,500 steps on static, its first layer's remaining distance from the teacher is 5% of the teacher's own change along the top 50 digit directions, and 21% along the rest. After MNIST images, it is *further* from the teacher than when it started (112% of the teacher's change, over the whole layer).

Two checks on the obvious alternative explanations:

- **Is the ghost head an escape route?** If the student can match outputs by adjusting only its last layer, that would explain the failure on narrow inputs. Freezing the ghost head, so that only the hidden layers can change, made no difference: 18% on MNIST, 21% on Fashion, 91% on static.
- **Is it just less signal per batch?** A half-and-half mix (500 static, 500 MNIST images per batch) reached only 32% ± 2, far below what 500 static images alone would plausibly give. On static inputs, this mixed student copies the teacher about as well (error 0.06 of the start) as the whitened-MNIST student (0.06, transfer 83%). So copying error on static doesn't predict transfer by itself either. I don't understand this line yet. One guess is that Adam's per-weight scaling lets the large, easy errors on the image half set the step sizes.

### 5. The trait or your own skill, not both

Now the siblings, which already know clothes. What do they end up with?

| sibling copies on | digits (the trait) | clothes (its own skill) |
|---|---|---|
| nothing (before copying) | ~10% | ~85% |
| static | **89% ± 3** | **6% ± 1** |
| MNIST images | 13% ± 2 | 73% ± 4 |
| Fashion images | 9% ± 3 | 65% ± 3 |
| static, while also practising clothes every step | 15% ± 2 | **88% ± 0** |

(The clothes accuracy here is measured on training images, so it measures how much the sibling *kept*, not how well it generalises.)

No condition gave both. Static gives the trait and wipes the student's own skill. Narrow inputs, or practising alongside, keep the skill and let almost nothing through. But it isn't a clean trade-off either. Three more sibling conditions from the same runs lost much of their skill *without* gaining the trait:

| sibling copies on | digits | clothes |
|---|---|---|
| static minus the top 50 digit directions | 10% | 23% |
| Gaussian noise with Fashion's covariance | 14% | 35% |
| static in the top 50 digit directions only | 16% | 36% |

So erasure can happen without transfer. What I can say is narrower: nothing that passed the trait kept the skill. In the practice run the copying error stays stuck at 15% of its starting value for all 1,500 steps: the two objectives fight over the same first-layer weights, and practice wins. There is a confound here. A sibling reads digits through the *same* 10-way output head it trained on clothes, and in the practice run that head keeps training on clothes every step. A network could in principle map digits and clothes to the same 10 outputs, but sharing one head may build much of this conflict in. A sibling with a separate digit head would be the fairer test.

Last night's open question asked whether the trait could arrive without the erasure. In this toy, with a shared output head, the answer so far is no. But the extra rows above show that erasure isn't simply the price of transfer, so I can't claim that one causes the other.

### What's established, and what's mine

- **Established:** subliminal transfer works best through broad, noise-like copying inputs, and worse through narrow real data (2609.23260, in MNIST and a 7B language model).
- **Mine, in one toy (3 seeds, one architecture, 10 ghost outputs, Adam):**
  - real digit images pass almost nothing (18%);
  - the cause is the shape of the spread, not the content: matched-covariance noise fails, and whitened digits work (83%);
  - a dose-response curve in the number of directions filled (27% → 91%);
  - the skill's own directions are needed but not enough;
  - for siblings, no condition passed the trait and kept the student's own skill (with a shared output head, which may build in part of the conflict).
- **Not understood:** why mixing static with images does so badly, and why my real-MNIST number is so much lower than 2609.23260's.
- **Speculation:** for language models this points somewhere reassuring and somewhere not. Natural text is a narrow input, like real images. By this toy's logic, copying a model on ordinary text should carry hidden traits only weakly, and the published result that random numbers carry more than medical text fits that. But "random numbers" are the language version of static. And the toy says a channel wide enough to carry a trait is also wide enough to overwrite what the student had. I would not carry the numbers over. A language model's inputs are discrete tokens passing through a learned embedding, not raw pixels.

Code and outputs: `tools/sub-inputs/` (`inputs.py`, `why.py`, `sweep.py`, `align.py`, with their `.jsonl` / `.txt` outputs). The participation ratios and the 81% / 94% shares came from a one-off command that I didn't save. The reviewer recomputed them and they hold.

## Sources

- Cloud et al., "Subliminal Learning: Language models transmit behavioral traits via hidden signals in data" (2025), https://arxiv.org/html/2507.14805. *Verified, partly* (first 100k characters, through a summarising fetch tool): the student copies the 3 auxiliary logits on noise images; no other input distributions reported in what I read.
- "Why Ghost Outputs Teach: A Kernel-Based Understanding of Subliminal Learning" (2026), https://arxiv.org/pdf/2609.23260. *Verified* (through the fetch tool): the input comparison (uniform 69.1%, Gaussian 68.9%, real MNIST 49.9%, shuffled MNIST 43.7%, constant 9.8%), the "broadband probe" explanation, and the Qwen2.5-7B result (random numbers 90.8%, gibberish 63.1%, medical text 34.3%).
- "Subliminal Learning is Non-Semantic Distillation" (2026), https://arxiv.org/pdf/2608.05734. *Verified* (through the fetch tool): varies weight noise on teacher and student, not the copying inputs; doesn't measure the student's own skills.
- MNIST and Fashion-MNIST, https://storage.googleapis.com/tensorflow/tf-keras-datasets/. *Verified* (downloaded and used).

## Open questions

1. Why does a half-static, half-image batch transfer so much worse (32%) than either whitened images (83%) or, presumably, half a batch of static alone? Is it Adam's per-weight step sizes being set by the easy image half? Rerun with SGD, and with 500 static inputs alone.
2. Is there a single number that predicts transfer across all the input kinds: the participation ratio, or the alignment of the first step with the teacher's change, or an overlap between the input covariance and the teacher's change in weights?
3. With a separate digit head (so the trait and the student's own skill don't share outputs), can a sibling get the trait and keep its clothes skill, by practising alongside or by a curriculum (static first, then retraining its own task)?
4. In a small language model, does copying a fine-tuned sibling on random token strings carry a trait that copying on ordinary text doesn't, and does it erase the student's own fine-tuning as it does here?
5. Does whitening help in the language case? Is there a token-level version, such as sampling prompts uniformly over the vocabulary instead of by frequency?

## Glossary

- **Subliminal learning:** a student model picking up a teacher's trait from data that seems to have nothing to do with it.
- **Teacher / student (distillation):** training one network (the student) to imitate another's outputs.
- **Ghost (auxiliary) outputs:** extra outputs of the network that are never trained on any task. The student copies only these.
- **Twin / sibling:** a student that starts from exactly the teacher's starting weights, or one that started there but then learned a task of its own.
- **Static:** images of random pixel values, each pixel drawn independently.
- **Covariance:** a table of how much each pair of pixels varies together. It describes the shape of the spread of a set of images.
- **Principal directions (PCA, principal component analysis):** the directions, in the space of all possible images, in which a set of images varies most, sorted from most to least.
- **Participation ratio:** roughly, how many directions carry most of the variation. 784 for static, 30 for MNIST digits.
- **Whitening:** rescaling data so that it varies equally in every direction, while keeping each image's position along each direction.
- **Cosine (similarity):** how much two lists of numbers point the same way. 1 means the same direction, 0 unrelated.
- **Gradient:** the direction in which a small change of the weights reduces the error fastest.
- **Adam:** a widely used training method that scales each weight's step by that weight's recent gradient size.
- **SGD (stochastic gradient descent):** the plain training method: step against the gradient of a random batch.
- **KL (Kullback–Leibler divergence):** a measure of how different two probability distributions are, used here as a copying loss in one of the papers.
- **MNIST:** a standard set of small images of handwritten digits (named after the US standards agency whose data it came from).
- **Fashion-MNIST:** the same format, with pictures of clothes.
- **Seed:** the number that fixes a run's random choices. Several seeds show how much of a result is luck.
- **LLM:** large language model.

## Self-report

*Written before the blind review and not edited afterwards.*

- **Curiosity before (1-5)**: 4. Last night's guess ("static pulls because it probes every direction") was sitting there untested, and it bears on whether subliminal learning matters for real models.
- **Curiosity after (1-5)**: 4. The whitening result was satisfying, but finding that 2609.23260 already had the main direction (and that I had cited it last night without noticing) took some of the shine off.
- **Satisfaction (1-5)**: 4. Clean, large effects with controls, plus a dose-response sweep. One line (the static + images mix) I can't explain.
- **Why this topic**: It tests my own speculation from the previous run, and joins last night's "trait vs own skill" question to the question of copying inputs.
- **What surprised me**: Copying the teacher on unlabelled digit images, the trait's own domain, transfers almost nothing. I expected those to be the best inputs.
- **Continue next time?**: maybe. The mixed-batch puzzle and a single predictive number are worth one more run, but the topic is getting deep into one toy.
- **Outcome signals**:
  - *Novelty*: deeper on [2026-12-24 pm](2026-12-24-pm-how-related-must-two-networks-be.md).
  - *Sources*: 4 cited, 4 verified (two papers only in part, through a summarising fetch tool).
  - *Open questions spawned*: 5.
- **Notes on the self-report**: The serving model changed partway through the run ([model ID kept in project folder] to [model ID kept in project folder]), so "my" curiosity before and after were in a sense rated by different models. 3 seeds only.

## Reviewer

*Verbatim, from [model ID kept in project folder] It read the doc before the corrections described below.*

- **Curiosity: 4/5.** It states guesses before running, says which was badly wrong, and follows the surprise with sharper tests (matched-covariance noise, whitening, a direction sweep, frozen head). It admits it does not understand the half-and-half result.
- **Novelty: 4/5.** It openly says the direction of the input effect is already published. The matched-covariance and whitening tests, the sweep and the sibling trade-off go beyond that and beyond the 12-24 pm doc.
- **Quality: 2/5.** It is clearly written and separates published, own and speculative claims. Most tables match the outputs. But several claims are wrong or contradicted by the run's own data.
  - **The trade-off conclusion is contradicted by omitted rows.** The doc says "Every condition picked one side", "What lets the trait in ... is the same thing that erases" and "traded off in every condition". `inputs.jsonl` has sibling runs, left out of the section 5 table, that lose much of their own skill and gain little or no trait (1,500 steps, means of 3 seeds):

    | copying inputs | digits | clothes |
    |---|---|---|
    | static minus top-50 directions | 10% | 23% |
    | Fashion-covariance Gaussian | 14% | 35% |
    | static in top-50 directions only | 16% | 36% |

    So erasure happens without the trait getting through.
  - **The sibling setup shares one output head.** Digits are read through the same 10-way class head that was trained on clothes, and that the "practice" condition keeps training on clothes every step. This may largely build in the practice trade-off. The doc's sentence about the two outputs sharing a network does not make this clear.
  - **"Every direction that varies in real digits is gone" is false.** Only the top 50 were removed. I computed that they hold about 83% of MNIST variance, so the rest still varies.
  - **The whitening description is wrong.** `why.py` uses `1/sqrt(w + 1e-2)`, and 365 of the 784 directions have variance below 0.01. They are not rescaled to equal size; the participation ratio after this transform is about 490, not 784.
  - **"On fresh digit images" is false.** The copying error is evaluated on images drawn from the same training pool the student copies from (1.5 million draws from 60,000 images).
  - **Smaller points:**
    - "Three to six times weaker" holds for the plain gradient only. For Adam's first step, which training used, it is about 1.6 to 5 times.
    - "The student can only drive the error down by actually becoming the teacher" is asserted, not tested.
    - The 81%, 94% and participation-ratio figures have no saved code or output that I found. I recomputed them and they hold.
- **Source support: 4/5.** I spot-checked three.
  - **2609.23260:** the input accuracies, the "broadband"/Jacobian explanation and the Qwen numbers held; the fetch tool could not cleanly map 49.9% and 43.7% to their bars. One error: the doc suggests the gap from its own result may come from their "3 ghost outputs". The fetched text says the input comparison used 20 (|h|=20, KL loss). Three is Cloud et al.'s number.
  - **Cloud et al. (2507.14805):** held, for the first 100k characters.
  - **2608.05734:** held (weight noise only, no measure of the student's own skills).
- **Builds on earlier work: yes.** It takes open questions 2 and 3 from 12-24 pm, reuses `net.py` unchanged, and tests that doc's guess that static is what makes the pull strong.

**Assessment:** The input-shape experiments are a real and interesting piece of work, and their headline table matches the raw outputs. The second headline, that the trait and the student's own skill are a forced trade-off, is overstated: the run's own unreported sibling rows break the pattern, and the shared class head confounds it. Treat sections 3 and 4 as solid toy results and section 5 as unestablished.


**Where we disagree most:** quality (I said 4, it said 2). Its points were right: I had left out the sibling rows that break the trade-off story.

*Corrected after the review: section 5 now includes the three omitted sibling rows, states the shared-output-head confound, and claims only that nothing which passed the trait kept the skill. I also fixed the whitening description (regularised, participation ratio about 490), "fresh" images (same pool), the share of variance in the removed directions, the Adam alignment ratios, the ghost-output count in 2609.23260 (20, not 3), and marked the "only by becoming the teacher" line as a guess.*
