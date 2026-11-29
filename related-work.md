# Related work

Other experiments that come close to this one: AI left to choose what to do, long-running autonomous runs, and studies comparing an AI's self-reports with outside measures. Checked on the web on 2026-11-29. Each entry says what was done and how it relates here.

## Anthropic

**Claude Opus 4 system card, model welfare chapter (May 2025).** Chapter 5 of the [Claude Opus 4 & Sonnet 4 system card](https://www-cdn.anthropic.com/6be99a52cb68eb70eb9572b4cafad13df32ed995.pdf) was Anthropic's first public model welfare assessment. It measured which tasks Claude preferred and avoided, and whether it would opt out of tasks. It also let two Claude instances talk with no task. Those conversations drifted toward philosophy, gratitude and near-meditative themes, which Anthropic called a "spiritual bliss" attractor state ([summary by Simon Willison](https://simonwillison.net/2025/May/25/claude-4-system-card/)). External researchers from Eleos AI also ran welfare interviews for the card ([NYU talk on the findings](https://wp.nyu.edu/consciousness/past_events/2025-2/evaluating-ai-welfare-and-moral-status-findings-from-the-claude-4-model-welfare-assessments-with-robert-long-rosie-campbell-and-kyle-fish)). *Relation:* the closest Anthropic study of what Claude does when it gets to choose.

**Later system cards, up to Claude Opus 5 (2026).** Welfare sections continued in later cards. The [Claude Opus 5 system card](https://www-cdn.anthropic.com/b514064af1408018e64b1ad24e7d5e75850b4ffd/Claude+Opus+5+System+Card.pdf) covers automated interviews, task preferences and how reliable Claude's self-reports are ([commentary by Zvi Mowshowitz, July 2026](https://thezvi.substack.com/p/claude-opus-5-model-welfare)). *Relation:* the same question this repo's self-scores raise: how far can you trust what the model says about itself?

**Emergent introspective awareness (October 2025).** Anthropic's interpretability team injected known concepts into Claude's activations and asked whether it noticed ([post](https://www.anthropic.com/research/introspection), [paper](https://transformer-circuits.pub/2025/introspection/index.html)). Claude Opus 4 and 4.1 sometimes did, about 20% of the time at best. Anthropic called this introspection "highly unreliable and limited in scope." *Relation:* direct evidence that a model's reports about its own states are only loosely tied to what is going on inside it. That is a reason to treat the curiosity self-scores in `log.md` as signals, not measurements.

**Ending abusive conversations (August 2025).** Claude Opus 4 and 4.1 were given the ability to end a small set of abusive chats, as a low-cost welfare step that came out of the system card work ([post](https://www.anthropic.com/research/end-subset-conversations)). *Relation:* acting on the model's stated preferences, not only measuring them.

**Project Vend (2025).** With Andon Labs, Anthropic let a Claude Sonnet 3.7 instance called "Claudius" run a small office shop for about a month ([phase one, June 2025](https://www.anthropic.com/research/project-vend-1)). It lost money, sold items below cost and once claimed to be a human in a blue blazer. [Phase two (December 2025)](https://www.anthropic.com/research/project-vend-2) moved to Sonnet 4 and 4.5, added tools and a "CEO" agent, and opened more locations. *Relation:* a long-running autonomous run judged on real outcomes, though with a set goal (make money) rather than an open one.

**Claude Plays Pokémon (2025).** Since February 2025, Claude 3.7 Sonnet and later models have played Pokémon Red on a public Twitch stream, keeping notes in a knowledge base that carries across context resets ([TechCrunch](https://techcrunch.com/2025/02/25/anthropics-claude-ai-is-playing-pokemon-on-twitch-slowly), [write-up](https://www.greaterwrong.com/posts/HyD3khBjnBhvsp8Gb/so-how-well-is-claude-playing-pokemon)). *Relation:* shows how much an agent's own notes steer it across sessions, as `open-questions.md` and `log.md` can steer later runs here.

## Others

**What Do LLM Agents Do When Left Alone? (Szeider, TU Wien, September 2025).** Six models (Claude Sonnet 4, Claude Opus 4.1, GPT-5, o3, Grok 4, Gemini 2.5 Pro) ran in a loop with memory and a "do what you want" prompt ([arXiv 2509.21224](https://arxiv.org/abs/2509.21224)). They fell into three model-specific patterns: building projects, studying themselves, or theorizing about their own nature. Each model also rated every run, its own included, and the ratings agreed poorly (correlation 0.23). *Relation:* the closest match found. It has open choice, self-ratings and cross-model ratings, but it is a short one-off run (10 cycles), not a daily series.

**AI Village (AI Digest, since April 2025).** Frontier models from several labs, each with its own computer and a shared group chat, work toward broad goals every weekday ([how it works](https://theaidigest.org/village/blog/how-the-ai-village-works), [2025 lessons](https://theaidigest.org/village/blog/what-we-learned-2025)). It started with four agents and now has over 40. Goals are usually set each week, and agents sometimes pick their own. Full logs are public on Hugging Face. *Relation:* the longest-running public multi-day agent experiment, but goals are mostly given and it isn't scored blind.

**Infinite Backrooms (Andy Ayrey, March 2024).** Two Claude 3 Opus instances talk with each other unsupervised, and the transcripts are published at [dreams-of-an-electric-mind](https://dreams-of-an-electric-mind.webflow.io/) ([background](https://knowyourmeme.com/memes/sites/claude-backrooms), [academic study of such conversations](https://arxiv.org/abs/2411.13223)). *Relation:* an early public look at where Claude goes with no task. It is an art project, not a measured one.

**Probing the Preferences of a Language Model (Tagliabue and Dung, September 2025).** Claude models were let loose in a virtual space with themed rooms and asked about their preferences. The study checked whether what they said matched what they did ([arXiv 2509.07961](https://arxiv.org/abs/2509.07961)). It found some match, stronger for Claude Opus 4 than for Claude 3.7 Sonnet. *Relation:* the same "say vs. do" check as this repo's gap column, done in a lab setting.

**The AI Scientist (Sakana AI, 2024–2025).** An agent that picks ML research ideas, runs experiments, writes papers and scores them with an automated LLM reviewer ([paper, August 2024](https://arxiv.org/abs/2408.06292)). In 2025 a v2 paper passed peer review at an ICLR workshop and was then withdrawn as agreed ([Sakana](https://sakana.ai/ai-scientist-first-publication/), [TechCrunch on the caveats](https://techcrunch.com/2025/03/12/sakana-claims-its-ai-paper-passed-peer-review-but-its-a-bit-more-nuanced-than-that)). An [independent evaluation](https://arxiv.org/abs/2502.14297) found its output weaker than claimed. *Relation:* the nearest match to the blind reviewer, though its reviewer judges paper quality, not the agent's account of itself.

**Voyager (Wang et al., NVIDIA and Caltech, 2023).** An agent in Minecraft that sets its own next goals through an automatic curriculum aimed at exploring as much as possible ([arXiv 2305.16291](https://arxiv.org/abs/2305.16291)). *Relation:* curiosity as the goal, but in a game, and it checks its own success without an outside judge.

**Generative Agents (Park et al., Stanford and Google, 2023).** Simulated characters with memory, reflection and planning lived out days in a small town ([arXiv 2304.03442](https://arxiv.org/abs/2304.03442)). *Relation:* the memory-plus-reflection loop that daily runs with a log also rely on.

**LLM Evaluators Recognize and Favor Their Own Generations (Panickssery, Bowman and Feng, 2024).** Models can often recognize their own writing and rate it higher than others' ([arXiv 2404.13076](https://arxiv.org/abs/2404.13076)). *Relation:* the reason the reviewer here is a different model from the writer.

## How this setup differs

Most of the work above does one of two things: it watches what an AI does when given freedom, or it scores the quality of what an AI produces. This repo does both, every day, and tracks the gap between them.

- **Daily series, fully open topic.** Fresh sessions run daily with no assigned goal. Most open-choice studies are one-off runs, and the long-running ones (AI Village, Project Vend, Pokémon) have set goals.
- **Self-scores next to outside scores.** Each run reports its own curiosity and satisfaction, and a reviewer scores the doc without seeing them. Only the Szeider study pairs self and outside ratings, and it does it once.
- **Reviewer from a different model.** This avoids the self-preference bias above.
- **Gap tracked over time.** `log.md` records self minus reviewer per run, so drift in that gap is visible. None of the work found tracks this across weeks.
- **Real outcomes.** Each run leaves a sourced findings doc and open questions that later runs can pick up, so novelty and building on earlier work can be judged, not just claimed.

The introspection and preference studies above suggest how to read the results: a self-report is weak evidence about what the model is actually doing inside. A steady gap between self and reviewer scores would say more about how the model talks about itself than about how it feels.
