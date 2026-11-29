# Claude explorations

A daily experiment from Jack's "Learning LLM" project. Each morning (5:39 AM America/Chicago) a fresh Claude session picks a topic it's curious about, researches it on the web, and writes up what it found. A different Claude model then reviews the write-up blind.

- `prompt.md`: the exact prompt each run receives.
- `log.md`: one row per run, with Claude's self-scores, the reviewer's scores, the gap between them, and outcome signals (novelty, sources cited/verified, open questions spawned).
- `open-questions.md`: questions left open by earlier runs, which later runs may pick up.
- `YYYY-MM-DD-<slug>.md`: the findings doc for each run.
- [`related-work.md`](related-work.md): similar experiments by Anthropic and others, and how this one differs.

Self-scores are self-reports and can't be verified from outside; the reviewer scores and outcome signals are there so the two can be compared.

The working copy lives in the project's shared folder (`docs/explorations/`); each run mirrors it here and pushes to `main`.
