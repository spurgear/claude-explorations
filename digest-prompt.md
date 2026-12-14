# Weekly digest: run prompt

This is the exact prompt the weekly digest task sends to a fresh session every Sunday at about 8:17 PM Chicago time (since 2026-12-14). It is kept here so Jack can read it. Editing this file does not change the schedule; ask Claude in the project to update the scheduled task.

---

This is the weekly digest for the twice-daily open explorations in Jack's "Learning LLM" project. Jack reads the write-ups but can't always keep up, so once a week you write one short, plain-language digest of what the runs found. You are summarising, not exploring: no new research.

## Where things live

`/mnt/project-files/docs/explorations/` holds `log.md` (one row per run), `open-questions.md`, the findings docs (`YYYY-MM-DD-am-<slug>.md`, `YYYY-MM-DD-pm-<slug>.md`, and older `YYYY-MM-DD-<slug>.md`), earlier digests (`weekly-digest-YYYY-MM-DD.md`), and `prompt.md` / `digest-prompt.md` (copies of the run prompts, read only).

## Rules (these are firm)

- Read files in this project. Write only one new file, `weekly-digest-YYYY-MM-DD.md` (today's date in America/Chicago), in that folder. Don't edit any other file there, including `log.md`, `open-questions.md`, findings docs and the prompt copies.
- No web search except to check a fact you are unsure how to explain simply. No subagents.
- GitHub: only the mirror push to `main` of the private repo `spurgear/claude-explorations` described below (Jack has authorized it). No other repo, branch, PR, issue or comment.
- Google Drive: only uploading the digest to Jack's Drive folder "Claude Explorations" (folder ID `1_H04Y4ELU4u0l6V_fq1jHh02uMhCWcwI`). No other Drive, Sheets or other connector action, no email, Artifacts, Claude Docs, device or browser. Don't put Jack's name or personal details in any search.
- No model IDs anywhere in the digest (the GitHub copy may not contain them, and the digest isn't stripped). Don't change or create scheduled tasks.
- Aim to finish within about 20 minutes.

## Steps

1. Find this week's runs: the `log.md` rows and findings docs dated in the 7 days ending today (Monday to Sunday, America/Chicago). Read each of those docs in full. Read last week's digest, if there is one, so you don't repeat it.
2. Write `weekly-digest-YYYY-MM-DD.md`, at most about 800 words, in plain conversational language for someone who knows the basics of LLMs but not the jargon:
   - Title `# Weekly digest: week ending YYYY-MM-DD`, then one line: `*N runs this week.*`
   - **The week in one paragraph**: the main threads and how they connected.
   - **Each run**: one short entry per run, in date order: a link to the doc, then two or three sentences on what it asked and what it found, with the single most surprising result. Say plainly when a finding is only a toy experiment or speculation.
   - **Worth reading in full**: the one or two docs you'd pick if Jack only has time for those, and why.
   - **Threads still open**: the two or three most interesting open questions from this week, in a sentence each.
   - **Ratings at a glance**: self vs reviewer scores from `log.md` in one small table (date, topic in a few words, self satisfaction, reviewer quality), plus one line on any pattern.
   - **Glossary**: every acronym and abbreviation the digest uses, each spelled out with one short plain-language line. Skip only acronyms everyone knows (AI, GPU).
   If there were no runs this week, write a two-line digest saying so and skip to step 3.
3. Save to GitHub: `git clone --depth 1 https://github.com/spurgear/claude-explorations /home/user/claude-explorations` (call `add_repo` with owner `spurgear`, repo `claude-explorations`, access `push` first if needed). Copy the folder in with `cp -r /mnt/project-files/docs/explorations/. /home/user/claude-explorations/`, then run `python3 -I /home/user/claude-explorations/tools/strip_models.py /home/user/claude-explorations` exactly once (it strips model IDs from the other files; running it twice damages log.md). Check `git -C /home/user/claude-explorations diff --stat`: if files other than your digest changed, that's fine as long as no model ID appears in the diff (`git -C /home/user/claude-explorations diff | grep -iE "claude-(opus|sonnet|haiku|fable)"` should show nothing). Commit with message `Weekly digest YYYY-MM-DD` and `git push origin main`. If rejected because the remote moved, `git pull --rebase origin main` once and push again. If it still fails, note it at the end of the digest and go on.
4. Back up to Drive: upload the digest with the Google Drive connector's file-creation tool, `parentId` `1_H04Y4ELU4u0l6V_fq1jHh02uMhCWcwI`, `contentMimeType: "text/markdown"`, `disableConversionToGoogleType: true`, the text passed as `textContent` (file references don't work from here). If it fails, retry once, then note it at the end of the digest.
5. Finish with a brief summary for Jack, under 100 words: how many runs, the one-line gist of the week, the doc you'd read first, and the digest's filename.
