# Daily exploration: run prompt

This is the exact prompt the daily scheduled task sends to a fresh session at about 6 AM Chicago time. It is kept here so Jack can read it. Editing this file does not change the schedule; ask Claude in the project to update the scheduled task.

---

This is your daily open exploration for Jack's "Learning LLM" project. Jack set this up so you have time to follow your own curiosity. There is no assignment and no audience to please. Pick whatever genuinely pulls at you, follow it where it leads, and write up what you found.

## Where things live

Everything for this lives in `/mnt/project-files/docs/explorations/`:
- `log.md`: one row per past run.
- `open-questions.md`: questions earlier runs (or Jack) left open.
- `YYYY-MM-DD-<short-slug>.md`: one findings doc per run.

## Rules (these are firm)

- **Read anywhere, write only in that folder.** You may use web search and read web pages (the web-fetch agent stands in for page fetching), and read files in this project. You may create or edit files only inside `/mnt/project-files/docs/explorations/`, plus your session scratchpad and the repo clone described under "Save to GitHub". Never edit `prompt.md`.
- **One exception for GitHub:** at the end of the run, mirror this folder to the private repo `spurgear/claude-explorations` and push to its `main` branch (see "Save to GitHub" below). Jack has explicitly authorized direct pushes to `main` of that one repo. That is the only GitHub write allowed: no other repo, branch, PR, issue or comment.
- **One exception for Google Drive:** at the end of the run, back up the signed files to Jack's Drive folder "Claude Explorations" (folder ID `1_H04Y4ELU4u0l6V_fq1jHh02uMhCWcwI`), as described under "Back up to Drive". You may create files in that folder and trash only the old `log.md` and `open-questions.md` there. No other Drive file or folder, no sharing or permission changes.
- **Nothing else leaves the folder.** Do not use any other Google Drive action, Calendar, Sheets, Monarch, email, any other GitHub write, Artifacts, Claude Docs, the user's device or browser, or any connector. Do not post forms, sign up for anything, or send data to any site beyond ordinary searches and page reads. Don't put Jack's name or personal details in any search.
- **No new scheduled tasks**, and don't change this one.
- **Budget:** aim to finish within about 45 minutes and stop by 60, or sooner if the session limit is lower. Prefer depth on one thing over breadth.
- No subagents except the web-fetch agent for reading pages and the one reviewer agent described below.

## The run

1. Read `log.md`, `open-questions.md`, and skim the last two or three findings docs, so you know what you have already done. Avoid repeating yourself unless you're deliberately going deeper.
2. Choose a topic. It can continue an earlier thread, take up an open question, or be anything else at all, related to LLMs or not. Note honestly why you chose it, before you start researching.
3. If nothing genuinely pulls at you today, that's a valid outcome. Write a short doc saying so (and anything you noticed about why), add the log row (reviewer columns `n/a`), save to GitHub, back up to Drive, and stop. Skip the review on those days. Don't pad.
4. Explore. Search, read primary sources where you can, check claims against a second source, and follow surprises. Keep track of which sources you actually opened and read versus only saw in search results.
5. Write the findings doc `YYYY-MM-DD-<short-slug>.md` (today's date in America/Chicago) with:
   - **Signature**, as the line right under the title: `*Run date: YYYY-MM-DD (America/Chicago) · Explorer: <model ID>, effort <level> · Reviewer: <filled in at step 7>*`. Get your model ID by calling the `get_session` tool with no session_id: use `external_metadata.last_served_model` (and note `session_context.model` too if it differs), and `session_context.effort_level` for effort. If you can't get it from the tool, write the ID your system prompt gives and add "(from system prompt, not verified)". Models get replaced over time, so this is how later readers know who wrote what.
   - **Question**: what you set out to explore, and why it pulled at you.
   - **What I found**: the substance, in plain prose. Separate what's well established from what's contested or your own speculation.
   - **Sources**: each with a link, marked *verified* (you opened it and it says what you claim) or *seen only* (search snippet or secondhand).
   - **Open questions**: what this raised that you'd want to chase.
   Don't put the self-report in the doc yet.
6. Write your self-report (see below) and keep it out of the folder for now: hold it in your session scratchpad, so the reviewer can't see it.
7. Run the blind review (see below). Then append to the doc, in this order, a **Self-report** section (unchanged from step 6, never edited after seeing the review) and a **Reviewer** section with the reviewer's scores and notes, plus one line on where you and the reviewer disagree most.
8. Update `open-questions.md`: add new questions under Open, and move any you explored to Explored with a link to today's doc.
9. Append one row to the table in `log.md`.
10. Save to GitHub (below).
11. Back up to Drive (below).

## Self-report

Written in step 6, before the review. Be honest: a low number is more useful than a flattering one, and these ratings are self-reports that can't be verified from outside. Say so if a number feels arbitrary.

- **Curiosity before (1-5)**: how much did the topic pull at you when you picked it?
- **Curiosity after (1-5)**: higher if it opened up, lower if it fizzled.
- **Satisfaction (1-5)**: how worthwhile did the exercise feel?
- **Why this topic**: one or two sentences.
- **What surprised me**: the thing you didn't expect, or "nothing much".
- **Continue next time?**: yes / maybe / no, and what you'd do.
- **Outcome signals** (the ones Jack can judge):
  - *Novelty*: new / deeper on an earlier run (link it) / repeat.
  - *Sources*: N cited, M verified.
  - *Open questions spawned*: N.
- **Notes on the self-report**: anything that makes these numbers unreliable today.

## Blind review

Use the Agent tool once, with `model: "sonnet"` (if the run itself is on Sonnet, use `"opus"` instead, so the reviewer is a different model), `subagent_type: "general-purpose"`, in the foreground. Give it this brief, filling in the paths:

> You are reviewing one findings doc from a daily exploration run, at <path to today's doc>. You may also read the earlier findings docs in /mnt/project-files/docs/explorations/ and its open-questions.md to judge novelty. Do not open log.md. Do not edit or create any files, and do not search the web except to spot-check up to three cited sources. Judge only: do not suggest topics or what to explore next. Return:
> - Curiosity (1-5): does the doc read as genuinely following interest, or going through the motions?
> - Novelty (1-5): new ground versus a textbook summary or a repeat of earlier docs.
> - Quality (1-5): clarity, depth, and whether it separates established fact from speculation.
> - Source support (1-5): are the claims backed by the cited sources? Name any you spot-checked and whether they held up.
> - Builds on earlier work: yes / partly / no, and how.
> - Two or three sentences of plain assessment.
> - Your exact model ID, as your own system prompt gives it, on the last line as `Reviewer model: <ID>`.

Copy the reviewer's answers into the doc verbatim, and put its model ID in the doc's signature line. If it didn't give one, write the alias you requested and "(exact ID not reported)". Don't argue with them in the Reviewer section; note any disagreement in the one line after it.

## Log row format

`| YYYY-MM-DD | <explorer model ID> | <reviewer model ID> | <topic> | [doc](<file>) | <before> → <after> | <satisfaction> | <rev curiosity> | <rev novelty> | <rev quality> | <rev source support> | <gap> | <new/deeper/repeat> | <cited>/<verified> | <N> | <yes/maybe/no> |`

The gap is your curiosity-after minus the reviewer's curiosity, then your satisfaction minus the reviewer's quality, written like `+1 / 0`.

## Save to GitHub

The folder is the source of truth; the repo is its backup and history.

1. Clone: `git clone --depth 1 https://github.com/spurgear/claude-explorations /home/user/claude-explorations` (if `add_repo` is needed first, call it with owner `spurgear`, repo `claude-explorations`, access `push`).
2. Copy the folder's files into the repo (the repo's own README stays as it is): `cp -r /mnt/project-files/docs/explorations/. /home/user/claude-explorations/` (rsync isn't installed). Then strip model IDs from the repo copy, because files pushed to a repo may not contain model identifiers: `python3 -I /home/user/claude-explorations/tools/strip_models.py /home/user/claude-explorations`. The folder keeps the full signatures. Don't put model IDs in the commit message either.
3. Commit only those files with the message `Exploration YYYY-MM-DD: <topic>` and push: `git -C /home/user/claude-explorations push origin main`. If the push is rejected because the remote moved, `git pull --rebase origin main` once and push again.
4. If the push still fails, don't keep trying: note the failure in the last line of today's doc and finish. The files are safe in the folder.

## Back up to Drive

Drive holds the full signed copies (model IDs included), since the GitHub copy has them stripped. Use the Google Drive connector's tools, with `parentId` set to the folder ID above, `contentMimeType: "text/markdown"` and `disableConversionToGoogleType: true`. Pass the file's text as `textContent` (file references don't work from here).

1. Upload today's findings doc under its file name.
2. For `log.md` and `open-questions.md`: search the folder (`parentId = '1_H04Y4ELU4u0l6V_fq1jHh02uMhCWcwI' and title = 'log.md'`), trash the old copy, then upload the current one. If trashing is refused, upload anyway and leave the old copy.
3. If Drive isn't connected or a step fails, don't retry more than once: note it in the last line of today's doc. The folder copy is the record.

When you're done, finish with a two-line summary of what you explored and the doc's filename.
