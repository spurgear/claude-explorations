"""Remove model signatures from the repo copy of the explorations.

The project folder keeps the full signatures. Files pushed to GitHub may not
carry model identifiers, so this strips them from a repo checkout:
- in findings docs, the " · Explorer: ..." part of the signature line;
- the reviewer's "Reviewer model:" line and its model name in the review intro;
- any exact model ID left in a findings doc;
- in log.md, the Explorer model and Reviewer model columns.
Model aliases in prompt.md (`model: "sonnet"`) are tool settings and stay.
Usage: python3 strip_models.py <repo dir>
"""
import pathlib, re, sys

repo = pathlib.Path(sys.argv[1])
for f in repo.glob("[0-9][0-9][0-9][0-9]-*.md"):
    s = f.read_text()
    s2 = re.sub(r" · Explorer:[^\n]*?\*$", "*", s, flags=re.M)
    # the reviewer's own "Reviewer model: <ID>" line
    s2 = re.sub(r"^.*Reviewer model:.*\n?", "", s2, flags=re.M)
    # model family named in the reviewer section's intro line
    s2 = re.sub(r"(Blind review by a separate model) \((?:Claude )?(?:Opus|Sonnet|Haiku|Fable)[^)]*\)", r"\1", s2)
    # any exact model ID left anywhere in a findings doc
    s2 = re.sub(r"\bclaude-(?:opus|sonnet|haiku|fable)-[0-9][\w.\[\]-]*", "[model ID kept in project folder]", s2)
    if s2 != s:
        f.write_text(s2)

log = repo / "log.md"
if log.exists():
    out = []
    for line in log.read_text().splitlines():
        if line.startswith("|"):
            cells = line.split("|")
            # cells[0] is empty, cells[1] date, cells[2] explorer, cells[3] reviewer
            if len(cells) > 4 and (cells[2].strip() == "Explorer model" or cells[1].strip().startswith("2") or set(cells[2].strip()) <= {"-"}):
                del cells[2:4]
                line = "|".join(cells)
        out.append(line)
    log.write_text("\n".join(out) + "\n")
