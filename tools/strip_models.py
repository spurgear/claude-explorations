"""Remove model signatures from the repo copy of the explorations.

The project folder keeps the full signatures. Files pushed to GitHub may not
carry model identifiers, so this strips them from a repo checkout:
- in findings docs, the " · Explorer: ..." part of the signature line;
- in log.md, the Explorer model and Reviewer model columns.
Usage: python3 strip_models.py <repo dir>
"""
import pathlib, re, sys

repo = pathlib.Path(sys.argv[1])
for f in repo.glob("[0-9][0-9][0-9][0-9]-*.md"):
    s = f.read_text()
    s2 = re.sub(r" · Explorer:[^\n]*?\*$", "*", s, flags=re.M)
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
