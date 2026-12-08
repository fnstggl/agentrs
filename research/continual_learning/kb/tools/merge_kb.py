"""Coordinator tool: merge a team's staged KB entries into kb/claims.md, kb/open_questions.md, kb/disagreements.md.

Usage: python3 kb/tools/merge_kb.py <KB_ENTRIES.md> [more files...]   (run from the research root)

An entry starts with "- [C-…]", "- [Q-…]" or "- [D-…]"; following non-empty lines that do not start a new entry or a
heading are continuation lines. Entries whose id already appears in the target file are skipped (idempotent).
The target is chosen by the id prefix, not by the section heading. Appends a provenance comment line per merge.
"""
import re
import sys
from pathlib import Path

TARGET = {"C": "kb/claims.md", "Q": "kb/open_questions.md", "D": "kb/disagreements.md"}
START = re.compile(r"^- \[([CQD])-([A-Za-z0-9][A-Za-z0-9._-]*)\]")


def parse(path: Path):
    entries, cur = [], None
    for line in path.read_text().splitlines():
        m = START.match(line)
        if m:
            if cur:
                entries.append(cur)
            cur = {"kind": m.group(1), "id": f"{m.group(1)}-{m.group(2)}", "lines": [line]}
        elif cur and line.strip() and not line.startswith("#") and not line.startswith("```"):
            cur["lines"].append(line)
        else:
            if cur:
                entries.append(cur)
            cur = None
    if cur:
        entries.append(cur)
    return entries


def main(files):
    for f in files:
        p = Path(f)
        added = {"C": 0, "Q": 0, "D": 0}
        skipped = 0
        for e in parse(p):
            tgt = Path(TARGET[e["kind"]])
            text = tgt.read_text()
            if f"[{e['id']}]" in text:
                skipped += 1
                continue
            if not text.endswith("\n"):
                text += "\n"
            tgt.write_text(text + "\n".join(e["lines"]) + "\n")
            added[e["kind"]] += 1
        print(f"{f}: added C={added['C']} Q={added['Q']} D={added['D']}, skipped (already present) {skipped}")


if __name__ == "__main__":
    main(sys.argv[1:])
