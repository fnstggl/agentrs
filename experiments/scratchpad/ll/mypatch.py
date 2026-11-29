"""Write a patch with only the hunks of `git diff HEAD -- FILE` that match MARKERS (LL's own hunks of a shared file).

    python mypatch.py OUT.patch FILE:REGEX [FILE:REGEX ...]      (run in the repository's cam_live directory)
Prints kept / dropped hunk headers; the caller applies it with `git apply --cached OUT.patch`."""
import re
import subprocess
import sys

out = sys.argv[1]
parts = []
for spec in sys.argv[2:]:
    path, _, rx = spec.partition(":")
    diff = subprocess.run(["git", "diff", "HEAD", "-U3", "--", path], capture_output=True, text=True,
                          check=True).stdout
    if not diff:
        continue
    lines = diff.splitlines(keepends=True)
    head_end = next(i for i, ln in enumerate(lines) if ln.startswith("@@"))
    header, hunks, cur = lines[:head_end], [], []
    for ln in lines[head_end:]:
        if ln.startswith("@@") and cur:
            hunks.append(cur)
            cur = []
        cur.append(ln)
    if cur:
        hunks.append(cur)
    keep = []
    for h in hunks:
        changed = "".join(x for x in h[1:] if x[:1] in "+-")
        ok = re.search(rx, changed) is not None
        print(("KEEP " if ok else "drop ") + path + " " + h[0].strip()[:90])
        if ok:
            keep.append(h)
    if keep:
        parts.append("".join(header) + "".join("".join(h) for h in keep))
open(out, "w").write("".join(parts))
