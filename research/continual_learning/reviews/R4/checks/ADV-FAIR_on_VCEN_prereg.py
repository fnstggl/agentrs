"""ADV-FAIR (Round 4): pre-registration audit of the frozen-prediction files of VCEN and REX.

For each design: sha256 of the frozen file vs the hash the design states; git history of the frozen file (how many
commits touched it, and whether the freeze was committed before any check output existed); file mtimes of the frozen
file vs the first check output; and the diff between the frozen copy and the current DESIGN.md (post-freeze edits).
(Covers both designs; the REX twin script imports this one.)

    PYTHONPATH=src taskset -c 52 /workspace/venvs/clr/bin/python reviews/R4/checks/ADV-FAIR_on_VCEN_prereg.py
"""
import difflib
import glob
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))  # research/continual_learning
R3 = os.path.join(ROOT, "reviews", "R3")

DESIGNS = {
    "VCEN": dict(dir="SYN-VCEN", frozen="PREDICTIONS_FROZEN.md",
                 stated="99eeaa6b103b56f550c09119590afa8506cf48dd38f72e93589f946c5046c2d2",
                 design_slice=("## 5. Pre-registered predictions", "## 6. Minimal implementation plan")),
    "REX": dict(dir="SYN-SIMPLE", frozen="PREREG_FROZEN_DESIGN.md",
                stated="aa2fd7483e0dd9a69b23a95fd4ab47d02651f5847d1cfea56b82325074d18738", design_slice=None),
}


def sh(*a):
    return subprocess.run(a, cwd=ROOT, capture_output=True, text=True).stdout.strip()


def mtime(p):
    return datetime.fromtimestamp(os.path.getmtime(p), timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def audit(name):
    cfg = DESIGNS[name]
    d = os.path.join(R3, cfg["dir"])
    fz = os.path.join(d, cfg["frozen"])
    h = hashlib.sha256(open(fz, "rb").read()).hexdigest()
    rel = os.path.relpath(fz, ROOT)
    commits = sh("git", "log", "--format=%H %cI %s", "--", rel).splitlines()
    patch_lines = sh("git", "log", "-p", "--format=COMMIT %h", "--", rel).splitlines()
    n_removed = sum(1 for l in patch_lines if l.startswith("-") and not l.startswith("---"))
    head_blob_hash = hashlib.sha256(subprocess.run(["git", "show", f"HEAD:./{rel}"], cwd=ROOT, capture_output=True)
                                    .stdout).hexdigest()
    outs = [p for p in glob.glob(os.path.join(d, "checks", "**", "*"), recursive=True)
            if os.path.isfile(p) and not p.endswith((".py", ".sh"))]
    outs_after = sorted((os.path.getmtime(p), os.path.relpath(p, d)) for p in outs
                        if os.path.getmtime(p) > os.path.getmtime(fz))
    outs_before = sorted((os.path.getmtime(p), os.path.relpath(p, d)) for p in outs
                         if os.path.getmtime(p) <= os.path.getmtime(fz))
    cur = open(os.path.join(d, "DESIGN.md")).read()
    frozen = open(fz).read()
    if cfg["design_slice"]:
        a, b = cfg["design_slice"]
        cur_part = cur[cur.index(a):cur.index(b)]
    else:
        cur_part = cur
    diff = [l for l in difflib.unified_diff(frozen.splitlines(), cur_part.splitlines(), lineterm="", n=0)
            if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))]
    rec = {"design": name, "frozen_file": rel, "sha256_now": h, "sha256_stated": cfg["stated"],
           "hash_matches": h == cfg["stated"], "sha256_of_HEAD_blob": head_blob_hash,
           "commits_touching_frozen_file": commits, "lines_removed_in_git_history": n_removed,
           "frozen_mtime": mtime(fz),
           "check_outputs_older_than_freeze": [(datetime.fromtimestamp(t, timezone.utc).strftime("%H:%M:%S"), p)
                                               for t, p in outs_before],
           "first_check_output_after_freeze": (datetime.fromtimestamp(outs_after[0][0], timezone.utc)
                                               .strftime("%H:%M:%S"), outs_after[0][1]) if outs_after else None,
           "n_check_outputs_after_freeze": len(outs_after),
           "design_vs_frozen_changed_lines": len(diff), "design_vs_frozen_diff_head": diff[:12]}
    return rec


def main(names):
    res = [audit(n) for n in names]
    for r in res:
        print(json.dumps(r, indent=1, ensure_ascii=False))
    tag = "_".join(names)
    json.dump(res, open(os.path.join(HERE, f"ADV-FAIR_prereg_{tag}.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ["VCEN"])
