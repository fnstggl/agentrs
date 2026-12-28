"""Records of jobs that finished before markers named their records (before 2026-12-28 04:00 UTC), or that ran on an export from before that rule (R000028/F72).

``settled.json`` names every such record with its digest and is the only way in for a record that no marker names. An entry needs a finished marker of the same code, written after the record. Everything
else is printed and stays out. Entries are never replaced: a record that differs from its entry is refused by ``evidence.load``. A run of this script is the explicit reconciliation of old records;
nothing calls it by itself.   settle.py [write]"""
import glob
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
from swm2.investigation import evidence as V  # noqa: E402


def settle(runs, known):
    """-> ({record: digest} to add, {record: why it stays out})"""
    marks, named = {}, set()
    for p in glob.glob(os.path.join(runs, "done_*.json")):
        x = json.load(open(p))
        named |= set(x.get("wrote") or {})
        if "wrote" not in x:                                                                  # only code from before the rule has its records settled here
            marks.setdefault(x.get("source"), []).append(os.path.getmtime(p))
    new, out = {}, {}
    for p in sorted(glob.glob(os.path.join(runs, "*.json"))):
        n = os.path.basename(p)[:-5]
        if n.startswith("done_") or n in named:
            continue
        b = open(p, "rb").read()
        d = hashlib.sha256(b).hexdigest()
        x = json.loads(b)
        by = x.get("made_by") if isinstance(x, dict) else None
        if n in known:
            if known[n] != d:
                out[n] = "changed since it was settled"
        elif by not in marks:
            out[n] = f"no finished job of the code {by}"
        elif max(marks[by]) < os.path.getmtime(p) - 1:
            out[n] = f"written after the last finished job of the code {by}"
        else:
            new[n] = d
    return new, out


if __name__ == "__main__":
    known = json.load(open(V.SETTLED)) if os.path.exists(V.SETTLED) else {}
    new, out = settle(V.RUNS, known)
    if sys.argv[1:] == ["write"]:
        json.dump(dict(sorted({**known, **new}.items())), open(V.SETTLED, "w"), indent=0)
    print(len(known), "settled before,", len(new), "to add,", len(out), "stay out")
    for n, w in out.items():
        print("   ", n, "|", w)
