"""Cycle 2, failure classes on source tasks from existing searches only (no new search, no reserved data).

    python p8_failures.py

For every source task: solved cheaply; solvable but only by more search or experience (finite search); a program fits the
demonstrations but fails permitted feedback and none passes (ambiguity / wrong hypothesis); nothing fits at any budget
tried (missing representation OR search still too small: only the deep searches can tell). Generator labels are used for
the breakdown only.
"""
from __future__ import annotations

import glob
import json
from collections import Counter, defaultdict

from p8common import P8, RES, Stream
from p8_base import load_cache

from swm2.ws.data import opaque


def main():
    a, b = Stream("L1_main"), None
    b = Stream("L1_shuf", a.S)
    base, sub = load_cache("base", 5000), load_cache("sub", 10000)
    l1 = {r["tid"] for s in (a, b) for r in s.rows if r.get("corpus")}
    learn = set()
    for p in glob.glob(str(P8 / "rich" / "L1_*_generalize.jsonl")) + glob.glob(str(P8 / "stream" / "rich_*_B*.jsonl")):
        st = a if "L1_main" in p else b
        for l in open(p):
            r = json.loads(l)
            if r.get("pos") and r.get("verified"):
                learn.add(st.tids[r["pos"] - 1])
    deep = {r["uid"]: r for r in map(json.loads, (P8 / "deep_sub_B100000.jsonl").open())}
    cls, by, sols = {}, defaultdict(Counter), {}
    for t in a.tids:
        u = opaque(t)
        f = base[u]["found"] + sub[u]["found"] + deep.get(u, {"found": []})["found"]
        if any(g and e <= 5000 for e, _, g in base[u]["found"]):
            c = "innate base search within 5k"
        elif any(g for _, _, g in sub[u]["found"]):
            c = "innate substrate search within 10k"
        elif t in l1 or t in learn:
            c = "only with experience or 20k search (finite search)"
        elif any(g for _, _, g in f):
            c = "only in a 100k search (finite search)"
        elif f:
            c = "fits demonstrations, fails feedback, nothing right (ambiguity)"
        else:
            c = "nothing fits at any budget tried"
        cls[t] = c
        by[a.S.meta(t)["action"]][c] += 1
    tot = Counter(cls.values())
    d = [r for u, r in deep.items()]
    out = {"tasks": len(cls), "classes": dict(tot), "deep searches (100k, unsolved recurring failures)": len(d),
           "deep: verified": sum(any(g for _, _, g in r["found"]) for r in d), "deep: only unverified fits": sum(bool(r["found"]) and not any(g for _, _, g in r["found"]) for r in d),
           "deep: nothing fits": sum(not r["found"] for r in d),
           "by generator action (analysis only)": {k: dict(v) for k, v in sorted(by.items(), key=lambda z: -sum(z[1].values()))}}
    (RES / "failure_classes.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        if k != "by generator action (analysis only)":
            print(k, v)
    print("actions with nothing solved by any means:", sum(1 for v in by.values() if set(v) <= {"nothing fits at any budget tried", "fits demonstrations, fails feedback, nothing right (ambiguity)"}), "of", len(by))


if __name__ == "__main__":
    main()
