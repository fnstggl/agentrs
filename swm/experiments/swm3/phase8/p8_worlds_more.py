"""Finished rows only: paired tests of counts against stored programs in the controlled worlds (K = 24), and what the
hand-built language adds to counts on the source stream.

    python p8_worlds_more.py
"""
import json

import p8_worlds as W
from p8common import P8, RES, Stream, fmt, paired
from p8_stream import l1_rows, rows_of

ws, out = W.worlds("test"), {}
R = {(r["wid"], r["arm"]): r for r in map(json.loads, (P8 / "worlds_fixed.jsonl").open()) if r["split"] == "test"}


def ok(arm, kinds, B, k=-1):
    return {(w, q["i"]): int(q["correct"]) for w in ws if ws[w].kind in kinds for q in (R[(w, arm)]["curve"][k]["q"] or R[(w, "none")]["curve"][0]["q"])
            if q["B"] == B and not q["repeat"] and (q["family"] >= 0 or ws[w].kind == "negative")}


for B in (1000, 5000):
    for kinds in (("rebind",), ("compose",), ("change",), ("negative",), ("rebind", "compose", "change")):
        for x, y in (("counts tuned", "none"), ("counts tuned", "generalize"), ("generalize+counts tuned", "counts tuned"), ("generalize", "none")):
            a, b = ok(x, kinds, B), ok(y, kinds, B)
            out[f"{'+'.join(kinds)}|B{B}|{x} - {y}"] = p = paired(a, b, {k: k[0] for k in a})
            print(f"{'+'.join(kinds):24s} {B}: {x} - {y}: {fmt(p)}")
for o in ("L1_main", "L1_shuf"):
    fam = Stream(o).fam
    cl = {p: fam[p - 1] for p in range(1, 1072)}
    D = {"base, no learning": rows_of(o, "none", 5000), "base, tuned counts": rows_of(o, "counts tuned", 5000), "L1": l1_rows(o, 5000),
         "rich, no learning": rows_of(o, "none", 5000, "rich"), "rich, tuned counts": rows_of(o, "counts tuned", 5000, "rich")}
    print(o, {n: {f: sum(bool(x[f]) for x in d.values()) for f in ("verified", "correct")} for n, d in D.items()})
    for x, y in (("base, tuned counts", "L1"), ("rich, tuned counts", "base, tuned counts"), ("rich, tuned counts", "L1"), ("rich, no learning", "base, no learning")):
        for f in ("verified", "correct"):
            out[f"{o}|{f}|{x} - {y}"] = p = paired({q: int(bool(D[x][q][f])) for q in cl}, {q: int(bool(D[y][q][f])) for q in cl}, cl)
            print(f"   {f:8s} {x} - {y}: {fmt(p)}")
(RES / "worlds_counts.json").write_text(json.dumps(out, indent=1))
