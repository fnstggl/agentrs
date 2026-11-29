"""EU job 2: held-out rotation results of two embedding caches side by side (same records, arms, seeds):
mean (min-max over seeds) of p(ok) / refusal / novelty AUC per held-out unit and arm, heuristics once.

usage: eu_compare_rot.py A.json:LABEL B.json:LABEL [--json OUT]"""
import json
import sys
from collections import defaultdict


def load(p):
    rows = json.load(open(p))
    d = defaultdict(list)
    heur = {}
    for r in rows:
        d[(r["arm"], r["test"])].append(r)
        heur[r["test"]] = {k: r[k] for k in ("ok_auc:op_last", "ok_auc:rule", "refused_auc:rule", "new_auc:rep_seen")}
    return d, heur


def fmt(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "n/a"
    m = sum(xs) / len(xs)
    return f"{m:.3f} ({min(xs):.3f}-{max(xs):.3f})" if len(xs) > 1 else f"{m:.3f}"


def main():
    argv = sys.argv[1:]
    jo = argv[argv.index("--json") + 1] if "--json" in argv else None
    specs = [a for a in argv if not a.startswith("--") and a != jo]
    out = {}
    res = [(lab, *load(p)) for p, lab in (s.rsplit(":", 1) for s in specs)]
    keys = sorted(set(k for _, d, _ in res for k in d), key=lambda k: (k[1], k[0]))
    print("| held out | arm | " + " | ".join(f"{lab} p(ok)" for lab, _, _ in res) + " | " +
          " | ".join(f"{lab} refusal" for lab, _, _ in res) + " | " + " | ".join(f"{lab} novelty" for lab, _, _ in res) + " |")
    print("|---|---|" + "---|" * (3 * len(res)))
    for k in keys:
        cells = {m: [] for m in ("ok_auc:model", "refused_auc:model", "new_auc:model")}
        for lab, d, _ in res:
            rs = d.get(k, [])
            for m in cells:
                cells[m].append(fmt([r[m] for r in rs]) if rs else "-")
            out[f"{lab}|{k[0]}|{k[1]}"] = {m: [r[m] for r in rs] for m in cells}
        print(f"| {k[1]} | {k[0]} | " + " | ".join(cells["ok_auc:model"]) + " | " + " | ".join(cells["refused_auc:model"])
              + " | " + " | ".join(cells["new_auc:model"]) + " |")
    h = res[0][2]
    print("\nheuristics (same records):")
    for t, v in sorted(h.items()):
        print(t, {k: (round(x, 3) if x is not None else None) for k, x in v.items()})
    if jo:
        json.dump(out, open(jo, "w"), indent=1)


if __name__ == "__main__":
    main()
