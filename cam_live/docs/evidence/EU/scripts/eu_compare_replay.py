"""EU job 2: full-replay logs (eu_replay.py, held-out evaluations by epoch) of several caches side by side.

usage: eu_compare_replay.py TEST LOG:LABEL [LOG:LABEL ...]"""
import json
import sys


def evals(path, test):
    out = {}
    for line in open(path):
        if not line.startswith("{") or '"test"' not in line:
            continue
        d = json.loads(line)
        t = (d.get("test") or {}).get(test)
        if t:
            out[(d["arm"], d["epoch"])] = t
    return out


def main():
    test, specs = sys.argv[1], [s.rsplit(":", 1) for s in sys.argv[2:]]
    res = [(lab, evals(p, test)) for p, lab in specs]
    keys = sorted(set(k for _, e in res for k in e))
    cols = ["ok:cq_p_ok", "refused:cq", "new:cq", "ok:wm_p_ok"]
    print(f"held out {test}")
    print("| arm | epoch | " + " | ".join(f"{lab} {c}" for c in cols for lab, _ in res) + " |")
    print("|---|---|" + "---|" * (len(cols) * len(res)))
    for k in keys:
        cells = []
        for c in cols:
            for _, e in res:
                v = (e.get(k) or {}).get(c)
                cells.append("-" if v is None else f"{v:.3f}")
        print(f"| {k[0]} | {k[1]} | " + " | ".join(cells) + " |")
    any_e = next((e for _, e in res if e), {})
    if any_e:
        t = next(iter(any_e.values()))
        print("heuristics:", {k: round(v, 3) for k, v in t.items() if k.startswith("ok:h_") and isinstance(v, float)})


if __name__ == "__main__":
    main()
