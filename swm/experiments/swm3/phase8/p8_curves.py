"""Paired learning curves over the source stream (finished runs only; own experience, 5k evaluations per task).

Every arm sees the same tasks in the same order, so the learning effect in a block is arm minus the same learner without
memory on the same tasks. If learning compounds, that difference grows from block to block.

    python p8_curves.py
"""
import json

import numpy as np

from p8common import P8, RES, WS, Stream, fmt, paired

N, BL = 1071, ((1, 268), (269, 536), (537, 804), (805, 1071))
ARMS = {"base language": {"none": "stream/{o}_none_B5000", "exact": "stream/{o}_exact_B5000", "templates": "stream/{o}_template_B5000", "typed holes": "stream/{o}_generalize_B5000",
                          "counts tuned": "stream/{o}_counts tuned_B5000",
                          "L1": "ws:p8_{o}_B5000", "L1 + graded 0.3": "ws:p8_graded_fixed_{o}_B5000", "L1 + graded learned": "ws:p8_graded_learned_{o}_B5000"},
        "richer language": {"none": "stream/rich_{o}_none_B5000", "exact": "stream/rich_{o}_exact_B5000", "templates": "stream/rich_{o}_template_B5000", "typed holes": "stream/rich_{o}_generalize_B5000",
                            "counts": "stream/rich_{o}_counts_B5000", "counts tuned": "stream/rich_{o}_counts tuned_B5000", "typed holes + counts tuned": "stream/rich_{o}_generalize+counts tuned_B5000", "relations": "stream/rich_{o}_edges_B5000", "relations scrambled": "stream/rich_{o}_edges broken_B5000", "typed holes + counts": "stream/rich_{o}_generalize+counts_B5000",
                            "graded 0.3": "stream/soft_{o}_soft_fixed_0.3_B5000", "graded learned": "stream/soft_{o}_soft_learned_B5000",
                            "graded 0.3 + counts": "stream/soft_{o}_soft_fixed_0.3+counts_B5000", "graded learned + counts": "stream/soft_{o}_soft_learned+counts_B5000"}}


def load(spec, o):
    spec = spec.format(o=o)
    p = WS / spec[3:] / "stream.jsonl" if spec.startswith("ws:") else P8 / (spec + ".jsonl")
    if not p.exists():
        return None
    r = {x["pos"]: x for x in map(json.loads, p.open()) if x.get("pos")}
    if len(r) < N:
        return None
    return {q: (int(bool(x["corpus"] if "corpus" in x else x["verified"])), x["evals"]) for q, x in r.items()}


out = {}
for lang, arms in ARMS.items():
    for o in ("L1_main", "L1_shuf"):
        fam = Stream(o).fam
        cl = {p: fam[p - 1] for p in range(1, N + 1)}
        D = {n: d for n, s in arms.items() if (d := load(s, o))}
        if "none" not in D:
            continue
        print(f"== {lang}, {o}")
        for n, d in D.items():
            gain = [sum(d[p][0] - D["none"][p][0] for p in range(lo, hi + 1)) for lo, hi in BL]
            q = out[f"{lang}|{o}|{n}"] = {"verified": sum(v for v, _ in d.values()), "by block": [sum(d[p][0] for p in range(lo, hi + 1)) for lo, hi in BL], "gain by block": gain,
                                          "Mevals": round(sum(e for _, e in d.values()) / 1e6, 2), "median evals when verified": float(np.median([e for v, e in d.values() if v]))}
            q["against none"] = paired({p: d[p][0] for p in d}, {p: D["none"][p][0] for p in d}, cl)
            q["against none, second half"] = paired({p: d[p][0] for p in range(537, N + 1)}, {p: D["none"][p][0] for p in range(537, N + 1)}, cl)
            print(f"  {n:24s} {q['verified']:4d}  blocks {q['by block']}  gain {gain}  {q['Mevals']}M" + ("" if n == "none" else f"  | {fmt(q['against none'])}"))
(RES / "learning_curves.json").write_text(json.dumps(out, indent=1))
