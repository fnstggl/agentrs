"""One concrete knowledge revision, step by step (controlled world, generated content only).

World: the FIRST held-out "switch" world by index, fixed before looking at any trace. The learner acquired the operation
itself; "true" is analysis only. Every rule reads the same history and answers the same one-example queries.

    python p8_trace.py
"""
import json

import numpy as np

import p8_revise as V
from p8common import P8, RES

from swm2.sl import revise as R

w = min((r for r in map(json.loads, (P8 / "revise.jsonl").open()) if r["ok"] and r["split"] == "test" and r["info"]["kind"] == "switch"), key=lambda r: r["idx"])
rules = {"never revises (cumulative)": "cumulative", "favours recent evidence (decay)": "decay", "Bayesian mixture": R.Mixture()}
out = {"world": w["idx"], "choice before": w["info"]["a"], "choice after": w["info"]["b"], "changes at": w["info"]["t1"], "changes back at": w["info"]["t2"],
       "operation acquired": w["hist"][0]["op"], "steps": []}
print({k: v for k, v in out.items() if k != "steps"})
H = V.histories(w)
main = max(H, key=lambda k: len(H[k]))
out["operation acquired"] = main
S = R.history_scores([x[1] for x in H[main]], [x[2] for x in H[main]], len(V.VALUES))
for h in w["hist"]:
    t = h["t"]
    past = [x for x in H[main] if x[0] <= t]
    row = {"task": t + 1, "evals": h["evals"], "observed choice": h["value"], "operation": h["op"]}
    if past:
        F, vals = [x[1] for x in past], [x[2] for x in past]
        ds = R.experts(F, vals, past[-1][1], R.prefix_scale(F), len(V.VALUES))
        for n, r in rules.items():
            d = ds[R.EXPERTS.index(r)] if isinstance(r, str) else r.predict(ds, S[:len(vals) - 1])
            row[n] = {"believes": R.order(d, V.VALUES)[0], "p(before)": round(R.prob(d, w["info"]["a"]), 2), "p(after)": round(R.prob(d, w["info"]["b"]), 2)}
    qs = [q for q in w["queries"] if q["t"] == t + 1]
    row["next queries"] = {"needed": [q["true"] for q in qs], **{n: [V.answer(w, q, r) for q in qs] for n, r in rules.items()}}
    out["steps"].append(row)
    print(row["task"], h["evals"], h["value"], "|", " | ".join(f"{row[n]['p(before)']:.2f}/{row[n]['p(after)']:.2f}" for n in rules if n in row), "| needs", row["next queries"]["needed"],
          [row["next queries"][n] for n in rules])
# the same history with every verified task credited to each stored operation that explains it (5R-2)
X = {(r["split"], r["idx"]): r for r in map(json.loads, (P8 / "revise_explain.jsonl").open())}
w2 = {**w, "filing": "shared + replay", "explain": {**X[(w["split"], w["idx"])], "replay": True}}
H2 = V.histories(w2)
a, b, mix = w["info"]["a"], w["info"]["b"], R.Mixture()
for s in out["steps"]:
    t, row = s["task"] - 1, {}
    for op, h in H2.items():
        past = [x for x in h if x[0] <= t]
        if w2["explain"]["created"][op] <= t and past:
            F, vals = [x[1] for x in past], [x[2] for x in past]
            d = mix.predict(R.experts(F, vals, F[-1], R.prefix_scale(F), len(V.VALUES)), R.history_scores(F, vals, len(V.VALUES)))
            row[op] = {"tasks explained": len(past), "believes": R.order(d, V.VALUES)[0], "p(before)": round(R.prob(d, a), 2), "p(after)": round(R.prob(d, b), 2)}
    s["with shared evidence"] = {"operations": row, "next queries": [V.answer(w2, q, mix) for q in w["queries"] if q["t"] == t + 1]}
    print(s["task"], s["observed choice"], {k: list(v.values()) for k, v in row.items()}, s["with shared evidence"]["next queries"])
out["queries answered with shared evidence, mixture"] = sum(sum(s["with shared evidence"]["next queries"]) for s in out["steps"])
print(out["queries answered with shared evidence, mixture"])
out["queries answered"] = {n: [sum(sum(s["next queries"][n]) for s in out["steps"]), sum(len(s["next queries"]["needed"]) for s in out["steps"])] for n in rules}
print(out["queries answered"])
(RES / "revision_trace.json").write_text(json.dumps(out, indent=1))
