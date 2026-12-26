"""5R-2 follow-up (analysis of finished runs): is the gain in WHICH operation is consulted or in WHAT it believes?

    python p8_filing_why.py
"""
import json
from collections import Counter, defaultdict

import numpy as np

import p8_revise as V
from p8common import P8, RES, fmt, paired
from swm2.sl import revise as R

rows = [r for r in map(json.loads, (P8 / "revise.jsonl").open()) if r["ok"] and r["split"] == "test"]
X = {(r["split"], r["idx"]): r for r in map(json.loads, (P8 / "revise_explain.jsonl").open())}
mix, A, info, seen = R.Mixture(), defaultdict(dict), {}, Counter()
for r in rows:
    i, x = r["info"], X[("test", r["idx"])]
    if i["kind"] == "switch":
        m = Counter(h["op"] for h in r["hist"][:i["t1"]] if h["value"]).most_common(1)[0][0]
        for h in r["hist"][i["t1"]:i["t2"]]:
            if h["value"]:
                n = len(x["fit"][m][h["t"]])
                seen["credited to it" if h["op"] == m else "it cannot explain the task" if n == 0 else "it explains the task one way" if n == 1 else "it explains the task several ways"] += 1
    H = {"before": V.histories(r), "shared": V.histories({**r, "explain": {**x, "replay": True}})}
    S = {(f, op): R.history_scores([y[1] for y in h], [y[2] for y in h], len(V.VALUES)) for f in H for op, h in H[f].items()}
    for qi, q in enumerate(r["queries"]):
        k, right, n = (r["idx"], qi), {}, {}
        info[k] = (i, q["t"])
        ops = [op for op, t0 in sorted(x["created"].items(), key=lambda z: z[1]) if t0 < q["t"] and q["tab"].get(op)]
        for f in H:
            for op in ops:
                h = [y for y in H[f].get(op, []) if y[0] < q["t"]]
                n[(f, op)] = len(h)
                if h:
                    F, vals = [y[1] for y in h], [y[2] for y in h]
                    d = mix.predict(R.experts(F, vals, np.array(q["f"]), R.prefix_scale(F), len(V.VALUES)), S[(f, op)][:len(vals) - 1])
                    right[(f, op)] = q["tab"][op][next(u for u in R.order(d, V.VALUES) if u in q["tab"][op])]
        rate = {op: sum(bool(x["fit"][op][t]) for t in range(q["t"])) / q["t"] for op in ops}
        order = {"before": lambda op: n[("before", op)], "shared": lambda op: n[("shared", op)], "rate": lambda op: rate[op]}
        for o, key in order.items():
            for f in H:
                c = [op for op in ops if (f, op) in right]                    # ties: the operation learned first
                A[f"operation by {o}, belief {f}"][k] = right[(f, max(c, key=key))] if c else 0
        A["oracle operation, belief shared"][k] = max((right[("shared", op)] for op in ops if ("shared", op) in right), default=0)
cl, out = {k: k[0] for k in info}, {"new-rule successes seen from the older operation": dict(seen)}
print(dict(seen))
for lab, s in (("development", lambda k: k[0] < 60), ("fresh", lambda k: k[0] >= 60)):
    ks = [k for k in info if s(k)]
    out[lab] = {n: round(100 * float(np.mean([a[k] for k in ks])), 1) for n, a in A.items()}
    print(lab, json.dumps(out[lab]))
    b = "operation by before, belief before"
    for n in ("operation by shared, belief before", "operation by before, belief shared", "operation by shared, belief shared", "operation by rate, belief shared"):
        ref = b if n != "operation by rate, belief shared" else "operation by shared, belief shared"
        d = out[f"{lab}|{n} - {ref}"] = paired({k: A[n][k] for k in ks}, {k: A[ref][k] for k in ks}, cl)
        print(f"   {n} - ({ref}): {fmt(d)}")
(RES / "revise_filing_why.json").write_text(json.dumps(out, indent=1))
