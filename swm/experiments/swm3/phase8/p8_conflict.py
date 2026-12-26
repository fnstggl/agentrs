"""When stored structure misleads (source positions 513-1071, store written from positions 1-512).

For every later task, execute the whole store and list every hypothesis/binding consistent with the demonstrations:
is the first one right, is any right, and would the task's permitted alternative supports have refuted the wrong ones?
"""
from __future__ import annotations

import itertools
import json
from collections import Counter

import p8 as R
import p8common as C
from p8common import P8, RES, run_jobs

from swm2.sl import templates as T
from swm2.sl.store import color_roles
from swm2.ws.data import TaskStore
from swm2.ws.program import Registry, parse, run_safe

REG = Registry()


def one(j):
    st, sv, S = R._G["stream"], R.prefix_solver(j["kind"]), R._G["alt"]
    tid = st.tids[j["pos"] - 1]
    task = S.task(tid, with_alt=True)
    outs = S.test_outputs(tid)
    f = st.F[j["pos"] - 1]
    ex, dom, roles = T.Exec(task.demo_in), T.domains(task), color_roles(task)
    cands, preds = [], {}
    for h, d in sv.ranking(f):
        vals = sv.store.slot_values(h, dom, roles)
        for combo in itertools.islice(itertools.product(*(vals[s] for s in vals)), 240):
            e = T.fill(h.tree, dict(zip(vals, combo)))
            if T.same(ex.vals(e), task.demo_out):
                p = [run_safe(e, x, REG) for x in task.test_in]
                k = b"".join(b"-" if q is None else bytes(q.shape) + q.tobytes() for q in p)
                ok = all(q is not None and q.shape == o.shape and bool((q == o).all()) for q, o in zip(p, outs))
                alt = all((v := run_safe(e, x, REG)) is not None and v.shape == y.shape and bool((v == y).all())
                          for s in task.alt_demos for x, y in s)
                if k not in preds:
                    preds[k] = len(cands)
                    cands.append({"hid": h.hid, "right": ok, "alt": alt, "votes": 1, "support": len(h.support), "evals": ex.evals})
                else:
                    cands[preds[k]]["votes"] += 1
        if ex.evals > 6000:
            break
    return {"c": cands, "scan": ex.evals}


if __name__ == "__main__":
    R.build_globals("L1_main")
    R._G["alt"] = TaskStore()
    out = {}
    for kind in ("template", "generalize"):
        rows = run_jobs(P8 / "conflict.jsonl", [{"pos": p, "kind": kind} for p in range(513, 1072)], one, 2, 8)
        r = [x["c"] for x in rows if x["c"]]
        out[kind] = {"tasks with a consistent stored hypothesis": len(r), "first is right": sum(c[0]["right"] for c in r),
                     "any is right": sum(any(k["right"] for k in c) for c in r),
                     "most votes right": sum(max(c, key=lambda k: k["votes"])["right"] for c in r),
                     "most support right": sum(max(c, key=lambda k: k["support"])["right"] for c in r),
                     "wrong first, refuted by permitted practice feedback": sum((not c[0]["right"]) and not c[0]["alt"] for c in r),
                     "right first, wrongly refuted": sum(c[0]["right"] and not c[0]["alt"] for c in r),
                     "distinct candidate answers": dict(Counter(min(4, len(c)) for c in r)),
                     "mean full-scan evals": round(sum(x["scan"] for x in rows) / len(rows))}
        print(kind, json.dumps(out[kind], indent=1))
    (RES / "conflicts.json").write_text(json.dumps(out, indent=1))
