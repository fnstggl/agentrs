"""The only reader of results under the contract v3 on the CPU branch: read.py NAME -> results/swm3/v3cpu/RESULT_{name}.json

Checks the owner's contract (with its tests), then every record: receipt of a checked launcher, digest of the plan, digest of the rows. The main contrasts come from the owner's v3/score.py, unchanged
and as a program of its own; uncertainty over sources and writers, further arms and the statements are added here."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]

from swm2.v3cpu import pins                                                                  # noqa: E402
from launch import path                                                                      # noqa: E402

ARMS = ("active8", "active32", "replay32", "noedit32", "restart32", "fixed32", "baseline8", "baseline32")


class Refused(RuntimeError):
    pass


def records(name):
    raw = open(path("plans", name + ".json"), "rb").read()
    plan, digest, rows = json.loads(raw), hashlib.sha256(raw).hexdigest(), {}
    seen = set()
    for job in plan["jobs"]:
        f = path("runs", name, job + ".head.json")
        if not os.path.exists(f):
            raise Refused(f"{name}: {job} is missing")
        h, body = json.load(open(f)), open(path("runs", name, job + ".jsonl"), "rb").read()
        if not pins.valid(h.get("receipt")):
            raise Refused(f"{name}: {job} was not started by a launcher that checked the contract")
        if h["plan"] != digest or h["rows_sha256"] != hashlib.sha256(body).hexdigest():
            raise Refused(f"{name}: {job} belongs to another plan or was changed")
        seen.add(h["receipt"]["code"])
        rows[job] = [json.loads(l) for l in body.splitlines()]
    if len(seen) != 1:
        raise Refused(f"{name}: jobs of different code {sorted(seen)}")
    return plan, rows, seen.pop()


def owner_score(plan, units, rows):
    """v3/score.py as a separate program"""
    with tempfile.TemporaryDirectory() as d:
        p = {k: plan[k] for k in ("run", "mode", "budget", "cost_unit", "margin")} | {"units": units}
        keep = ("run", "family", "task", "seed", "query", "arm", "start", "loss", "cost", "distinct")
        open(os.path.join(d, "P"), "w").write(json.dumps(p))
        open(os.path.join(d, "R"), "w").write("".join(json.dumps({k: r[k] for k in keep}) + "\n" for r in rows))
        q = subprocess.run(["python3", "-I", "-B", os.path.join(pins.ROOT, "v3", "score.py"), os.path.join(d, "P"), os.path.join(d, "R")], capture_output=True, text=True)
        if q.returncode:
            raise Refused(q.stderr.strip())
        return json.loads(q.stdout)


def interval(d, family, rounds=4000):
    """d [writers, problems], source of every problem -> mean (sources equal, as in v3/score.py) and 95% interval when sources and writers are both drawn anew"""
    F = sorted(set(family))
    ix = np.array([F.index(f) for f in family])
    m = np.stack([d[:, ix == j].mean(1) for j in range(len(F))], 1)                           # [writers, sources]
    r = np.random.default_rng(0)
    b = [m[np.ix_(r.integers(0, len(m), len(m)), r.integers(0, len(F), len(F)))].mean() for _ in range(rounds)]
    return [round(float(m.mean()), 4), round(float(np.quantile(b, .025)), 4), round(float(np.quantile(b, .975)), 4)]


def verdict(q, margin=0.0):
    return "SUPPORTED" if q[1] > margin else "UNSUPPORTED" if q[2] < max(margin, 1e-9) else "INCONCLUSIVE"


def matrix(rows, units):
    """{(variant, arm): losses [writers, problems]}, costs; arms without a writer are repeated for every writer"""
    seeds, tasks = sorted({u["seed"] for u in units}), []
    for u in units:
        if u["task"] not in tasks:
            tasks.append(u["task"])
    L, C, more = {}, {}, {}
    for r in rows:
        k = (r["variant"], r["arm"])
        L.setdefault(k, np.full((len(seeds), len(tasks)), np.nan))
        C.setdefault(k, []).append(r["cost"])
        j = tasks.index(r["task"])
        L[k][seeds.index(r["seed"]) if "seed" in r else slice(None), j] = r["loss"]
        for q in ("best_child", "best_mixture", "look8", "look32"):
            if q in r:
                more.setdefault((*k, q), {})[r.get("seed"), r["task"]] = r[q]
    for k, v in L.items():
        if np.isnan(v).any():
            raise Refused(f"holes in {k}")
    fam = {u["task"]: u["family"] for u in units}
    return L, {k: float(np.mean(v)) for k, v in C.items()}, more, [fam[t] for t in tasks], seeds, tasks


def axes(plan, rows, receipt):
    """R000032/F78: every view is a panel of its own; what counts is how a view changes the distance between two learners on the same problems"""
    out = {}
    pooled = {}
    for kind, units in plan["units"].items():
        R = [r for j, x in rows.items() if j.split(".")[0] == kind for r in x]
        L, C, more, fam, seeds, tasks = matrix(R, units)
        turned = {r["task"]: r["turned"] for r in R}
        I = lambda x: interval(x, fam)
        o = out[kind] = {"problems": len(tasks), "sources": len(set(fam)), "turned inputs": round(float(np.mean([turned[t] for t in tasks])), 2), "problems with nothing to turn": sum(turned[t] < 2 for t in tasks),
                         "loss": {" ".join(k): round(float(v.mean()), 4) for k, v in L.items()}}
        lead = {(a, v): L[v, a] for v in plan["views"] for a in ("forest32", "baseline32", "fixed32", "logistic32", "process32", "restart32", "active32", "forest8", "restart8")}
        c = o["contrasts"] = {}
        for v in ("rotated", "permuted"):
            for a in ("forest32", "baseline32", "fixed32", "process32", "logistic32", "restart32", "active32"):
                c[f"{a} harmed by {v}"] = I(lead[a, v] - lead[a, "original"])
            for a in ("forest32", "baseline32", "process32"):
                for b in ("restart32", "active32"):
                    d = (lead[b, "original"] - lead[a, "original"]) - (lead[b, v] - lead[a, v])
                    c[f"lead of {a} over {b} taken by {v}"] = I(d)
                    pooled.setdefault(f"lead of {a} over {b} taken by {v}", []).append((d, [f"{kind} {f}" for f in fam]))
        for v in plan["views"]:
            c[f"fresh start over carried state, {v}"] = I(lead["active32", v] - lead["restart32", v])
            pooled.setdefault(f"fresh start over carried state, {v}", []).append((lead["active32", v] - lead["restart32", v], [f"{kind} {f}" for f in fam]))
    out["all kinds"] = {k: interval(np.concatenate([d for d, _ in v], 1), sum((f for _, f in v), [])) for k, v in pooled.items()}
    return out


def fork(plan, rows, receipt):
    out = {}
    for kind, units in plan["units"].items():
        R = [r for j, x in rows.items() if j.split(".")[0] == kind for r in x]
        if plan.get("borrow"):
            R += [dict(r, run=plan["run"]) for r in records(plan["borrow"])[1][f"{kind}.conventional"]]
        L, C, more, fam, seeds, tasks = matrix(R, units)
        o = out[kind] = {"problems": len(tasks), "sources": len(set(fam)), "writers": len(seeds), "loss": {" ".join(k).strip(): round(float(v.mean()), 4) for k, v in L.items()}, "cost": {" ".join(k).strip(): round(v) for k, v in C.items()}}
        per = {}
        for v in sorted({k[0] for k in L if k[0]}):
            have = {r["arm"] for r in R if r["variant"] == v}
            sel = [r for r in R if r["arm"] in ARMS and (r["variant"] in ("", v) or (r["variant"] == v.split()[0] and r["arm"] not in have))]
            full = [r for r in sel if "seed" in r] + [dict(r, seed=s) for r in sel if "seed" not in r for s in seeds]
            s = owner_score(plan, units, full)
            g = lambda a: L[v, a] if (v, a) in L else L["", a] if ("", a) in L else L[v.split()[0], a]
            I = lambda x: interval(x, fam)
            a8, a32, b8, b32 = g("active8"), g("active32"), g("baseline8"), g("baseline32")
            c = {"progress of the state 8 to 32": I(a8 - a32), "progress of the conventional learner": I(b8 - b32), "lead at 8": I(b8 - a8), "lead at 32": I(b32 - a32), "extra progress": I((a8 - a32) - (b8 - b32)),
                 "new rows over replay": I(g("replay32") - a32), "over a fresh start (carrying the state)": I(g("restart32") - a32), "over locked structure": I(g("noedit32") - a32), "over a refitted fixed network": I(g("fixed32") - a32)}
            if (v, "compute32") in L:
                c |= {"new rows over computation alone": I(L[v, "compute32"] - a32), "true over dealt labels": I(L[v, "noise32"] - a32), "replay over computation alone": I(L[v, "compute32"] - g("replay32"))}
            per[v] = {"score.py": s["contrasts_positive_is_better"], "with interval": c}
        o["variants"] = per
        if ("learned", "active32") in L:
            D = lambda a, b, n="active32": interval(L[a, n] - L[b, n], fam)
            o["steps"] = {f"learned revision over {b} at {n[6:]}": D(b, "learned", n) for b in ("descent", "none", "blind") if (b, "active32") in L for n in ("active8", "active32", "active64", "active128")}
            o["steps"] |= {f"cost of cutting: {c}": D(f"learned {c}", "learned") for c in plan["cuts"]}
            o["steps"] |= {f"progress lost by cutting: {c}": interval((L["learned", "active8"] - L["learned", "active32"]) - (L[f"learned {c}", "active8"] - L[f"learned {c}", "active32"]), fam) for c in plan["cuts"]}
            if ("learned", "late own") in L:                                                 # R000034/F80
                late = {f"{v}: harm by {a[5:]}": interval(L[v, a] - L[v, "late own"], fam) for v in ("learned", "descent") if (v, "late own") in L for a in ("late donor", "late swap", "late none")}
                rival = min(("descent", "none"), key=lambda b: interval(L[b, "active32"], fam)[0])
                gain, harm, blind = D(rival, "learned"), late["learned: harm by donor"], D("blind", "learned")
                o["late feedback"] = late | {"stronger rival": rival, "learned over it at 32": gain, "learned over the blind rival at 32": blind, "size of the exchange": round(float(np.mean([r["exchanged"] for r in R if r["arm"] == "late donor" and r["variant"] == "learned"])), 3),
                                             "acquisition": "SUPPORTED" if gain[0] >= 0.01 and gain[1] > 0 and harm[1] > 0 else "UNSUPPORTED" if gain[2] < 0.01 or harm[2] < 0 else "INCONCLUSIVE", "investigation": verdict(blind, 0.0)}
            pick = lambda v, x, q: np.array([[more[v, "active24", x][s, t][q] for t in tasks] for s in seeds]) if (v, "active24", x) in more else None
            o["privileged"] = {f"{v} {x[4:]}": {q: round(float(pick(v, x, q).mean()), 4) for q in ("mixture", "believed", "uniform", "best_child", "best_mixture", "mean_child")} for v in ("learned", "descent", "none") for x in ("look8", "look32") if pick(v, x, "mixture") is not None}
            for v in ("learned", "none"):
                o["privileged"][f"best mixture of the hypotheses over the conventional learner at 32, {v}"] = interval(L["", "baseline32"] - pick(v, "look32", "best_mixture"), fam)
            o["steps"]["mixture over the single most believed hypothesis at 32"] = interval(pick("learned", "look32", "believed") - pick("learned", "look32", "mixture"), fam)      # R000033/F79: averaging or form
            o["steps"]["single most believed hypothesis over the conventional learner at 32"] = interval(L["", "baseline32"] - pick("learned", "look32", "believed"), fam)
            o["steps"]["lead at 128"] = interval(L["", "baseline128"] - L["learned", "active128"], fam)
        if ("exact", "active32") in L:
            D = lambda a, b: interval(L[a] - L[b], fam)
            o["steps"] = {"exact beliefs over fixed ones": D(("built", "active32"), ("exact", "active32")), "weights learning over beliefs alone": D(("beliefs", "active32"), ("exact", "active32")),
                          "keeping moments over dropping them": D(("moments", "active32"), ("exact", "active32")), "a rewritten child over none": D(("exact", "active32"), ("rewrite", "active32")),
                          "refitted coordinates, state moved along": D(("exact", "active32"), ("refit", "active32")), "refitted coordinates, fresh start": D(("", "restart32"), ("", "restart32 refit")),
                          "refitted coordinates, conventional": D(("", "baseline32"), ("", "baseline32 refit")), "longer study after a fresh start": D(("", "restart32"), ("", "restart32 long"))}
            pick = lambda v, a, q, f=lambda x: x: np.array([[f(more[v, a, q][s, t]) for t in tasks] for s in seeds])
            o["privileged"] = {}
            for v in ("built", "exact"):
                for w in ("look8", "look32"):
                    o["privileged"][f"{v} {w[4:]}"] = {x: round(float(pick(v, "active32" if (v, "active32", w) in more else "active24", w, lambda q: q[x]).mean()), 4) for x in ("mixture", "best_child", "best_mixture", "mean_child")}
            o["privileged"]["restart 32"] = {x: round(float(pick("", "restart32", x).mean()), 4) for x in ("best_child", "best_mixture")}
            o["privileged"]["best mixture of the children over the conventional learner at 32"] = interval(L["", "baseline32"] - pick("", "restart32", "best_mixture"), fam)
    return out


def main(name):
    receipt = pins.preflight(suite=True)
    plan, rows, code = records(name)
    out = {"campaign": name, "status": "DEVELOPMENT" if "confirm" not in name else "CONFIRMATION", "read_with": receipt, "computed_by_code": code, "written": plan["written"] if "written" in plan else None,
           "result": {"axes": axes}.get(plan["campaign"], fork)(plan, rows, receipt)}
    f = path(f"RESULT_{name}.json")
    open(f, "w").write(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return out


if __name__ == "__main__":
    try:
        o = main(sys.argv[1])
    except (Refused, pins.Blocked) as e:
        print("INVALID:", e, file=sys.stderr)
        sys.exit(2)
    print(json.dumps(o["result"], indent=1)[:200000])
