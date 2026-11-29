"""Offline replay of pi0 (rule calibrated_residual's backbone preference, ``predict.trust.prior_distribution``) and
of the executed distribution over a finished CAM run's recorded decisions, for every prior pool / follow temperature
given. Per decision it reports the probability mass the executed distribution puts on: the calls the generator itself
wrote (provenance backbone), the generator's top-scored call, schema-walker / grounded candidates, and no-op
operations (wait, internal.inspect). The learned tilt is not replayed (alpha / KL as recorded are reported): this is
the prior-only part of the rule, which is what acts while CAM has earned no authority.

    PYTHONPATH=cam_live/src python cam_live/tools/la_replay_prior.py RUN_DIR [--eps 0.02] [--strength 0.5,1,2]
        [--follow 1,0.5,0] [--json OUT]

Also prints the empirical-Bayes strength m of "generated" (Dirichlet-multinomial marginal likelihood of the
generator's calls per operation class, base measure the class-pooled scored prior)."""
import argparse
import glob
import json
import math
import os

from cam_live.predict.trust import prior_distribution, sharpen, _class_key, _generated
from cam_live.contracts import CandidateEvaluation

NOOP = {"wait", "internal.inspect"}


def load(run):
    out = []
    for od in sorted(glob.glob(os.path.join(run, "obj*"))):
        for line in open(os.path.join(od, "decisions.jsonl")):
            d = (json.loads(line).get("data") or {}).get("decision")
            if d:
                out.append((os.path.basename(od), d))
    return out


def floor(p, feas, eps):
    nf = sum(feas)
    return [(1 - eps) * a + (eps / nf if f else 0.0) for a, f in zip(p, feas)]


def stats(p, evs):
    gen = [i for i, e in enumerate(evs) if _generated(e.action) and e.feasible]
    top = max(gen, key=lambda i: float(e_prior(evs[i]))) if gen else None
    prov = lambda i, s: s in str(evs[i].action.provenance).split("+")  # noqa: E731
    return {"generated": sum(p[i] for i in gen), "top_generated": p[top] if top is not None else None,
            "walker": sum(p[i] for i in range(len(evs)) if prov(i, "schema_walker")),
            "grounded": sum(p[i] for i in range(len(evs)) if prov(i, "grounded")),
            "noop": sum(p[i] for i in range(len(evs)) if evs[i].action.operation in NOOP)}


def e_prior(e):
    v = (e.extras or {}).get("prior_logp")
    return float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else -1e9


def prior_of(evs):
    vals = [(e.extras or {}).get("prior_logp") for e in evs]
    known = [float(v) for v, e in zip(vals, evs) if e.feasible and isinstance(v, (int, float))]
    lo = min(known) if known else 0.0
    return [float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else lo for v in vals]


def eb_strength(decs, grid):
    """log marginal likelihood of the generator's calls per class under DirMult(m p_s) for each m in grid."""
    out = {}
    for m in grid:
        ll = 0.0
        for _, d in decs:
            evs = [CandidateEvaluation.from_dict(c) for c in d["candidates"]]
            feas = [bool(e.feasible) for e in evs]
            ps, _ = prior_distribution(prior_of(evs), feas, [e.action for e in evs], pool="classes")
            pc, nc = {}, {}
            for e, p, f in zip(evs, ps, feas):
                if not f:
                    continue
                k = _class_key(e.action)
                pc[k] = pc.get(k, 0.0) + p
                nc[k] = nc.get(k, 0) + (1 if _generated(e.action) else 0)
            N = sum(nc.values())
            if N == 0:
                continue
            ll += math.lgamma(m) - math.lgamma(m + N)
            for k in pc:
                a = max(m * pc[k], 1e-12)
                ll += math.lgamma(a + nc[k]) - math.lgamma(a)
        out[m] = ll
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--strength", default="0.5,1,2,4")
    ap.add_argument("--follow", default="1,0")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    decs = load(a.run)
    variants = [("flat", 1.0), ("classes", 1.0)] + [("generated", float(m)) for m in a.strength.split(",")]
    follows = [float(t) for t in a.follow.split(",")]
    rows = {}
    rec = {"chosen": [], "alpha": []}
    for _, d in decs:
        evs = [CandidateEvaluation.from_dict(c) for c in d["candidates"]]
        i = d["chosen_index"]
        rec["chosen"].append(stats([1.0 if j == i else 0.0 for j in range(len(evs))], evs))
        la = ((d.get("diagnostics") or {}).get("selection") or {}).get("la") or {}
        rec["alpha"].append(float(la.get("kl") or 0.0))
    for pool, m in variants:
        for t in follows:
            acc = []
            for _, d in decs:
                evs = [CandidateEvaluation.from_dict(c) for c in d["candidates"]]
                feas = [bool(e.feasible) for e in evs]
                p0, _ = prior_distribution(prior_of(evs), feas, [e.action for e in evs], pool=pool, strength=m,
                                           temperature=a.temperature)
                acc.append(stats(floor(sharpen(p0, t), feas, a.eps), evs))
            rows[f"{pool}{'' if pool != 'generated' else f' m={m:g}'} follow_t={t:g}"] = acc
    n = len(decs)

    def mean(acc, k):
        v = [x[k] for x in acc if x[k] is not None]
        return sum(v) / len(v) if v else float("nan")
    keys = ["generated", "top_generated", "walker", "grounded", "noop"]
    print(f"{n} decisions; recorded KL mean {sum(rec['alpha']) / n:.2g}")
    print(f"{'variant':34s} " + " ".join(f"{k:>13s}" for k in keys))
    print(f"{'recorded choice (OC as run)':34s} " + " ".join(f"{mean(rec['chosen'], k):13.3f}" for k in keys))
    for name, acc in rows.items():
        print(f"{name:34s} " + " ".join(f"{mean(acc, k):13.3f}" for k in keys))
    ll = eb_strength(decs, [0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 64, 256])
    best = max(ll, key=ll.get)
    print("empirical-Bayes strength m (log marginal likelihood):", {k: round(v, 2) for k, v in ll.items()},
          "max at", best)
    if a.json:
        json.dump({"n": n, "recorded": rec, "variants": rows, "eb": ll}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
