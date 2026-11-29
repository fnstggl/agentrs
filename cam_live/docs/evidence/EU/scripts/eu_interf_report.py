"""EU adapter interference, step 4: per family, how far each adapter variant moves the backbone prior pi0 (softmax
of the prior scores over the candidate set, as rule backbone_prior reads it, novelty term excluded) from the base
model's, and the workshop's expected quality of pi0 (hidden mechanics: expected units / oracle, no rate limit).

usage: eu_interf_report.py SCORE.json [SCORE2.json ...] > table"""
import json
import math
import random
import sys


def fam_of(r):
    oid = r.get("objective_id") or ""
    if "-HMX-" in oid:
        return "HMX"
    for f in ("PLANDOC", "PLANWEB", "PLAN", "MECH", "SW", "WEBFACT", "CU"):
        if f"-{f}-" in oid:
            return f
    return r.get("family") or oid


def softmax(x):
    m = max(x)
    e = [math.exp(v - m) for v in x]
    s = sum(e)
    return [v / s for v in e]


def kl(p, q):
    return sum(a * (math.log(max(a, 1e-300)) - math.log(max(b, 1e-300))) for a, b in zip(p, q) if a > 0)


def quality_fn():
    import os
    from cam_live.eval.workshop import expected_units, mechanics
    mech = mechanics(int(os.environ.get("EU_WORLD", "0")))
    oracle = max(expected_units(m) for m in mech.values())

    def q(a):
        if a.get("operation") != "workshop.run":
            return 0.0
        args = a.get("arguments") or {}
        m = mech.get((args.get("station"), args.get("recipe")))
        return 0.0 if m is None else expected_units(m) / oracle
    return q


def boot(xs, n=2000, seed=0):
    if len(xs) < 2:
        return (float("nan"), float("nan"))
    r = random.Random(seed)
    ms = sorted(sum(r.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n)]


def main():
    rows = []
    for p in sys.argv[1:]:
        rows += json.load(open(p))["rows"]
    q = quality_fn()
    by = {}
    for r in rows:
        if len(r["actions"]) < 2:
            continue
        f = fam_of(r)
        base = softmax(r["scores"]["base"])
        ib = max(range(len(base)), key=lambda i: base[i])
        qs = [q(a) for a in r["actions"]] if f == "HMX" else None
        for k, sc in r["scores"].items():
            p = softmax(sc)
            d = by.setdefault((f, k), {"kl": [], "flip": [], "p_top_base": [], "pmax": [], "quality": [], "p_nonrun": []})
            d["p_nonrun"].append(sum(pi for pi, a in zip(p, r["actions"]) if a.get("operation") != "workshop.run"))
            d["kl"].append(kl(base, p))
            d["flip"].append(float(max(range(len(p)), key=lambda i: p[i]) != ib))
            d["p_top_base"].append(p[ib])
            d["pmax"].append(max(p))
            if qs is not None:
                d["quality"].append(sum(a * b for a, b in zip(p, qs)))
    out = {}
    print("| family | variant | n | KL(base||variant) mean [95% CI] | argmax changed | P(base's top) | max P | "
          "expected quality (HMX) | P(non-run) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (f, k) in sorted(by, key=lambda t: (t[0], t[1] != "base", t[1])):
        d = by[(f, k)]
        n = len(d["kl"])
        mk = sum(d["kl"]) / n
        lo, hi = boot(d["kl"])
        qv = (sum(d["quality"]) / len(d["quality"])) if d["quality"] else float("nan")
        pnr = sum(d["p_nonrun"]) / n
        out[f"{f}|{k}"] = {"n": n, "kl": mk, "kl_ci": [lo, hi], "flip": sum(d["flip"]) / n, "p_nonrun": pnr,
                           "p_top_base": sum(d["p_top_base"]) / n, "pmax": sum(d["pmax"]) / n, "quality": qv}
        print(f"| {f} | {k} | {n} | {mk:.4f} [{lo:.4f}, {hi:.4f}] | {sum(d['flip']) / n:.2f} | "
              f"{sum(d['p_top_base']) / n:.3f} | {sum(d['pmax']) / n:.3f} | {qv:.3f} | {pnr:.3f} |")
    print(json.dumps(out), file=sys.stderr)


if __name__ == "__main__":
    main()
