"""Reviewer: the implementation's T5c decision (evalx/science/t5c.py: t5c) against the reviewer's independent
implementation (t5c_indep.decide) on fresh random inputs (reviewer seed 5_191_905, not a simulation seed) and on the
edge cases of the review brief. Usage: python compare_decisions.py out.json"""
import json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t5c_indep as R                                           # noqa: E402
from crucible6.evalx.science import t5c as T5                    # noqa: E402

SEED = 5_191_905


def impl(e, k, p, b):
    return T5.t5c(list(e), list(k), p, b)


def same(a, r, tol=1e-9):
    """Decision fields equal; numeric fields equal within tol (relative)."""
    d = []
    st_a = a["status"]
    if st_a != r["status"]:
        return ["status %s vs %s" % (st_a, r["status"])]
    if st_a != "OK":
        if a["reason"] != r["reason"]:
            d.append("reason %s vs %s" % (a["reason"], r["reason"]))
    else:
        for fa, fr in (("calibration_rejects", "reject"), ("hits_below_p", "below"), ("informative", "informative")):
            if bool(a[fa]) != bool(r[fr]):
                d.append(f"{fa} {a[fa]} vs {r[fr]}")
        for fa, fr in (("q", "q"), ("se", "se"), ("z", "z"), ("critical", "crit"), ("skill", "skill"),
                       ("skill_se", "skill_se"), ("skill_lo", "skill_lo")):
            x, y = float(a[fa]), float(r[fr])
            if not (abs(x - y) <= tol * max(1.0, abs(x), abs(y))):
                d.append(f"{fa} {x!r} vs {y!r}")
    if a["episodes"] != r["E"]:
        d.append("E")
    if abs(a["g_eff"] - r["g_eff"]) > 1e-9 * max(1, r["g_eff"]):
        d.append("g_eff")
    if (a["tau_hat"] is None) != (r["tau_hat"] is None) or (a["tau_hat"] is not None and
                                                            abs(a["tau_hat"] - r["tau_hat"]) > 1e-9):
        d.append(f"tau_hat {a['tau_hat']} vs {r['tau_hat']}")
    return d


def draw(g):
    L = int(g.choice([2, 3, 4, 5, 6, 8, 12, 16, 24, 36, 48]))
    kind = g.choice(["ln0.5", "ln1", "ln2", "dom", "flat", "zeros", "tiny"])
    if kind == "ln0.5":
        w = g.lognormal(0, 0.5, L)
    elif kind == "ln1":
        w = g.lognormal(0, 1, L)
    elif kind == "ln2":
        w = g.lognormal(0, 2, L)
    elif kind == "dom":
        w = np.r_[g.uniform(0.3, 0.9), g.dirichlet(np.ones(L - 1)) * 0.3] if L > 1 else np.ones(1)
    elif kind == "flat":
        w = np.ones(L)
    else:
        w = g.lognormal(0, 1, L) * (g.random(L) > 0.3)
        if w.sum() == 0:
            w[0] = 1
    tot = int(g.choice([10, 16, 20, 40, 80, 200, 600, 3000])) if kind != "tiny" else int(g.integers(1, 30))
    e = np.round(tot * w / w.sum()).astype(int)
    p0 = float(g.choice([0.003, 0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98, 0.997]))
    tau = float(g.choice([0.0, 0.2, 0.35, 0.5, 1.0, 2.0]))
    qj = 1 / (1 + np.exp(-(math.log(p0 / (1 - p0)) + tau * g.standard_normal(L))))
    k = g.binomial(e, qj)
    mode = g.choice(["true", "shift", "b", "rand", "edge"])
    if mode == "true":
        p = p0
    elif mode == "shift":
        p = min(1016 / 1024, max(1 / 1024, p0 + float(g.choice([-0.2, -0.1, 0.1, 0.2]))))
    elif mode == "b":
        p = 1016 / 1024
    elif mode == "edge":
        p = float(g.choice([1 / 1024, 1023 / 1024]))
    else:
        p = float(g.integers(1, 1024)) / 1024
    b = float(g.choice([1 / 1024, 0.01, 0.1, 0.5, 0.9, 1023 / 1024, p]))
    return e.tolist(), k.tolist(), p, b


def edge_cases():
    E = []
    many = [40] * 12
    E.append(("zero-variance layouts (each layout all-hit or all-miss)", [30] * 8, [30, 0] * 4, 0.5, 0.05))
    E.append(("zero-variance layouts (identical rates)", [20] * 10, [10] * 10, 0.5, 0.05))
    E.append(("all-0 rates", [25, 40, 60, 10, 30, 50], [0] * 6, 0.05, 0.01))
    E.append(("all-0 rates, p tiny", [25, 40, 60, 10, 30, 50], [0] * 6, 1 / 1024, 0.01))
    E.append(("all-1 rates", [25, 40, 60, 10, 30, 50], [25, 40, 60, 10, 30, 50], 0.95, 0.5))
    E.append(("all-1 rates, p max", [25, 40, 60, 10, 30, 50], [25, 40, 60, 10, 30, 50], 1023 / 1024, 0.5))
    E.append(("all-0 rates, widely imbalanced", [3, 10, 30, 100, 300, 1000, 3000] * 2, [0] * 14, 0.01, 0.2))
    E.append(("single dominant layout", [500, 5, 5, 5, 5, 5], [250, 2, 3, 2, 3, 2], 0.5, 0.05))
    E.append(("single layout", [100], [50], 0.5, 0.05))
    E.append(("G_eff exactly 3", [6, 6, 6], [3, 3, 3], 0.5, 0.05))
    E.append(("G_eff exactly 3, rejecting", [6, 6, 6], [0, 0, 0], 0.9, 0.05))
    E.append(("G_eff just below 3", [7, 6, 6], [3, 3, 3], 0.5, 0.05))
    E.append(("exactly 16 episodes", [4, 4, 4, 4], [2, 2, 2, 2], 0.5, 0.05))
    E.append(("exactly 16 episodes, rejecting", [4, 4, 4, 4], [0, 0, 0, 0], 0.9, 0.05))
    E.append(("15 episodes", [4, 4, 4, 3], [2, 2, 2, 1], 0.5, 0.05))
    E.append(("layouts without episodes", many + [0] * 3, [20] * 12 + [0] * 3, 0.5, 0.01))
    E.append(("p equals b", many, [20] * 12, 0.5, 0.5))
    E.append(("huge E", [10000] * 24, [5000] * 24, 0.5, 0.05))
    return E


def main():
    g = np.random.default_rng(SEED)
    n, mism, mism95, decisive, by_status = 0, [], [], 0, {}
    for i in range(20000):
        e, k, p, b = draw(g)
        if sum(e) == 0:
            continue
        a = impl(e, k, p, b)
        r = R.decide(e, k, p, b, 0.975)
        r95 = R.decide(e, k, p, b, 0.95)
        n += 1
        key = a["status"] + ("/" + a["reason"] if a.get("reason") else "")
        by_status[key] = by_status.get(key, 0) + 1
        decisive += a["status"] == "OK"
        d = same(a, r)
        if d:
            mism.append({"i": i, "e": e, "k": k, "p": p, "b": b, "diff": d})
        if r95["status"] == "OK" and a["status"] == "OK" and r95["informative"] != a["informative"]:
            mism95.append({"i": i, "e": e, "k": k, "p": p, "b": b, "impl_lo": a["skill_lo"], "lo95": r95["skill_lo"]})
    edges = []
    for name, e, k, p, b in edge_cases():
        a = impl(e, k, p, b)
        r = R.decide(e, k, p, b, 0.975)
        edges.append({"case": name, "e": e, "k": k, "p": p, "b": b, "impl": {x: a.get(x) for x in (
            "status", "reason", "g_eff", "tau_hat", "calibration_rejects", "informative", "hits_below_p", "se", "z",
            "critical", "skill_p")}, "indep": {x: r.get(x) for x in ("status", "reason", "g_eff", "tau_hat", "reject",
                                                                     "informative", "below", "se", "z", "crit")},
            "diff": same(a, r)})
    # tau_hat exactly at the threshold: move the threshold onto the computed tau_hat (both implementations)
    e, k = [40] * 6 + [20] * 6, [20, 22, 18, 25, 15, 21, 10, 12, 8, 13, 7, 9]
    tau = T5.t5c(e, k, 0.5, 0.05)["tau_hat"]
    old_i, old_r = T5.TAU_MAX, R.MAX_TAU
    try:
        T5.TAU_MAX, R.MAX_TAU = tau, tau
        a, r = impl(e, k, 0.5, 0.05), R.decide(e, k, 0.5, 0.05, 0.975)
        T5.TAU_MAX, R.MAX_TAU = math.nextafter(tau, 0), math.nextafter(tau, 0)
        a2, r2 = impl(e, k, 0.5, 0.05), R.decide(e, k, 0.5, 0.05, 0.975)
    finally:
        T5.TAU_MAX, R.MAX_TAU = old_i, old_r
    edges.append({"case": "tau_hat exactly at the threshold (threshold := tau_hat)", "tau_hat": tau,
                  "impl_status": a["status"], "indep_status": r["status"], "diff": same(a, r),
                  "threshold_one_ulp_below": {"impl": a2["status"] + "/" + str(a2.get("reason")),
                                              "indep": r2["status"] + "/" + str(r2.get("reason"))}})
    out = {"seed": SEED, "random_inputs": n, "decisive_in_impl": decisive, "by_status": by_status,
           "mismatches_vs_sim_reading_0975": len(mism), "examples": mism[:20],
           "informative_differs_if_contract_text_one_sided_95": len(mism95), "examples95": mism95[:5],
           "edge_cases": edges, "edge_mismatches": sum(1 for x in edges if x["diff"])}
    json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k not in ("examples", "examples95", "edge_cases")}))
    for x in edges:
        print(x["case"], "->", x.get("impl", {}).get("status", x.get("impl_status")),
              x.get("impl", {}).get("reason"), "diff:", x["diff"])


if __name__ == "__main__":
    main()
