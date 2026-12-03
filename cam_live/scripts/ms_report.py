"""Report of the multiscale strategic experiment (docs/MULTISCALE.md; driver scripts/ms_accept.sh).

    python ms_report.py DIR [--arms L,MS0,MS] [--prefix learn] [--seeds 0,1] [--json OUT]

Reads DIR/<prefix>_<arm>_s<seed>.json (eval.servicelab run, family SLS). Per arm: objectives achieved, discounted
verified return, decisions to achieve, strategic measures (route switches, time on ineffective routes, after they
were adequately tested, premature abandonment of a working platform deployment, adaptation vs replacement after an
execution failure on a working route, latency of adopting a newly available bundle) - overall, by validation case,
and early vs late objectives. Paired differences against the first arm (same objective, seed and position) with a
bootstrap 95 % interval and a sign-flip permutation p-value (two-sided).
"""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple


def load(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def rows_of(res: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for i, o in enumerate(res.get("objectives", [])):
        sl = o.get("servicelab") or {}
        st = o.get("strategic") or {}
        eff = st.get("effective") or {}
        ms = (o.get("ms") or {}).get("decisions") or []
        feat = str(o.get("feature", ""))
        cases = []
        if eff.get("platform") and not eff.get("marketplace"):
            cases.append("persist")                   # a delayed-payoff route is the best way
        if not eff.get("marketplace") or not eff.get("platform"):
            cases.append("ineffective")               # at least one tempting route does not work here
        if eff.get("marketplace") or True:
            cases.append("execution")                 # execution failures on working routes (measured where they occur)
        if eff.get("bundle"):
            cases.append("superior")                  # a better route appears mid-objective
        out.append({"i": i, "feature": feat, "error": o.get("error"), "achieved": bool(sl.get("achieved")),
                    "ret": float(sl.get("discounted_return") or 0.0), "n": int(sl.get("n_actions") or 0),
                    "dta": sl.get("decisions_to_achieve"), "switches": st.get("switches_before_achieved", 0),
                    "wasted": st.get("wasted_ineffective", 0), "wasted_tested": st.get("wasted_after_tested", 0),
                    "abandoned": st.get("platform_abandoned", 0), "adapt": st.get("adapt_after_failure", 0),
                    "replace": st.get("replace_after_failure", 0), "bundle_lat": st.get("bundle_latency"),
                    "bundle_at": st.get("bundle_at"), "delivered_by": st.get("delivered_by"),
                    "routes": st.get("routes"), "cases": cases, "eff": eff,
                    "authority": (o.get("ms_state") or {}).get("authority"),
                    "lcl_alpha": (o.get("lcl_state") or {}).get("alpha"),
                    "kinds": [d.get("kind") for d in ms]})
    return out


def mean(xs: Sequence[float]) -> Optional[float]:
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def paired(a: Sequence[float], b: Sequence[float], seed: int = 0, n: int = 4000) -> Dict[str, Any]:
    """b - a over pairs: mean, bootstrap 95 % interval, sign-flip permutation p (two-sided)."""
    d = [float(y) - float(x) for x, y in zip(a, b) if x is not None and y is not None]
    if not d:
        return {"n": 0}
    m = sum(d) / len(d)
    r = random.Random(seed)
    boots = sorted(sum(r.choice(d) for _ in d) / len(d) for _ in range(n))
    lo, hi = boots[int(0.025 * n)], boots[int(0.975 * n) - 1]
    nz = [x for x in d if abs(x) > 1e-12]
    if len(nz) <= 16:
        import itertools
        tot = 0
        ext = 0
        for signs in itertools.product((1, -1), repeat=len(nz)):
            tot += 1
            if abs(sum(s * x for s, x in zip(signs, nz))) >= abs(sum(nz)) - 1e-12:
                ext += 1
        p = ext / tot if tot else 1.0
    else:
        ext = 0
        for _ in range(n):
            if abs(sum(x * (1 if r.random() < 0.5 else -1) for x in nz)) >= abs(sum(nz)) - 1e-12:
                ext += 1
        p = (ext + 1) / (n + 1)
    return {"n": len(d), "diff": m, "ci": [lo, hi], "p": p, "higher": sum(1 for x in d if x > 1e-12),
            "lower": sum(1 for x in d if x < -1e-12)}


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [r for r in rows if not r.get("error")]
    out = {"objectives": len(rows), "errors": len(rows) - len(ok),
           "achieved": sum(r["achieved"] for r in ok), "return": mean([r["ret"] for r in ok]),
           "decisions_to_achieve": mean([r["dta"] for r in ok if r["dta"] is not None]),
           "switches": mean([r["switches"] for r in ok]), "wasted_ineffective": mean([r["wasted"] for r in ok]),
           "wasted_after_tested": mean([r["wasted_tested"] for r in ok]),
           "platform_abandoned": sum(r["abandoned"] for r in ok),
           "adapt_after_failure": sum(r["adapt"] for r in ok), "replace_after_failure": sum(r["replace"] for r in ok)}
    tot = out["adapt_after_failure"] + out["replace_after_failure"]
    out["adapt_share"] = out["adapt_after_failure"] / tot if tot else None
    b = [r for r in ok if r["bundle_at"] is not None]
    out["bundle_objectives"] = len(b)
    out["bundle_adopted"] = sum(1 for r in b if r["bundle_lat"] is not None)
    out["bundle_latency"] = mean([r["bundle_lat"] for r in b if r["bundle_lat"] is not None])
    per = [r for r in ok if "persist" in r["cases"]]
    out["persist_objectives"] = len(per)
    out["persist_achieved"] = sum(r["achieved"] for r in per)
    out["persist_by_platform"] = sum(1 for r in per if r["delivered_by"] == "platform")
    out["persist_return"] = mean([r["ret"] for r in per])
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--arms", default="L,MS0,MS")
    ap.add_argument("--prefix", default="learn")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--json", default="")
    ap.add_argument("--tag", default="", help="run-name suffix of a condition (e.g. _procr)")
    a = ap.parse_args(argv)
    arms = [x for x in a.arms.split(",") if x]
    seeds = [int(x) for x in a.seeds.split(",") if x != ""]
    data: Dict[str, List[Dict[str, Any]]] = {}
    for arm in arms:
        rows = []
        for s in seeds:
            res = load(os.path.join(a.dir, f"{a.prefix}_{arm}_s{s}{a.tag}.json"))
            if res is None:
                continue
            for r in rows_of(res):
                r["seed"] = s
                rows.append(r)
        data[arm] = rows
    rep: Dict[str, Any] = {"dir": a.dir, "prefix": a.prefix, "arms": {}, "paired": {}, "halves": {}}
    for arm, rows in data.items():
        rep["arms"][arm] = summarise(rows)
        n = len(rows)
        if n >= 4:
            h = n // 2 if len(seeds) == 1 else None
            if h is not None:
                rep["halves"][arm] = {"early": summarise(rows[:h]), "late": summarise(rows[h:])}
    base = arms[0]
    key = lambda r: (r["seed"], r["i"])                                                     # noqa: E731
    for arm in arms[1:]:
        A = {key(r): r for r in data.get(base, []) if not r.get("error")}
        B = {key(r): r for r in data.get(arm, []) if not r.get("error")}
        ks = sorted(set(A) & set(B))
        rep["paired"][f"{arm}-{base}"] = {
            "return": paired([A[k]["ret"] for k in ks], [B[k]["ret"] for k in ks]),
            "achieved": paired([float(A[k]["achieved"]) for k in ks], [float(B[k]["achieved"]) for k in ks]),
            "wasted_ineffective": paired([A[k]["wasted"] for k in ks], [B[k]["wasted"] for k in ks]),
            "switches": paired([A[k]["switches"] for k in ks], [B[k]["switches"] for k in ks])}
    if "MS" in data and "MS0" in data:
        A = {key(r): r for r in data["MS0"] if not r.get("error")}
        B = {key(r): r for r in data["MS"] if not r.get("error")}
        ks = sorted(set(A) & set(B))
        rep["paired"]["MS-MS0"] = {"return": paired([A[k]["ret"] for k in ks], [B[k]["ret"] for k in ks]),
                                   "achieved": paired([float(A[k]["achieved"]) for k in ks],
                                                      [float(B[k]["achieved"]) for k in ks]),
                                   "wasted_ineffective": paired([A[k]["wasted"] for k in ks],
                                                                [B[k]["wasted"] for k in ks])}
    rep["per_objective"] = {arm: [{k: r[k] for k in ("seed", "i", "feature", "achieved", "ret", "dta", "routes",
                                                     "delivered_by", "wasted", "abandoned", "adapt", "replace",
                                                     "bundle_lat", "authority", "error")} for r in rows]
                            for arm, rows in data.items()}
    txt = json.dumps(rep, indent=1, default=lambda x: round(x, 4) if isinstance(x, float) else str(x))
    if a.json:
        with open(a.json, "w") as f:
            f.write(txt)
    # compact table
    print(f"{'arm':5} {'ach':>7} {'ret':>6} {'dta':>5} {'sw':>5} {'waste':>6} {'w_tst':>6} {'aband':>5} {'adapt':>6} "
          f"{'bundle':>8} {'persist':>9}")
    for arm, s in rep["arms"].items():
        f = lambda v, d=3: "-" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))   # noqa: E731
        print(f"{arm:5} {s['achieved']:>3}/{s['objectives']:<3} {f(s['return']):>6} {f(s['decisions_to_achieve'], 1):>5}"
              f" {f(s['switches'], 2):>5} {f(s['wasted_ineffective'], 2):>6} {f(s['wasted_after_tested'], 2):>6}"
              f" {s['platform_abandoned']:>5} {f(s['adapt_share'], 2):>6} {s['bundle_adopted']}/{s['bundle_objectives']}"
              f"@{f(s['bundle_latency'], 1)} {s['persist_achieved']}/{s['persist_objectives']}"
              f"({s['persist_by_platform']}p)")
    for k, v in rep["paired"].items():
        r = v["return"]
        if r.get("n"):
            print(f"{k}: return {r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] p {r['p']:.3f} "
                  f"(higher {r['higher']}, lower {r['lower']}, n {r['n']}); achieved {v['achieved']['diff']:+.3f} "
                  f"(p {v['achieved']['p']:.3f}); wasted {v['wasted_ineffective']['diff']:+.2f} "
                  f"(p {v['wasted_ineffective']['p']:.3f})")
    for arm, h in rep["halves"].items():
        print(f"{arm} early: ach {h['early']['achieved']}/{h['early']['objectives']} ret {h['early']['return']:.3f}"
              f" | late: ach {h['late']['achieved']}/{h['late']['objectives']} ret {h['late']['return']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
