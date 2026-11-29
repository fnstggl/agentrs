"""LC report: per-arm measures and paired contrasts over worlds from lc_cycle.py run directories.

    python lc_report.py ROOT [--pairs L:NL,L:R,...] [--from-obj 1] [--out ROOT/report]

ROOT/<phase>/<arm>/w<world>/{summary.json,decisions.jsonl}; an arm is identified by "<phase>/<arm>". Measures per
(run, objective): achieved, discounted return of the objective's verified rewards, decisions used, share of the
acceptance checks passing at the end; per decision (evaluation only, the oracle's): the mass the executed
distribution puts on the actions that make progress (``mass_good``), the same under the backbone prior
(``mass0_good``), whether the chosen action made progress, the AUC of CAM's Q over the candidates against the oracle's
labels; the prequential log-loss of the outcome head on the executed action's result class; authority (beta, gate).
Paired contrasts: per world the mean over objectives (>= --from-obj), then the mean over worlds with a cluster
bootstrap 95 % interval (worlds resampled) and an exact sign-flip permutation p-value."""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import os
import random
import sys
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


def load_run(d: str) -> Optional[Dict[str, Any]]:
    sp = os.path.join(d, "summary.json")
    if not os.path.exists(sp):
        return None
    s = json.load(open(sp))
    rows = [json.loads(x) for x in open(os.path.join(d, "decisions.jsonl")) if x.strip()]
    return {"summary": s, "rows": rows}


def per_objective(run: Dict[str, Any], gamma: float = 0.9) -> List[Dict[str, Any]]:
    from cam_live.predict.lc import outcome_class
    out = []
    rows = run["rows"]
    n_cls = int(run["summary"]["lc"].get("n_outcome_classes", 8))
    for s in run["summary"]["summary"]:
        k = s["obj"]
        rr = [r for r in rows if r["obj"] == k]
        ll = []
        for r in rr:
            c = outcome_class(r["status"], r["fc"], n_cls)
            p = max(1e-6, float(r["p_class"][c]))
            ll.append(-math.log(p))
        aucs = [r["eval"]["q_auc"] for r in rr if r["eval"]["q_auc"] is not None]
        exp_rows = [r for r in rr if not r.get("experiment")]
        out.append({
            "obj": k, "feature": s["feature"], "achieved": float(s["achieved"]), "return": float(s.get("return", 0.0)),
            "decisions": s["decisions"], "share": float(s.get("share", 0.0)),
            "to_goal": s["to_goal"] if s["to_goal"] is not None else 21,
            "mass_good": mean([r["eval"]["mass_good"] for r in rr]),
            "mass_good_exploit": mean([r["eval"]["mass_good"] for r in exp_rows]),
            "mass0_good": mean([r["eval"]["mass0_good"] for r in rr]),
            "lift": mean([r["eval"]["mass_good"] - r["eval"]["mass0_good"] for r in rr]),       # same state: pi - pi0
            "lift_exploit": mean([r["eval"]["mass_good"] - r["eval"]["mass0_good"] for r in exp_rows]),
            "chosen_good": mean([float(r["eval"]["chosen_good"]) for r in rr]),
            "good_exp": mean([float(r["eval"]["chosen_good"]) for r in rr if r.get("experiment")]),
            "good_exploit": mean([float(r["eval"]["chosen_good"]) for r in exp_rows]),
            "q_auc": mean(aucs), "outcome_ll": mean(ll), "beta": mean([r["beta"] for r in rr]),
            "glm_auc": mean([r["eval"].get("glm_auc") for r in rr]),
            "gate_end": s.get("gate"), "sens": mean([r["sens"] for r in rr if r.get("sens") == r.get("sens")]),
            "argmax_changed": mean([float(max(range(len(r["p"])), key=r["p"].__getitem__)       # exploit decisions
                                          != max(range(len(r["p0"])), key=r["p0"].__getitem__)) for r in exp_rows]),
            "experiments": mean([float(bool(r.get("experiment"))) for r in rr]),
        })
    return out


def mean(xs: Sequence[float]) -> Optional[float]:
    xs = [x for x in xs if x is not None and x == x]
    return sum(xs) / len(xs) if xs else None


def boot_ci(diffs: Sequence[float], n: int = 10000, seed: int = 0) -> List[float]:
    rng = random.Random(seed)
    k = len(diffs)
    ms = sorted(sum(rng.choice(diffs) for _ in range(k)) / k for _ in range(n))
    return [ms[int(0.025 * n)], ms[int(0.975 * n) - 1]]


def signflip_p(diffs: Sequence[float]) -> float:
    k = len(diffs)
    obs = abs(sum(diffs))
    if k > 16:
        rng = random.Random(0)
        hits = sum(abs(sum(d * rng.choice((-1, 1)) for d in diffs)) >= obs - 1e-12 for _ in range(20000))
        return hits / 20000
    hits = 0
    for signs in itertools.product((-1, 1), repeat=k):
        hits += abs(sum(d * s for d, s in zip(diffs, signs))) >= obs - 1e-12
    return hits / 2 ** k


METRICS = ["achieved", "return", "to_goal", "share", "mass_good", "lift", "chosen_good", "good_exp", "good_exploit",
           "q_auc", "glm_auc", "outcome_ll", "beta", "argmax_changed"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--pairs", default="")
    ap.add_argument("--from-obj", type=int, default=0)
    ap.add_argument("--to-obj", type=int, default=99)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    for sp in sorted(glob.glob(os.path.join(a.root, "*", "*", "w*", "summary.json"))):
        d = os.path.dirname(sp)
        arm = os.path.relpath(os.path.dirname(d), a.root)
        w = int(os.path.basename(d)[1:])
        r = load_run(d)
        if r:
            runs.setdefault(arm, {})[w] = per_objective(r)
    report: Dict[str, Any] = {"arms": {}, "curves": {}, "pairs": {}}
    lines = [f"# LC report ({a.root}; objectives {a.from_obj}..{a.to_obj})", ""]
    lines.append("| arm | worlds | " + " | ".join(METRICS) + " |")
    lines.append("|---|---:|" + "---:|" * len(METRICS))
    for arm in sorted(runs):
        objs = [o for w in runs[arm].values() for o in w if a.from_obj <= o["obj"] <= a.to_obj]
        agg = {m: mean([o[m] for o in objs]) for m in METRICS}
        report["arms"][arm] = {"worlds": sorted(runs[arm]), **agg}
        lines.append(f"| {arm} | {len(runs[arm])} | " + " | ".join("-" if agg[m] is None else f"{agg[m]:.3f}"
                                                                   for m in METRICS) + " |")
        K = max(o["obj"] for o in objs) + 1 if objs else 0
        report["curves"][arm] = {m: [mean([o[m] for w in runs[arm].values() for o in w if o["obj"] == k])
                                     for k in range(K)] for m in ("achieved", "return", "mass_good", "lift", "q_auc",
                                                                  "beta", "outcome_ll", "to_goal", "chosen_good",
                                                                  "good_exploit", "glm_auc")}
    lines += ["", "## Learning curves (mean over worlds, by objective index)", ""]
    for arm, c in sorted(report["curves"].items()):
        for m in ("achieved", "return", "chosen_good", "good_exploit", "lift", "q_auc", "glm_auc", "beta"):
            lines.append(f"- {arm} {m}: " + " ".join("-" if x is None else f"{x:.2f}" for x in c[m]))
    lines += ["", "## Paired contrasts (per-world means, worlds resampled)", ""]
    lines.append("| X - Y | worlds | metric | mean diff | 95 % CI | sign-flip p | X | Y |")
    lines.append("|---|---:|---|---:|---|---:|---:|---:|")
    for pr in [p for p in a.pairs.split(",") if p]:
        x, y = pr.split(":")
        if x not in runs or y not in runs:
            continue
        ws = sorted(set(runs[x]) & set(runs[y]))
        res = {}
        for m in ("achieved", "return", "to_goal", "mass_good", "chosen_good", "good_exp", "good_exploit", "q_auc",
                  "glm_auc", "outcome_ll", "beta"):
            diffs, xs, ys = [], [], []
            for w in ws:
                ox = {o["obj"]: o for o in runs[x][w] if a.from_obj <= o["obj"] <= a.to_obj}
                oy = {o["obj"]: o for o in runs[y][w] if a.from_obj <= o["obj"] <= a.to_obj}
                ks = [k for k in ox if k in oy and ox[k][m] is not None and oy[k][m] is not None]
                if not ks:
                    continue
                mx = sum(ox[k][m] for k in ks) / len(ks)
                my = sum(oy[k][m] for k in ks) / len(ks)
                diffs.append(mx - my)
                xs.append(mx)
                ys.append(my)
            if len(diffs) < 2:
                continue
            md = sum(diffs) / len(diffs)
            ci = boot_ci(diffs)
            p = signflip_p(diffs)
            res[m] = {"diff": md, "ci95": ci, "p": p, "n_worlds": len(diffs), "x": mean(xs), "y": mean(ys),
                      "per_world": diffs}
            lines.append(f"| {x} - {y} | {len(diffs)} | {m} | {md:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | {p:.3f} | "
                         f"{mean(xs):.3f} | {mean(ys):.3f} |")
        report["pairs"][pr] = res
    out = a.out or os.path.join(a.root, "report")
    json.dump(report, open(out + ".json", "w"), indent=1)
    open(out + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
