#!/usr/bin/env python
"""Pilot read-out of intake runs (VALIDATION worlds) with the L1-A2 statistics (crucible6.evalx.l1a2.decide:
hierarchical bootstrap over seeds x worlds, minimum effects net chem 25 / survival 10, Holm over the 4 tests) plus the
fraction of the Track D ceiling and learning-curve checkpoints. A pilot read-out is not a registered decision.

    python crucible6/scripts/intake_report.py RUN_DIR [--ceiling-json trackD_L0.json] [--out report.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import l1_common as C  # noqa: F401  (sys.path)
import numpy as np

from crucible6.evalx import l1a2


def load_evals(run: Path, arm_names=("trained", "random", "frozen")):
    evals = {}
    for arm in arm_names:
        files = sorted(run.glob(f"eval/{arm}_seed*.npz"))
        evals[arm] = [{("ep_net_chem" if k == "ep_chem_net" else k): v for k, v in np.load(f).items()} for f in files]
    z = np.load(run / "eval" / "wait_only.npz")
    evals["wait_only"] = [{("ep_net_chem" if k == "ep_chem_net" else k): v for k, v in z.items()}]
    return evals


def curve_points(run: Path, n_points: int = 10):
    out = {}
    for f in sorted(run.glob("seed*/curve.json")):
        rows = json.loads(f.read_text())
        pts = []
        for i in range(n_points):
            w = rows[i * len(rows) // n_points:(i + 1) * len(rows) // n_points]

            def m(k):
                v = [(r[k], r["episodes"]) for r in w if r.get(k) is not None and r.get("episodes", 0) > 0]
                return float(sum(a * b for a, b in v) / max(sum(b for _, b in v), 1)) if v else None
            h = np.sum([r["action_hist"] for r in w], 0)
            pts.append({"agent_steps": w[-1]["agent_steps"], "ep_chem_net": m("ep_chem_net"), "ep_len": m("ep_len"),
                        "ep_react_ok": m("ep_react_ok"), "entropy": float(np.mean([r["entropy"] for r in w])),
                        "wait_frac": float(h[0] / max(h.sum(), 1))})
        out[f.parent.name] = pts
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ceiling-json", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run = Path(a.run)
    evals = load_evals(run)
    scores = l1a2.scores_from_evals(evals, metrics=("ep_net_chem", "ep_len"))
    dec = l1a2.decide(scores, candidate="trained")
    means = {arm: {m: float(np.mean(scores[m][arm])) for m in scores} for arm in evals}
    rep = {"run": str(run), "manifest": json.loads((run / "manifest.json").read_text()).get("experiment"),
           "seeds": len(evals["trained"]), "means": means,
           "l1a2_pilot_readout": {"verdict": dec["verdict"],
                                  "tests": {k: {kk: t[kk] for kk in ("delta", "margin", "ci95", "p_holm", "pass",
                                                                     "per_candidate_seed_delta")}
                                            for k, t in dec["tests"].items()}},
           "curves": curve_points(run)}
    if a.ceiling_json:
        c = json.loads(Path(a.ceiling_json).read_text())["oracle"]
        rep["trackD_ceiling"] = {"ep_chem_net": c["ep_chem_net"], "ep_len": c["ep_len"]}
        rep["fraction_of_ceiling_net_chem"] = means["trained"]["ep_net_chem"] / c["ep_chem_net"]
    txt = json.dumps(rep, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
