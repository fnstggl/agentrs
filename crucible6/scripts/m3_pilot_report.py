#!/usr/bin/env python
"""Aggregate the M3 pilot runs (validation worlds; never evidence): training curves, task metric per condition with
seed x world hierarchical bootstrap CIs (evalx.stats), communication read-outs, and the L3 template applied to the
pilot data (evalx.comm.decision.evaluate_l3) as a dry run of the proposed rule.

    m3_pilot_report.py --runs /workspace/crucible6-runs/m3-pilots/runs --ckpt final --out report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from crucible6.evalx import stats
from crucible6.evalx.comm import decision


def load(runs: Path, ckpt: str):
    out = {}
    for d in sorted(p for p in runs.iterdir() if p.is_dir()):
        f = d / f"eval_{ckpt}.json"
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else None
        if meta is None:
            continue
        curve = [json.loads(x) for x in (d / "curve.jsonl").read_text().splitlines()] if (d / "curve.jsonl").exists() \
            else []
        out[d.name] = {"meta": meta, "eval": json.loads(f.read_text()) if f.exists() else None, "curve": curve}
    return out


def curve_summary(curve, n_win=10):
    if not curve:
        return []
    U = len(curve)
    edges = np.linspace(0, U, n_win + 1).astype(int)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = curve[a:b]
        chem = sum(r.get("stats/ep_chem_net_sum", 0.0) for r in seg)
        nw = sum(r.get("stats/n_world_ep", 0.0) for r in seg)
        na = sum(r.get("stats/n_agent_ep", 0.0) for r in seg)
        ln = sum(r.get("stats/ep_len_sum", 0.0) for r in seg)
        ent = np.mean([np.mean([v for k, v in r.items() if k.endswith("/entropy_sym")] or [np.nan]) for r in seg])
        rows.append({"update": int(b), "team_chem_per_world_ep": chem / max(nw, 1.0),
                     "agent_ep_len": ln / max(na, 1.0), "sym_entropy": float(ent)})
    return rows


def Y(ev, cond):
    """[W] mean over evaluation episodes of the team net chem per world."""
    return np.asarray(ev["conditions"][cond]["team_chem"], np.float64).mean(0)


def boot(diff_sw, seed=0, delta=0.0):
    r = stats.hierarchical_bootstrap(np.asarray(diff_sw, np.float64), 10_000, seed, delta=delta)
    return {"mean": r["mean"], "ci": [float(r["ci"][0]), float(r["ci"][1])], "p_one_sided": r["p_one_sided"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/workspace/crucible6-runs/m3-pilots/runs")
    ap.add_argument("--ckpt", default="final")
    ap.add_argument("--trackd", default="/workspace/crucible6-runs/m3-pilots/trackd")
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = load(Path(a.runs), a.ckpt)
    rep = {"runs": {}, "families": {}}
    for name, r in runs.items():
        m = r["meta"]
        row = {"family": m["family"], "level": m["level"], "arm": m["arm"], "seed": m["seed"],
               "updates_run": m.get("updates_run"), "agent_steps_run": m.get("agent_steps_run"),
               "wall_s": m.get("wall_s"), "curve": curve_summary(r["curve"])}
        if r["eval"]:
            ev = r["eval"]
            row["Y_mean"] = {c: float(Y(ev, c).mean()) for c in ev["conditions"]}
            row["survival_mean"] = {c: float(np.asarray(v["survival"], np.float64).mean())
                                    for c, v in ev["conditions"].items()}
            row["comm"] = {k: v for k, v in ev["comm"].items() if k != "cic_by_episode"}
            row["cic_by_episode"] = ev["comm"].get("cic_by_episode")
        rep["runs"][name] = row
    fams = sorted({r["meta"]["family"] for r in runs.values()})
    for fam in fams:
        by_arm = {}
        for name, r in sorted(runs.items()):
            if r["meta"]["family"] == fam and r["eval"]:
                by_arm.setdefault(r["meta"]["arm"], []).append(r)
        F = {"arms": {arm: [x["meta"]["seed"] for x in rs] for arm, rs in by_arm.items()}}
        ch = by_arm.get("channel", [])
        if ch:
            YC = {c: np.stack([Y(x["eval"], c) for x in ch]) for c in ("C0", "C1", "C2", "C3", "init", "random")}
            F["Y_channel"] = {c: float(v.mean()) for c, v in YC.items()}
            F["channel_C0_minus"] = {c: boot(YC["C0"] - YC[c], seed=i) for i, c in
                                     enumerate(("C1", "C2", "C3", "init", "random"))}
            cic = [[v for _, v in sorted((x["eval"]["comm"].get("cic_by_episode") or {}).items())] for x in ch]
            if all(cic) and len({len(c) for c in cic}) == 1:
                F["cic_channel"] = boot(np.asarray(cic), seed=99)
            nc = by_arm.get("nochannel", [])
            if nc:
                YN = {c: np.stack([Y(x["eval"], c) for x in nc]) for c in ("C0", "init", "random")}
                F["Y_nochannel"] = {c: float(v.mean()) for c, v in YN.items()}
                n = min(len(ch), len(nc))
                F["channel_C0_minus_nochannel_C0"] = boot(YC["C0"][:n] - YN["C0"][:n], seed=7)
                F["nochannel_C0_minus_init"] = boot(YN["C0"] - YN["init"], seed=8)
                if "cic_channel" in F:
                    rule = decision.l3_template(f"L3-pilot-{fam}", "team net chemical energy per world episode",
                                                delta_Y=a.delta, n_seeds_min=len(ch))
                    YY = {"C0": YC["C0"][:n], "C1": YC["C1"][:n], "C2": YC["C2"][:n], "C3": YC["C3"][:n],
                          "C5": YN["C0"][:n]}
                    F["l3_dry_run"] = decision.evaluate_l3(rule, YY, YC["init"][:n], np.asarray(cic)[:n],
                                                           {"mode": "independent", "n_learners": 2})
            sh = by_arm.get("shared", [])
            if sh:
                YS = {c: np.stack([Y(x["eval"], c) for x in sh]) for c in ("C0", "C1", "init", "random")}
                F["Y_shared_report_only"] = {c: float(v.mean()) for c, v in YS.items()}
        td = Path(a.trackd) / f"trackd_{fam}_L0.json"
        if td.exists():
            F["trackd_chemist_no_channel"] = json.loads(td.read_text())["team_chem_mean"]
        rep["families"][fam] = F
    Path(a.out).write_text(json.dumps(rep, indent=1, default=float))
    for fam, F in rep["families"].items():
        print(fam, json.dumps({k: v for k, v in F.items() if k not in ("l3_dry_run",)}, default=float)[:1500])


if __name__ == "__main__":
    main()
