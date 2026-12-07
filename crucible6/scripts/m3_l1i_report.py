#!/usr/bin/env python
"""L1i validation pilot read-out against the D6-39 readiness criteria (VALIDATION worlds only; never evidence).

    m3_l1i_report.py [--runs /workspace/crucible6-runs/m3-pilots/l1i] --out report.json

Per silence prior (sb0 / sb4), with C0 = channel-trained (intact delivery), C5 = no-channel-trained (receivers always
silent; same seeds, worlds, budget), Y = team net chemical energy per world episode (mean of 2 policy-sampling
repeats), on the 128 L1i validation worlds:
  (i)   no-channel arm Y >= 25 in every seed;
  (ii)  channel arm: per seed, C0 - C1 world-bootstrap CI95 lower bound > 0 AND C0 - C5 (seed-matched) > 0;
  (iii) CIC(channel-trained) - CIC(C5-trained) >= 1e-3 bits (mean over seeds; C6-COMM-1a).
Also: C0 - C1/C2/C3, C0 - C5, trained - init, hierarchical bootstrap CIs (seeds x worlds), per-seed tables, MI with
the world-level (cluster) null, silence fractions, and the MDE80 of the registered design (5 seeds x 128 worlds).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from crucible6.evalx import stats

CIC_MIN = 1e-3
Y_MIN = 25.0


def Y(ev, cond):
    return np.asarray(ev["conditions"][cond]["team_chem"], np.float64).mean(0)


def boot(d, seed=0):
    r = stats.hierarchical_bootstrap(np.atleast_2d(np.asarray(d, np.float64)), 10_000, seed)
    return {"mean": r["mean"], "ci": [float(r["ci"][0]), float(r["ci"][1])], "p_one_sided": r["p_one_sided"]}


def mde80(d, S=5, W=128):
    D = np.atleast_2d(np.asarray(d, np.float64))
    s_, w_ = D.shape
    m = D.mean()
    ms_s = w_ * ((D.mean(1) - m) ** 2).sum() / max(s_ - 1, 1)
    ms_w = s_ * ((D.mean(0) - m) ** 2).sum() / max(w_ - 1, 1)
    res = D - D.mean(1, keepdims=True) - D.mean(0, keepdims=True) + m
    ms_r = (res ** 2).sum() / max((s_ - 1) * (w_ - 1), 1)
    vs, vw = max((ms_s - ms_r) / w_, 0.0), max((ms_w - ms_r) / s_, 0.0)
    se = float(np.sqrt(vs / S + vw / W + ms_r / (S * W)))
    return {"se": se, "mde80": 2.8 * se, "var_seed": vs, "var_world": vw, "var_resid": ms_r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/workspace/crucible6-runs/m3-pilots/l1i")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = {}
    for d in sorted(Path(a.runs).iterdir()):
        if d.is_dir() and (d / "eval_final.json").exists():
            m = json.loads((d / "meta.json").read_text())
            runs[(m["arm"], int(round(float(m.get("silence_bias", 0.0)))), int(m["seed"]))] = {
                "dir": d.name, "meta": m, "eval": json.loads((d / "eval_final.json").read_text())}
    rep = {"criteria": {"i": f"no-channel Y >= {Y_MIN} in every seed",
                        "ii": "channel: per seed C0 - C1 CI95 lower bound > 0 AND C0 - C5 > 0",
                        "iii": f"CIC(channel) - CIC(C5) >= {CIC_MIN} bits (mean over seeds)"},
           "runs": {}, "priors": {}}
    for (arm, sb, s), r in sorted(runs.items()):
        ev, c = r["eval"], r["eval"]["comm"]
        rep["runs"][r["dir"]] = {
            "arm": arm, "silence_bias": sb, "seed": s, "updates_run": r["meta"].get("updates_run"),
            "Y": {k: float(Y(ev, k).mean()) for k in ev["conditions"]},
            "survival": float(np.asarray(ev["conditions"]["C0"]["survival"], np.float64).mean()),
            "silence_fraction": c.get("silence_fraction"), "H_M_bits": c.get("H_M_bits"),
            "cic": (c.get("cic") or {}).get("cic_mean"), "cic_init": (c.get("cic_init") or {}).get("cic_mean"),
            "flip_rate": (c.get("cic") or {}).get("flip_rate"),
            "mi": {k: {kk: v.get(kk) for kk in ("I", "I_over_HZ", "p", "null_mean", "null_p99", "null", "clusters", "exact") if kk in v}
                   for k, v in c.items() if k.startswith("mi_")}}
    for sb in sorted({k[1] for k in runs}):
        seeds = sorted({k[2] for k in runs if k[1] == sb and ("channel", sb, k[2]) in runs and
                        ("nochannel", sb, k[2]) in runs})
        if not seeds:
            continue
        ch = {s: runs[("channel", sb, s)]["eval"] for s in seeds}
        nc = {s: runs[("nochannel", sb, s)]["eval"] for s in seeds}
        P = {"seeds": seeds}
        P["Y_channel"] = {k: float(np.mean([Y(ch[s], k).mean() for s in seeds])) for k in ("C0", "C1", "C2", "C3",
                                                                                            "init", "random")}
        P["Y_nochannel"] = {k: float(np.mean([Y(nc[s], k).mean() for s in seeds])) for k in ("C0", "init", "random")}
        C0 = np.stack([Y(ch[s], "C0") for s in seeds])
        C5 = np.stack([Y(nc[s], "C0") for s in seeds])
        P["channel_C0_minus"] = {k: boot(C0 - np.stack([Y(ch[s], k) for s in seeds]), i)
                                 for i, k in enumerate(("C1", "C2", "C3", "init", "random"))}
        P["C0_minus_C5"] = boot(C0 - C5, 11)
        P["C5_minus_init"] = boot(C5 - np.stack([Y(nc[s], "init") for s in seeds]), 12)
        P["mde80_5x128"] = {"C0_minus_C1": mde80(C0 - np.stack([Y(ch[s], "C1") for s in seeds])),
                            "C0_minus_C5": mde80(C0 - C5)}
        per = {}
        for s in seeds:
            d1 = boot(Y(ch[s], "C0") - Y(ch[s], "C1"), 20 + s)
            per[f"s{s}"] = {"Y_C5": float(Y(nc[s], "C0").mean()), "Y_C0": float(Y(ch[s], "C0").mean()),
                            "C0_minus_C1": d1, "C0_minus_C5": float(Y(ch[s], "C0").mean() - Y(nc[s], "C0").mean()),
                            "cic_C0": (ch[s]["comm"].get("cic") or {}).get("cic_mean"),
                            "cic_C5": (nc[s]["comm"].get("cic") or {}).get("cic_mean")}
        P["per_seed"] = per
        ok_i = all(per[f"s{s}"]["Y_C5"] >= Y_MIN for s in seeds)
        ok_ii = all(per[f"s{s}"]["C0_minus_C1"]["ci"][0] > 0 and per[f"s{s}"]["C0_minus_C5"] > 0 for s in seeds)
        cic_ex = float(np.mean([(per[f"s{s}"]["cic_C0"] or 0.0) - (per[f"s{s}"]["cic_C5"] or 0.0) for s in seeds]))
        P["cic_excess_bits"] = cic_ex
        P["readiness"] = {"i": ok_i, "ii": ok_ii, "iii": bool(cic_ex >= CIC_MIN), "all": ok_i and ok_ii and cic_ex >= CIC_MIN}
        rep["priors"][f"sb{sb}"] = P
    Path(a.out).write_text(json.dumps(rep, indent=1, default=float))
    for k, P in rep["priors"].items():
        print(k, json.dumps({kk: P[kk] for kk in ("Y_channel", "Y_nochannel", "C0_minus_C5", "cic_excess_bits",
                                                  "readiness")}, default=float))
        for s, v in P["per_seed"].items():
            print("  ", s, json.dumps(v, default=float))


if __name__ == "__main__":
    main()
