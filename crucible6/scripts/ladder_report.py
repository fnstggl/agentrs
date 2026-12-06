#!/usr/bin/env python
"""Tables of the learnability ladder: per level, net chemical energy and survival of plain PPO, PPO+RND, random,
frozen, WAIT-only (pilot validation pools) and the Track D ceiling; paired-bootstrap CIs over worlds (1 seed:
indicative only). Writes /workspace/crucible6-runs/ladder/report.json and prints markdown tables.
"""
from __future__ import annotations

import json
from pathlib import Path

import l1_analyze as A

ROOT = Path("/workspace/crucible6-runs/ladder")
L1 = Path("/workspace/crucible6-runs/l1")
RUNS = {0: (ROOT / "L0-ppo_rnn-s0", ROOT / "L0-ppo_rnd-s0", "eval"),
        1: (ROOT / "L1-ppo_rnn-s0", ROOT / "L1-ppo_rnd-s0", "eval"),
        2: (ROOT / "L2-ppo_rnn-s0", ROOT / "L2-ppo_rnd-s0", "eval"),
        3: (L1 / "pilot2b-ent005-20261206-035947", L1 / "pilotB-rnd-int1-s0-20261206-044723", "eval_v2")}
METRICS = ("ep_chem_net", "ep_len")


def level_rows(level):
    plain, rnd, sub = RUNS[level]
    out = {}
    if not (plain / sub).exists():
        return None
    a = A.analyze(A.load([plain], eval_subdir=sub), metrics=METRICS, controls=("random", "frozen", "wait_only"))
    out["plain_ppo"] = {m: a["tests"][m]["means"]["trained"] for m in METRICS}
    for c in ("random", "frozen", "wait_only"):
        out[c] = {m: a["tests"][m]["means"][c] for m in METRICS}
    out["plain_ppo_ci"] = {m: {c: a["tests"][m][f"vs_{c}"]["ci95"] for c in ("random", "frozen", "wait_only")}
                           for m in METRICS}
    if (rnd / sub).exists():
        b = A.analyze(A.load([rnd], [plain], eval_subdir=sub), metrics=METRICS,
                      controls=("random", "frozen", "wait_only"))
        out["ppo_rnd"] = {m: b["tests"][m]["means"]["trained"] for m in METRICS}
        out["ppo_rnd_ci"] = {m: {c: b["tests"][m][f"vs_{c}"]["ci95"] for c in ("random", "frozen", "wait_only")}
                             for m in METRICS}
        out["rnd_vs_plain_ci"] = {m: b["vs_plain_ppo"]["tests"][m]["ci95"] for m in METRICS}
    td = ROOT / f"trackD_L{level}.json"
    if td.exists():
        t = json.loads(td.read_text())
        out["trackD_ceiling"] = {"ep_chem_net": t["oracle"]["ep_chem_net"], "ep_len": t["oracle"]["ep_len"],
                                 "worlds": t["worlds"]}
    return out


def fmt(x):
    return "-" if x is None else f"{x:.2f}" if abs(x) < 100 else f"{x:.0f}"


def main():
    rep = {}
    for L in (0, 1, 2, 3):
        rep[L] = level_rows(L)
    e = ROOT / "sanity_E.json"
    if e.exists():
        ev = json.loads(e.read_text())["eval_validation"]["trained_chem_reward"]
        rep["E_level0_chem_reward"] = {"ep_chem_net": ev["ep_chem_net"], "ep_len": ev["ep_len"],
                                       "ep_react_ok": ev["ep_react_ok"]}
    (ROOT / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    for L, r in rep.items():
        if not r or not isinstance(L, int):
            continue
        print(f"\n### Level {L}\n")
        print("| policy | net chemical energy | survival (ticks) |\n|---|---|---|")
        for k in ("plain_ppo", "ppo_rnd", "frozen", "random", "wait_only", "trackD_ceiling"):
            if k in r:
                print(f"| {k} | {fmt(r[k]['ep_chem_net'])} | {fmt(r[k]['ep_len'])} |")
        for k in ("plain_ppo_ci", "ppo_rnd_ci"):
            if k in r:
                c = r[k]
                print(f"\n{k}: net chem vs random {c['ep_chem_net']['random']}, vs frozen {c['ep_chem_net']['frozen']};"
                      f" survival vs WAIT-only {c['ep_len']['wait_only']}")
        if "rnd_vs_plain_ci" in r:
            print(f"RND - plain: {r['rnd_vs_plain_ci']}")


if __name__ == "__main__":
    main()
