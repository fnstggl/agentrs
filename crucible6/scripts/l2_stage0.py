#!/usr/bin/env python
"""L2 v2 stage-0 gate reader (EL_L2v2_proposal.md section 5, frozen at 373ba7a41; DEVELOPMENT DATA ONLY).

    python crucible6/scripts/l2_stage0.py --c1 RUN_DIR --c2 RUN_DIR --out stage0.json

Reads only the two training runs' identity.json, complete.json and curve.jsonl (learner-side training telemetry: no
evaluator code, no hidden state). A configuration PASSES iff, over the last WINDOW updates of its 730:
  (S0-a) sum(stats/n_agent_ep_pos) / sum(stats/n_agent_ep) >= 0.03 (agent-episodes ending with positive credited
         intake);
  (S0-b) that rate is higher than the same rate over the first WINDOW updates;
  (S0-c) the mean training episode length, sum(stats/ep_len_sum) / sum(stats/n_agent_ep), is > 145 ticks.
Decision: C1 if it passes, else C2 if it passes, else STOP. Every run is checked to be the declared configuration
(M4-thermal-L2, predictive, 730 updates, complete, speech off with sym_silence_bias 20, the v2 feasibility filter
applied, count bonus off for C1 and on for C2) before anything is read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

UPDATES = 730
WINDOW = 100
RATE_MIN = 0.03
SURVIVAL_MIN = 145.0
SILENCE_BIAS = 20.0
FILTER = "v2-feasibility/1"


def check_run(run: Path, bonus: bool) -> dict:
    ident = json.loads((run / "identity.json").read_text())
    problems = []
    if not (run / "complete.json").exists():
        problems.append("run not complete")
    want = {"family": "M4-thermal-L2", "arm": "predictive", "planned_updates": UPDATES, "stop": UPDATES,
            "signal": "intake", "population": "shared", "shuffled_mechanism": False}
    for k, v in want.items():
        if ident.get(k) != v:
            problems.append(f"{k} = {ident.get(k)!r}, expected {v!r}")
    if float(ident.get("sym_silence_bias", 0.0)) != SILENCE_BIAS:
        problems.append(f"sym_silence_bias = {ident.get('sym_silence_bias')}, expected {SILENCE_BIAS}")
    if bool(ident.get("count_bonus")) != bonus:
        problems.append(f"count bonus {'missing' if bonus else 'present'}")
    if (ident.get("prediction") or {}).get("window_stride") != 4:
        problems.append("pred_stride is not 4")
    sel = (ident.get("train_pool") or {}).get("selection")
    if not sel or sel.get("rule", {}).get("name") != FILTER:
        problems.append("the v2 feasibility filter was not applied to the training pool")
    return {"problems": problems, "identity": ident}


def window(rows, lo: int, hi: int) -> dict:
    sel = [r for r in rows if lo <= int(r["update"]) <= hi]
    n = sum(float(r.get("stats/n_agent_ep", 0.0)) for r in sel)
    pos = sum(float(r.get("stats/n_agent_ep_pos", 0.0)) for r in sel)
    ln = sum(float(r.get("stats/ep_len_sum", 0.0)) for r in sel)
    chem = sum(float(r.get("stats/ep_chem_net_sum", 0.0)) for r in sel)
    out = {"updates": [lo, hi], "n_rows": len(sel), "n_agent_ep": n, "n_agent_ep_pos": pos,
           "rate_pos": (pos / n) if n else 0.0, "mean_ep_len": (ln / n) if n else 0.0,
           "mean_chem_per_agent_ep": (chem / n) if n else 0.0}
    for k in ("reward_mean", "bonus_mean", "g0/pred_loss", "g0/entropy", "g0/entropy_sym"):
        v = [float(r[k]) for r in sel if k in r]
        if v:
            out[k] = sum(v) / len(v)
    return out


def read(run: Path, bonus: bool) -> dict:
    chk = check_run(run, bonus)
    if chk["problems"]:
        return {"run": str(run), "valid": False, "problems": chk["problems"], "pass": False}
    rows = [json.loads(l) for l in (run / "curve.jsonl").read_text().splitlines() if l.strip()]
    if len(rows) != UPDATES or "stats/n_agent_ep_pos" not in rows[-1]:
        return {"run": str(run), "valid": False, "problems": [f"curve has {len(rows)} rows or lacks "
                                                               "stats/n_agent_ep_pos"], "pass": False}
    first = window(rows, 1, WINDOW)
    last = window(rows, UPDATES - WINDOW + 1, UPDATES)
    a = last["rate_pos"] >= RATE_MIN
    b = last["rate_pos"] > first["rate_pos"]
    c = last["mean_ep_len"] > SURVIVAL_MIN
    return {"run": str(run), "valid": True, "first": first, "last": last,
            "S0-a": {"rate_pos": last["rate_pos"], "min": RATE_MIN, "pass": bool(a)},
            "S0-b": {"rate_last": last["rate_pos"], "rate_first": first["rate_pos"], "pass": bool(b)},
            "S0-c": {"mean_ep_len": last["mean_ep_len"], "min_exclusive": SURVIVAL_MIN, "pass": bool(c)},
            "pass": bool(a and b and c)}


def decide(c1: dict, c2: dict) -> str:
    if c1["pass"]:
        return "C1"
    if c2["pass"]:
        return "C2"
    return "STOP"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c1", required=True)
    ap.add_argument("--c2", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c1, c2 = read(Path(a.c1), False), read(Path(a.c2), True)
    res = {"rule": "EL_L2v2_proposal.md section 5 (frozen at 373ba7a41)",
           "thresholds": {"updates": UPDATES, "window": WINDOW, "rate_min": RATE_MIN, "survival_min": SURVIVAL_MIN},
           "C1": c1, "C2": c2, "decision": decide(c1, c2)}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"C1": c1["pass"], "C2": c2["pass"], "decision": res["decision"]}))


if __name__ == "__main__":
    main()
