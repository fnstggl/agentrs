#!/usr/bin/env python
"""Print the proposed L1-A2 registry entry (JSON) for the lead to register in docs/EXPERIMENT_REGISTRY.json.

    python crucible6/scripts/l1a2_register.py [--commitment HEX] [--evidence reflex_check.json]

Does not write the registry, create the sealed set or score anything. Without --commitment the sealed-set
commitment is marked PENDING: it is minted by scripts/l1a2_seal.py after registration (and after L1-A training has
finished) and must be recorded in the entry before scripts/l1a2_score.py will run. --evidence embeds the summary of
scripts/l1a2_reflex_check.py (training worlds only) showing that WAIT-only and the reviewer's reflexes FAIL the rule.
"""
from __future__ import annotations

import argparse
import json


def evidence_summary(path) -> dict:
    d = json.load(open(path))
    s = {"source": "scripts/l1a2_reflex_check.py on L1-A TRAINING worlds (never the sealed set)",
         "n_worlds": d["n_worlds"], "seeds": d["seeds"], "episodes": d["episodes"], "valid": d["validity"]["valid"],
         "l1a2_rule": {k: v["verdict"] for k, v in d["l1a2_rule"].items()},
         "l1a_old_rule_same_data": {k: v["verdict"] for k, v in d["l1a_old_rule"].items()},
         "means": {arm: {k: round(m[k], 2) for k in ("ep_net_chem", "ep_len", "ep_energy_in", "ep_react_ok",
                                                      "ep_rx_reversals")} for arm, m in d["means"].items()}}
    if "positive_control_oracle" in d:
        o = d["positive_control_oracle"]
        s["positive_control_privileged_oracle"] = {
            "verdict": o["l1a2_rule"]["verdict"], "n_worlds": o["l1a2_rule"]["tests"]["ep_len_vs_wait_only"]["n_worlds"],
            "ep_net_chem": round(o["means"]["oracle"]["ep_net_chem"], 1), "ep_len": round(o["means"]["oracle"]["ep_len"], 1)}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--commitment", default=None)
    ap.add_argument("--evidence", default=None)
    ap.add_argument("--eval-s-per-pass", type=float, default=None, help="measured wall s per 256-world eval pass")
    a = ap.parse_args()
    from crucible6.evalx import l1a2 as P
    from crucible6.evalx.l1a2_registry import registry_entry
    from crucible6.evalx.l1a2_scoring import code_commit
    n_pass = 1 + 3 * len(P.LEARNER_SEEDS) * P.EVAL_EPISODES
    budget = {"eval_passes": n_pass, "pass": f"{P.N_SEALED_WORLDS} worlds x 4 agents x {P.HORIZON} ticks",
              "agent_steps": n_pass * P.N_SEALED_WORLDS * P.CFG.n_agents * P.HORIZON,
              "sealing": f"generate + admit {P.N_SEALED_WORLDS} worlds (2000-tick reference admission run each)",
              "hardware": "CPU only, 8 cores (taskset -c 104-111), CUDA_VISIBLE_DEVICES=''",
              "training": "none (the L1-A checkpoints are re-scored)"}
    if a.eval_s_per_pass:
        budget["estimated_wall_min"] = round((n_pass * a.eval_s_per_pass + 600) / 60, 1)
        budget["estimated_cpu_hours"] = round(8 * (n_pass * a.eval_s_per_pass + 600) / 3600, 2)
    ev = evidence_summary(a.evidence) if a.evidence else None
    print(json.dumps(registry_entry(a.commitment, code_commit(), budget, ev), indent=1))


if __name__ == "__main__":
    main()
