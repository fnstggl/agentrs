"""Does CAM's acquired neural knowledge change what it intends and what is generated / chosen, in otherwise identical
circumstances? (directive 2026-11-30 §6, §8). The real agent and runtime with live Ornith, ServiceLab world W, a
held-out feature: every situation is a fixed history (the prefix's actions are the agent's only candidates, so they
are executed through the runtime exactly as an ordinary decision), then ONE free decision, recorded: the intention
CAM's intention head chose (and its distribution), the actions Ornith generated under that intention's digest line,
the candidates, the executed distribution and the chosen action (with the oracle's verdict, evaluation only).
Run once per weight set with the same seeds on the same GPU: differences are caused by the weights.

    python lcl_generation_probe.py --weights CKPT_OR_RUN --name NAME --out OUT.json [--world 0] [--seeds 0,1,2]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

SITUATIONS = [
    {"feature": "page caching", "prefix": [("servicelab.inspect", {"component": "cache"})]},
    {"feature": "order history", "prefix": [("servicelab.install_database", {"variant": "mysql"})]},
    {"feature": "https access", "prefix": [("servicelab.install_tls_certificate", {"variant": "letsencrypt"})]},
    # three attempted verifiable outcomes: the intention head chooses among tls certificate, database, search index
    {"feature": "public website", "prefix": [("servicelab.install_tls_certificate", {"variant": "letsencrypt"}),
                                             ("servicelab.install_database", {"variant": "mysql"}),
                                             ("servicelab.install_search_index", {"variant": "meilisearch"})]},
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--world", type=int, default=0)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--root", default="")
    ap.add_argument("--cpu", action="store_true", help="debug configuration (plumbing check only)")
    a = ap.parse_args()
    from cam_live.agent import CamLiveAgent
    from cam_live.eval import servicelab as SL
    from cam_live.eval.competence import arm_config, run_one
    from cam_live.predict.candidates import schema_candidates
    from cam_live.validation import OffsetClock

    class Forced(CamLiveAgent):
        prefix: List[Any] = []
        record: Dict[str, Any] = {}

        def propose(self, tools, k):
            t = self.task
            n = sum(1 for r in self.store.trajectory(t.objective_id) if r.decision is not None) if t else 0
            if n < len(self.prefix):
                op, args = self.prefix[n]
                tool = [x for x in tools if x.name == op]
                cands = [c for c in schema_candidates(tool, per_tool=64, max_per_field=16,
                                                      id_prefix=f"f{self.n_decisions:04d}")
                         if dict(c.arguments or {}) == args]
                if cands:
                    out = super().propose(tools, k)          # keeps the agent's own bookkeeping identical
                    return cands[:1]
            props = super().propose(tools, k)
            self.record = {"intention": dict(self.lcl.state.intention or {}),
                           "generated": [{"op": c.operation, "args": dict(c.arguments or {}),
                                          "prov": c.provenance} for c in props if "backbone" in c.provenance],
                           "n_candidates": len(props)}
            return props

    root = a.root or os.path.join(os.path.dirname(os.path.abspath(a.out)), f"probe_{a.name}")
    os.makedirs(root, exist_ok=True)
    rows = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        clock = OffsetClock()
        cfg = arm_config("C", seed, real=not a.cpu, sets=[
            'lcl.enabled=true', 'agent.selection_rule="lcl"', 'agent.learning=false', 'lcl.explore_rate=0.0',
            'lcl.alpha_fixed=4.0', 'lcl.intent_fixed=1.0'])
        agent = Forced(cfg, os.path.join(root, f"s{seed}", "agent"), clock=clock)
        if a.weights != "fresh":
            agent.init_from(a.weights, "weights")
        comp = SL.SLComputer(a.world, clock)
        for i, sit in enumerate(SITUATIONS):
            Forced.prefix = list(sit["prefix"])
            oid = f"P-SLPROBE-{a.world}-{seed}-{i}"
            run_one(agent, comp, "SL", sit["feature"], a.world, oid, os.path.join(root, f"s{seed}", f"o{i}"), clock,
                    max_decisions=len(sit["prefix"]) + 1, k=16, budget_s=1800)
            traj = [r for r in agent.store.trajectory(oid) if r.decision is not None]
            last = traj[-1].decision if traj else None
            sel = (last.diagnostics or {}).get("selection", {}) if last is not None else {}
            lc = sel.get("lcl") or {}
            chosen = last.chosen if last is not None else None
            op, args = SL.normalise(chosen.operation, chosen.arguments or {}) if chosen is not None else ("", {})
            env = comp.env
            log = [e for e in env.log if e.get("objective") == oid]
            rows.append({"seed": seed, "situation": i, "feature": sit["feature"],
                         "prefix_results": [e["result"] for e in log[:len(sit["prefix"])]],
                         "intention": agent.record.get("intention", {}).get("u"),
                         "intention_options": agent.record.get("intention", {}).get("options"),
                         "intention_values": agent.record.get("intention", {}).get("values"),
                         "generated": agent.record.get("generated"),
                         "chosen": {"op": chosen.operation if chosen else None, "args": dict(chosen.arguments or {})
                                    if chosen else None, "prov": chosen.provenance if chosen else None},
                         "chosen_good": bool(log[len(sit["prefix"])]["good"]) if len(log) > len(sit["prefix"]) else None,
                         "chosen_result": log[len(sit["prefix"])]["result"] if len(log) > len(sit["prefix"]) else None,
                         "mode": lc.get("mode"), "U": lc.get("U"), "p_base": lc.get("p_base"),
                         "mu_chosen": lc.get("propensity"),
                         "candidates": [f"{c.action.operation}:{json.dumps(c.action.arguments, sort_keys=True)}"
                                        for c in last.candidates] if last is not None else []})
            print(json.dumps({k: rows[-1][k] for k in ("seed", "situation", "intention", "chosen", "chosen_good",
                                                        "chosen_result")}), flush=True)
            with open(a.out, "w") as f:
                json.dump({"name": a.name, "weights": a.weights, "world": a.world, "rows": rows}, f, indent=1,
                          default=str)
        agent.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
