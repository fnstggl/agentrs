#!/usr/bin/env python3
"""CAM-REHAB-B6: REHAB-B's learning operator on REHAB-A's research copy (cam_rehab/common/camrehab, INTERFACE v1).

(a) census: A's `cam_live` agent driven by A's own Evaluator (in-process handle) through two warm-started runs with
    promotions; learner entry points are logged transactions; after every agent event method the seal is checked:
    every write of learned state outside the learner's entry points is attributed to the event method.
(b) governed: every agent event method is one transaction; the run must show 0 bypass detections and end in a state
    bitwise equal to an ungoverned run (same seeds), with an intact hash chain.
A's code is imported read-only; nothing under cam_rehab/A or cam_rehab/common is modified.
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402

from rehab_b.adapter_a import Governor, import_camrehab, registry_for_agent  # noqa: E402
from rehab_b.operator import verify_log  # noqa: E402
from rehab_b.runutil import RESULTS, run_cell  # noqa: E402

EXP = "CAM-REHAB-B6"


class Handle:
    def __init__(self, agent):
        self.agent = agent

    def call(self, method, payload=None):
        return getattr(self.agent, method)(payload)


def drive(agent, runs: int, episodes: int, sealed_seed: int):
    from camrehab.envs import EnvConfig, Evaluator
    ev = Evaluator(EnvConfig(), n_families=2, sealed_seed=sealed_seed)
    h = Handle(agent)
    prom = []
    for r in range(runs):
        h.call("begin_run", {"run_id": f"r{r}", "family": ev.labels[r % 2]})
        ev.run_block(h, r % 2, episodes)
        prom.append(h.call("end_run", {}))
    return prom


def one(seed: int, runs: int, episodes: int):
    agents, _ = import_camrehab()
    torch.set_num_threads(1)
    out = {}
    digests = {}
    for mode in ("raw", "census", "governed"):
        agent = agents.make_agent("cam_live", seed=seed)
        gov = Governor(agent, mode) if mode != "raw" else None
        prom = drive(agent, runs, episodes, 12345 + seed)
        reg = gov.op.registry if gov else registry_for_agent(agent)
        digests[mode] = reg.digests()
        if gov:
            ok, n = verify_log(gov.op.log)
            out[mode] = {"census": {k: {"detections": v["detections"], "entries": sorted(v["entries"])}
                                    for k, v in gov.census.items()},
                         "entry_writes": {k: sorted(v) for k, v in gov.entry_writes.items()},
                         "stats": dict(gov.op.stats), "log_chain_ok": ok, "log_entries": n,
                         "promotions": [{k: p.get(k) for k in ("promoted", "had_baseline", "reasons")} for p in prom]}
    for mode in ("census", "governed"):
        diff = sorted(k for k in digests["raw"] if digests["raw"][k] != digests[mode].get(k))
        out[mode]["bitwise_equal_to_raw"] = not diff and set(digests["raw"]) == set(digests[mode])
        out[mode]["differing_entries"] = diff[:20]
    out["n_state_entries"] = len(digests["raw"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--episodes", type=int, default=10)
    a = ap.parse_args()
    for seed in a.seeds:
        m = run_cell(os.path.join(RESULTS, EXP, f"seed{seed}"), lambda seed=seed: one(seed, a.runs, a.episodes))
        if m is not None:
            print(f"[{EXP}] seed{seed}: census {list(m['census']['census'])} governed bypass "
                  f"{m['governed']['stats'].get('bypass_detected', 0)} equal {m['governed']['bitwise_equal_to_raw']}",
                  flush=True)


if __name__ == "__main__":
    main()
