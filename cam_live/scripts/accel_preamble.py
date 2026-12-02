"""ACCEL: time the phases of ``ContinualLearner.learn`` before its first frequent update (live run 8 from 19:16 UTC:
~1000-1200 s per learn call between the LCL steps and the frequent update, no slow step involved) on a copy of a live
run's learner state (``accel_profile.prepare``; the source run is only read).

    CUDA_VISIBLE_DEVICES=2,3 ... accel_preamble.py --src RUN --ckpt CKPT --work DIR [--n 4] [--out OUT.json]

Phases, each under cProfile (top functions by cumulative time are printed): credit.record_experiments,
credit.assign(exp_ids) (RUDDER's redistribution and COCOA's credit over the units of ``exp_ids``), refresh_eligibility,
poll. ``exp_ids`` = the newest ``--n`` stored records (a live plan carries the re-training queue)."""
from __future__ import annotations

import argparse
import cProfile
import io
import json
import os
import pstats
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from accel_profile import prepare  # noqa: E402


def _prof(fn, top: int = 25):
    pr = cProfile.Profile()
    t0 = time.time()
    pr.enable()
    try:
        out = fn()
    finally:
        pr.disable()
    dt = time.time() - t0
    buf = io.StringIO()
    pstats.Stats(pr, stream=buf).sort_stats("cumulative").print_stats(top)
    return out, dt, buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "configs",
                                                     "cam_live_lcl_2gpu.yaml"))
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    prepare(a.src, a.ckpt, a.work)
    import torch
    from cam_live.agent import CamLiveAgent
    from cam_live.config import CamLiveConfig
    cfg = CamLiveConfig.load(os.path.abspath(a.config))
    agent = CamLiveAgent(cfg, os.path.join(a.work, "run"))
    agent.load(os.path.join(a.work, "ckpt"))
    L, A = agent.learner, agent.assigner
    recs = sorted(L.store.iter_records(since_seq=0), key=lambda r: r.seq)
    ids = [r.exp_id for r in recs[-a.n:]]
    units = A.units.units_of(L.store.get_many(ids)) if getattr(A, "units", None) is not None and A.units.enabled \
        else None
    res = {"n_records": len(recs), "exp_ids": ids, "units": units,
           "objective_outcomes": [o for o in L.store.objective_ids() if L.store.objective_outcome(o) is not None]}
    print(json.dumps(res, default=str), flush=True)
    phases = []
    for rep in range(a.repeat):
        if rep:                                   # what a frequent update does between two learn calls: the
            with torch.no_grad():                 # experiential weights change (the latents' cache is dropped)
                for p in L._params("experiential")[:1]:
                    p.add_(0.0 * p)
                    p._version  # noqa: B018
        for name, fn in (("record_experiments", lambda: A.record_experiments() if hasattr(A, "record_experiments")
                          else None),
                         ("assign", lambda: A.assign(ids, reason="accel_preamble")),
                         ("refresh_eligibility", lambda: L.refresh_eligibility(ids)),
                         ("poll", lambda: L.poll())):
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            out, dt, prof = _prof(fn)
            enc = dict(getattr(getattr(A, "rudder", None), "encoder", None).stats) \
                if getattr(getattr(A, "rudder", None), "encoder", None) is not None else {}
            row = {"repeat": rep, "phase": name, "s": round(dt, 2), "encoder_stats": enc,
                   "backbone": {k: agent.model.backbone.stats.get(k) for k in ("cache_hits", "cache_misses",
                                                                                "embedded_texts", "embed_s")}}
            phases.append(row)
            print(json.dumps(row, default=str), flush=True)
            print(prof[:6000], flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"setup": res, "phases": phases}, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
