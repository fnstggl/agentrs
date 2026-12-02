"""ACCEL (item 7): where the time of CAM's frequent experiential updates and LCL's per-decision steps goes, on a copy
of a live run's learner state (``accel_profile.prepare``; the source is only read).

    CUDA_VISIBLE_DEVICES=2 PYTHONPATH=cam_live/src .venv_ornith/bin/python cam_live/scripts/accel_frequent_profile.py \\
        --src RUN --ckpt CKPT --work DIR --config cam_live/configs/cam_live_lcl.yaml --out OUT.json

After loading and warming the embedding cache (as the live process has it), times: a frequent update of the
learner's matured-outcome providers (``_frequent_update``), LCL's per-decision steps (``run_providers(['lcl'])`` x3,
the live recipe), and inside them the bookkeeping that every update pays: ``group_hashes`` (sha256 of every trainable
group on the host) and ``probe`` (the behavioural probe batch). cProfile top functions per phase."""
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "configs", "cam_live_lcl.yaml"))
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prepare(a.src, a.ckpt, a.work)
    import torch
    from cam_live.agent import CamLiveAgent
    from cam_live.config import CamLiveConfig
    from cam_live.learning_api import TIMESCALE_FREQUENT, UpdatePlan, encode_decisions

    cfg = CamLiveConfig.load(os.path.abspath(a.config))
    agent = CamLiveAgent(cfg, os.path.join(a.work, "run"))
    agent.load(os.path.join(a.work, "ckpt"))
    L, m = agent.learner, agent.model
    run = L._running_state()
    recs = sorted(L.store.iter_records(since_seq=0), key=lambda r: r.seq)
    m.eval()
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(recs), 16):
            encode_decisions(m, L.store, recs[i:i + 16], with_next=True, grad=False)
        L.probe()
    m.train()
    L._restore_running_state(run)
    warm_s = time.time() - t0
    devs = [d for d in m.backbone.devices if d.type == "cuda"]

    def sync() -> None:
        for d in devs:
            torch.cuda.synchronize(d)

    timers = {"group_hashes": [], "probe": []}
    orig_h, orig_p = L.group_hashes, L.probe

    def gh():
        sync()
        t = time.perf_counter()
        out = orig_h()
        sync()
        timers["group_hashes"].append(time.perf_counter() - t)
        return out

    def pr():
        sync()
        t = time.perf_counter()
        out = orig_p()
        sync()
        timers["probe"].append(time.perf_counter() - t)
        return out
    L.group_hashes, L.probe = gh, pr
    ids = [r.exp_id for r in recs[-4:]]
    results = []
    for rep in range(a.repeat):
        for name, fn in (("frequent_update",
                          lambda: L._frequent_update(UpdatePlan(trigger="accel", timescales=(TIMESCALE_FREQUENT,),
                                                                exp_ids=ids), {})),
                         ("lcl_steps", lambda: L.run_providers(["lcl"], 3, budget_s=1e9, trigger="accel lcl"))):
            for k in timers:
                timers[k].clear()
            pr_ = cProfile.Profile()
            sync()
            t = time.perf_counter()
            pr_.enable()
            out = fn()
            pr_.disable()
            sync()
            dt = time.perf_counter() - t
            buf = io.StringIO()
            pstats.Stats(pr_, stream=buf).sort_stats("cumulative").print_stats(18)
            row = {"repeat": rep, "phase": name, "s": round(dt, 3),
                   "group_hashes_s": round(sum(timers["group_hashes"]), 3), "group_hash_calls": len(timers["group_hashes"]),
                   "probe_s": round(sum(timers["probe"]), 3), "probe_calls": len(timers["probe"]),
                   "updates": len(out) if isinstance(out, list) else 1}
            results.append(row)
            print(json.dumps(row), flush=True)
            if rep == a.repeat - 1:
                print(buf.getvalue()[:5000], flush=True)
    n_params = {g: sum(p.numel() for p in ps) for g, ps in m.param_groups().items()}
    with open(a.out, "w") as f:
        json.dump({"warm_s": round(warm_s, 1), "params": n_params, "rows": results}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
