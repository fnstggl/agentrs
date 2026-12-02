"""ACCEL (item 8): GPU parity and timing of the learned reward's meta-update with the exact meta switches
(feat/cam-accel-meta) against the reference, on a copy of a live run's learner state (the source is only read).

    CUDA_VISIBLE_DEVICES=2 PYTHONPATH=cam_live/src .venv_ornith/bin/python cam_live/scripts/accel_meta_gpu_parity.py \\
        --src RUN --ckpt CKPT --work DIR --variant ref|all --calls 3 --out OUT.json

Each variant runs in its own process from the same checkpoint and makes ``--calls`` consecutive meta updates at one
fixed clock time (the live steady state re-evaluates the same evidence each cycle). Records (minus timings) and
sha256 hashes of R_psi and the policy head after every call are written for comparison."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from accel_profile import prepare  # noqa: E402

META = {"replay_memo": True, "theta_memo": True, "zero_advantage_first": True, "lazy_query_encode": True}
INNER = {"returns_memo": True, "value_baseline_reuse": True}


def _hash(module) -> str:
    h = hashlib.sha256()
    for n, t in sorted(module.state_dict().items()):
        h.update(n.encode())
        h.update(t.detach().to("cpu").contiguous().numpy().tobytes())
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "configs", "cam_live_lcl.yaml"))
    ap.add_argument("--variant", choices=("ref", "all"), required=True)
    ap.add_argument("--calls", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prepare(a.src, a.ckpt, a.work)
    import torch
    from cam_live.agent import CamLiveAgent
    from cam_live.config import CamLiveConfig

    cfg = CamLiveConfig.load(os.path.abspath(a.config))
    if a.variant == "all":
        sec = cfg.sections.setdefault("reward", {})
        sec.setdefault("meta", {}).update(META)
        sec.setdefault("inner", {}).update(INNER)
    agent = CamLiveAgent(cfg, os.path.join(a.work, "run"))
    agent.load(os.path.join(a.work, "ckpt"))
    meta = agent.meta
    # one fixed clock for both variants: a minute after the newest stored decision
    now = float(max(r.decision.ts for r in agent.store.iter_records(since_seq=0))) + 60.0
    out = {"variant": a.variant, "now": now, "calls": []}
    for i in range(a.calls):
        torch.manual_seed(1234 + i)
        for d in range(torch.cuda.device_count()):
            torch.cuda.synchronize(d)
        t0 = time.perf_counter()
        rec = meta.meta_update(now)
        for d in range(torch.cuda.device_count()):
            torch.cuda.synchronize(d)
        dt = time.perf_counter() - t0
        r = dataclasses.asdict(rec) if dataclasses.is_dataclass(rec) else dict(rec.__dict__)
        r.pop("diagnostics", None)
        r.pop("ts", None)
        out["calls"].append({"s": round(dt, 3), "record": json.loads(json.dumps(r, default=str)),
                             "psi": _hash(meta.reward), "policy": _hash(meta.policy)})
        print(json.dumps({"call": i, "s": round(dt, 3), "applied": r.get("applied"),
                          "skipped": str(r.get("skipped_reason"))[:80]}), flush=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
