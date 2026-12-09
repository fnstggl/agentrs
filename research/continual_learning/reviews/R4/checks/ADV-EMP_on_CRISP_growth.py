"""ADV-EMP (Round 4): CRISP's state growth over many task shifts (reviews/R3/SYN-WILD/DESIGN.md §3, G7; PREDICTIONS.md
B8.2: "bytes(h10000) / bytes(h100) <= 1.1 and 0 local blocks" on E-B8), using the design's prototype CRISP-0b
(reviews/R3/SYN-WILD/checks/crisp0b.py, read-only) configured as the designers configured E-B3 (tensor family
e (x) ReLU-RF(x), D_shared = 128, banded, growth on) — E-B8's public x_layout "[x(4), e(Mmax)]" has the same form.

E-B8 (lab generator, presets h100 and h1000; dev seed 6): stationary global function f(x, e), x ~ N(0, I_4) for every
task, a new public descriptor e per task. The run is logged every 20 events: regions R, local blocks L, evidence
dimension D, persistent bytes (the prototype's own resources()), wall time per event; task type of every growth event
(evaluator-side private field). A wall-time cap of 15 CPU-min per run stops h1000 early if needed (the cap and the
shift reached are recorded: the per-event cost is itself a result).

    PYTHONPATH=src taskset -c <cpu> env OMP_NUM_THREADS=1 ... python reviews/R4/checks/ADV-EMP_on_CRISP_growth.py h100|h1000
Output reviews/R4/checks/ADV-EMP_out/growth_E-B8_<preset>_s6.json (rewritten atomically every 20 events)
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "reviews", "R3", "SYN-WILD", "checks"))
from crisp0b import Crisp0b  # noqa: E402
from clr.bench import FAMILIES, make  # noqa: E402

OUT = os.path.join(HERE, "ADV-EMP_out")
CAP_S = 15 * 60


def main(pre, seed=6):
    path = os.path.join(OUT, f"growth_E-B8_{pre}_s{seed}.json")
    ep = make("E-B8", dict(FAMILIES["E-B8"].PRESETS[pre]), seed)
    d = int(re.match(r"\[x\((\d+)\)", ep.public_info["x_layout"]).group(1))
    L = Crisp0b(ep.in_dim, ep.out_dim, shared="tensor", mode="banded", grow=True, certify=True, seed=seed,
                x_cols=list(range(d)), e_cols=list(range(d, ep.in_dim)))
    bounds = [0] + list(ep.boundaries)
    types = ep.private["task_type"]
    log, t0, last = [], time.time(), time.time()
    n_growth_seen = 0
    growth = []
    stopped = None
    for i, ev in enumerate(ep.train_events):
        L.observe(ev["x"], ev["y"])
        ge = L.log["growth_events"]
        while n_growth_seen < len(ge):
            t = int(np.searchsorted(bounds, i, side="right") - 1)
            growth.append({"event": i, "shift": t, "task_type": types[t] if t < len(types) else None})
            n_growth_seen += 1
        if (i + 1) % 20 == 0 or i == len(ep.train_events) - 1:
            r = L.resources()
            now = time.time()
            log.append({"event": i + 1, "shift": int(np.searchsorted(bounds, i, side="right")),
                        "regions": r["n_regions"], "local_blocks": r["n_local_blocks"], "D": r["dim"],
                        "bytes": r["persistent_bytes"], "stats_bytes": r["stats_bytes"],
                        "s_per_event_last20": (now - last) / 20, "wall_s": now - t0,
                        "violation_batches": L.log["violation_batches"], "pinned_batches": L.log["pinned_batches"]})
            last = now
            res = {"preset": pre, "seed": seed, "n_events_total": len(ep.train_events),
                   "n_shifts_total": len(bounds), "log": log, "growth": growth, "stopped_at_cap": stopped,
                   "new_mech_tasks_seen": int(sum(1 for t in types[:log[-1]["shift"]] if t == "new_mech"))}
            with open(path + ".tmp", "w") as fh:
                json.dump(res, fh, indent=1, default=float)
            os.replace(path + ".tmp", path)
            print(f"{pre} ev={i + 1} shift={log[-1]['shift']} R={r['n_regions']} L={r['n_local_blocks']} D={r['dim']} "
                  f"bytes={r['persistent_bytes']} s/ev={log[-1]['s_per_event_last20']:.3f} "
                  f"viol={L.log['violation_batches']}", flush=True)
            if now - t0 > CAP_S:
                stopped = {"event": i + 1, "wall_s": now - t0}
                res["stopped_at_cap"] = stopped
                with open(path + ".tmp", "w") as fh:
                    json.dump(res, fh, indent=1, default=float)
                os.replace(path + ".tmp", path)
                break


if __name__ == "__main__":
    main(sys.argv[1])
