"""ADV-EMP (Round 4) check of REX-C under contradictory regimes without a cue, as a function of the switching period,
on the lab's own E-B6 generator (src/clr/bench/eb06_revision.py; only the documented knobs `schedule` and `phase_len`
are changed) with the design's prototype (reviews/R3/SYN-SIMPLE/checks/rex2.py, read-only, configured by its own
budget rule `from_budget` at 1 MiB and the check-B hyper-parameters, exactly like reviews/R3/SYN-SIMPLE/checks/check_b_eb.py).

World: E-B6 "full" shift (independent tanh mechanisms per regime, same inputs x ~ N(0, I_4), k = 2, silent switches),
schedule "AB" repeated, phase_len = 16 * P samples (P events per phase), ~640 events in total, P in {1, 2, 4, 8, 16, 40};
plus the designers' own setting (schedule ABCAB, phase_len 960) as the reference. Metric: prequential MSE (predict
each event before observing it, against its noisy targets) averaged over the stream and over the second half;
REX-C vs REX-0 with the same seed; spawns / re-activations / blocked spawns. A switch faster than the detector's delay
(design: spawn 4-6 events, re-activation 1 event after the first recurrence, DESIGN §8.1 P6c) should make the context
library useless; the question is whether it then HURTS relative to never routing (REX-0).

    PYTHONPATH=src taskset -c 55 env OMP_NUM_THREADS=1 ... python reviews/R4/checks/ADV-EMP_on_REX_switch.py [P ...]
Outputs reviews/R4/checks/ADV-EMP_out/switch_P<P>_s<seed>.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "reviews", "R3", "SYN-SIMPLE", "checks"))
import torch  # noqa: E402

torch.set_num_threads(1)
from rex2 import from_budget  # noqa: E402
from clr.bench import make  # noqa: E402

OUT = os.path.join(HERE, "ADV-EMP_out")
os.makedirs(OUT, exist_ok=True)
SEEDS = (401, 402, 403)
KW = dict(lr=3e-3, steps=4, lam_phi=0.1)


def run(P, seed):
    path = os.path.join(OUT, f"switch_P{P}_s{seed}.json")
    if os.path.exists(path):
        return json.load(open(path))
    t0 = time.time()
    if P == "ref":
        cfg = {}
    elif P in ("K5", "K6"):          # more recurring regimes than / as many as the library holds (K_max = 5 at 1 MiB)
        cfg = {"schedule": ("ABCDE" if P == "K5" else "ABCDEF") * 3, "phase_len": 960}
    else:
        n_phases = max(2, 640 // P)
        cfg = {"schedule": "AB" * (n_phases // 2), "phase_len": 16 * P}
    ep = make("E-B6", cfg, seed)
    L = {m: from_budget(ep.in_dim, ep.out_dim, "regression", 2 ** 20, m, seed=seed, **KW) for m in ("rexc", "rex0")}
    se = {m: [] for m in L}
    for ev in ep.train_events:
        x = np.asarray(ev["x"], np.float32)
        y = np.asarray(ev["y"], np.float32).reshape(len(x), -1)
        for m, l in L.items():
            se[m].append(float(np.mean((l.predict(x) - y) ** 2)))
            l.observe(x, y)
    n = len(se["rexc"])
    plen = ep.config["phase_len"] // ep.config["batch"]
    per_phase = {m: [float(np.mean(v[i:i + plen])) for i in range(0, n, plen)] for m, v in se.items()}
    res = {"P": P, "seed": seed, "config": cfg, "n_events": n, "K_max": L["rexc"].K_max, "H": L["rexc"].H,
           "D": L["rexc"].D, "M": L["rexc"].M,
           "preq_mse_mean": {m: float(np.mean(v)) for m, v in se.items()},
           "preq_mse_second_half": {m: float(np.mean(v[n // 2:])) for m, v in se.items()},
           "rexc_minus_rex0_mean": float(np.mean(se["rexc"]) - np.mean(se["rex0"])),
           "per_phase_mse": per_phase, "schedule": ep.config["schedule"],
           "rexc_minus_rex0_per_event": [a - b for a, b in zip(se["rexc"], se["rex0"])],
           "spawns": L["rexc"].log["spawns"], "reactivations": L["rexc"].log["reactivations"],
           "evict_blocked": L["rexc"].log["evict_blocked"], "contexts": len(L["rexc"].ctx),
           "switch_events": L["rexc"].log["switch_events"][:100],
           "commits": {m: l.log["commits"] for m, l in L.items()}, "wall_s": time.time() - t0}
    with open(path + ".tmp", "w") as fh:
        json.dump(res, fh, default=float)
    os.replace(path + ".tmp", path)
    return res


if __name__ == "__main__":
    Ps = [a if a in ("ref", "K5", "K6") else int(a) for a in sys.argv[1:]] or ["ref", 40, 16, 8, 4, 2, 1]
    for P in Ps:
        for s in SEEDS:
            r = run(P, s)
            print(f"P={P} s={s}: rexc={r['preq_mse_mean']['rexc']:.4f} rex0={r['preq_mse_mean']['rex0']:.4f} "
                  f"diff={r['rexc_minus_rex0_mean']:+.4f} 2nd-half c/0={r['preq_mse_second_half']['rexc']:.4f}/"
                  f"{r['preq_mse_second_half']['rex0']:.4f} spawns={r['spawns']} react={r['reactivations']} "
                  f"blocked={r['evict_blocked']} ctx={r['contexts']} K_max={r['K_max']} D={r['D']} "
                  f"wall={r['wall_s']:.0f}s", flush=True)
