"""WS-FAM R1 round 2 measurements (DEVELOPMENT DATA; lead rulings (a), (b), (d)):

  --d4      regenerate the calibrated D / E / F-chain3 pools with admission predicate D4 enabled and compare every
            world (seed_used, params and state0 hashes) with the calibrated records: D4 must reject none of them
            -> results/d4_verification.json
  --window  Family A threshold window (measurement only; no generator or pool change): per world, the highest
            heat a sitter reaches on the law's deposit cells vs one agent's (and two agents') active heating peak,
            every law made inert -> results/A_threshold_window.json
  --ident   D-vessel identifiability with the bond protocol followed by glue tests -> results/D-vessel_identifiability_v2.json

    cd crucible6 && CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONPATH=src taskset -c 38-39,94-95 \\
        /workspace/venvs/crucible/bin/python experiments/discovery/families/round2_checks.py --d4 --window --ident
"""
from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = Path("/workspace/crucible6-runs/fam/calib-def")
D4_POOLS = {"D-hearth": (32, RUNS / "DEF-r2/D-hearth.records.json"), "D-vessel": (32, RUNS / "DEF-r2/D-vessel.records.json"),
            "E-catmix": (24, RUNS / "DEF-r3/E-catmix.records.json"), "E-heatmix": (24, RUNS / "DEF-r3/E-heatmix.records.json"),
            "E-ignheat": (24, RUNS / "DEF-r3/E-ignheat.records.json"), "F-chain3": (24, RUNS / "DEF-r3/F-chain3.records.json")}


def _gen(args):
    fam, seed = args
    from crucible6.gen import disc
    w = disc.generate(fam, seed, "train")
    return {"seed_requested": int(seed), "seed_used": w.seed_used, "params_sha256": w.record["params_sha256"],
            "state0_sha256": w.record["state0_sha256"], "passive_check": w.record.get("passive_check")}


def d4(workers):
    from crucible6.gen import disc
    out = {}
    with mp.get_context("spawn").Pool(workers) as px:
        for fam, (n, path) in D4_POOLS.items():
            old = json.loads(Path(path).read_text())
            seeds = disc.dev_seeds(fam, n, "train")
            new = px.map(_gen, [(fam, s) for s in seeds], chunksize=1)
            same = [a["seed_used"] == b["seed_used"] and a["params_sha256"] == b["params_sha256"] and
                    a["state0_sha256"] == b["state0_sha256"] for a, b in zip(new, old)]
            out[fam] = {"worlds": n, "identical_to_calibrated": sum(same), "rejected_by_d4": n - sum(same),
                        "passive_check_ok": sum(1 for r in new if r["passive_check"] and r["passive_check"]["ok"]),
                        "calibrated_records": str(path)}
            print(fam, out[fam], flush=True)
    return out


def _window(args):
    fam, seed = args
    import numpy as np
    from crucible6.gen import disc
    from crucible6.gen.disc.idle import heat_peaks
    w = disc.generate(fam, seed, "train")
    X = int(w.record["roles"]["X"])
    cells = [(int(y), int(x)) for y, x in zip(*np.nonzero(np.asarray(w.state0["cell_matter"])[:, :, X] > 0))]
    pk = heat_peaks(w, cells)
    return {"seed_used": w.seed_used, "T": int(w.record["hidden_parameters"]["threshold"]), **pk, "x_cells": len(cells)}


def window(workers, n):
    from crucible6.discovery.calibration import clopper_pearson
    import numpy as np
    out = {}
    from crucible6.gen import disc
    with mp.get_context("spawn").Pool(workers) as px:
        for fam in ("A-thermal", "A-ignition"):
            rows = px.map(_window, [(fam, s) for s in disc.dev_seeds(fam, n, "train")], chunksize=1)
            M = 4
            one = [r["active_one"] - M >= r["sitter"] + M for r in rows]
            two = [r["active_two"] is not None and r["active_two"] - M >= r["sitter"] + M for r in rows]
            cur = [r["T"] > r["sitter"] for r in rows]
            k1, k2, kc = sum(one), sum(two), sum(cur)
            out[fam] = {"worlds": n, "margin": M,
                        "window_one_agent_nonempty": {"k": k1, "n": n, "ci95": list(clopper_pearson(k1, n))},
                        "window_two_agents_nonempty": {"k": k2, "n": n, "ci95": list(clopper_pearson(k2, n))},
                        "current_T_above_sitter_peak": {"k": kc, "n": n},
                        "sitter_peak_median": float(np.median([r["sitter"] for r in rows])),
                        "active_one_median": float(np.median([r["active_one"] for r in rows])),
                        "active_two_median": float(np.median([r["active_two"] for r in rows if r["active_two"] is not None])),
                        "window_width_one_agent_median": float(np.median([r["active_one"] - r["sitter"] - 2 * M for r in rows])),
                        "per_world": rows}
            print(fam, {k: v for k, v in out[fam].items() if k != "per_world"}, flush=True)
    return out


def _ident(seed):
    from crucible6.gen import disc
    from crucible6.gen.disc.calib_def import identifiability_d
    w = disc.generate("D-vessel", seed, "train")
    r = identifiability_d(w)
    c, n = collections.Counter(), collections.Counter()
    for a in r.get("alternatives", []):
        key = a["name"].split("->")[0] if "->" in a["name"] else "k_b"
        n[key] += 1
        c[key] += int(a["distinguished"])
    return {"seed_used": w.seed_used, "evaluated": r["evaluated"], "roles_identified": r.get("roles_identified"),
            "distinguished": dict(c), "alternatives": dict(n), "protocol": r["protocol"]}


def ident(workers, n):
    from crucible6.gen import disc
    with mp.get_context("spawn").Pool(workers) as px:
        rows = px.map(_ident, disc.dev_seeds("D-vessel", n, "train"), chunksize=1)
    tot_c, tot_n = collections.Counter(), collections.Counter()
    for r in rows:
        tot_c.update(r["distinguished"])
        tot_n.update(r["alternatives"])
    out = {"worlds": n, "protocol": rows[0]["protocol"], "evaluated": sum(r["evaluated"] for r in rows),
           "roles_identified": sum(1 for r in rows if r["roles_identified"]),
           "distinguished_by_kind": {k: f"{tot_c[k]}/{tot_n[k]}" for k in tot_n}, "per_world": rows,
           "before": "DEF-r2 (bond protocol alone): roles identified 8/32; X 64/64, k_b 64/64, glue G 24/64"}
    print({k: v for k, v in out.items() if k != "per_world"}, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d4", action="store_true")
    ap.add_argument("--window", action="store_true")
    ap.add_argument("--ident", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n", type=int, default=32)
    a = ap.parse_args()
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    res = HERE / "results"
    for flag, fn, name in ((a.window, lambda: window(a.workers, a.n), "A_threshold_window.json"),
                           (a.ident, lambda: ident(a.workers, a.n), "D-vessel_identifiability_v2.json"),
                           (a.d4, lambda: d4(a.workers), "d4_verification.json")):
        if flag:
            t0 = time.time()
            out = {"schema": "crucible6/disc-round2/v1", "data": "DEVELOPMENT DATA ONLY", "git_head": head,
                   **fn(), "wall_seconds": None}
            out["wall_seconds"] = time.time() - t0
            (res / name).write_text(json.dumps(out, indent=1, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
