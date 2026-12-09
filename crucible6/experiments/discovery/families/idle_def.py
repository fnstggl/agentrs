"""Passive chance pathways with agents present (WAIT-only, and a sitter idling on / next to the relevant matter), per
family / type, on the development worlds the calibration uses (DEVELOPMENT DATA; ``gen.disc.idle``).

    cd crucible6 && CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONPATH=src taskset -c 38-39,94-95 \\
        /workspace/venvs/crucible/bin/python experiments/discovery/families/idle_def.py --n-worlds 16 --workers 2

Writes experiments/discovery/families/results/idle_paths.json. Families A-C are measured for the record only: their
generators and pools are NOT changed (Phase 2 runs on them).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT = ["A-thermal", "A-ignition", "B-mixheat", "C-heat", "D-hearth", "D-vessel", "E-catmix", "E-heatmix",
           "E-ignheat", "F-chain3", "F-hearth", "F-vessel"]


def job(args):
    fam, seed, split = args
    from crucible6.gen import disc
    from crucible6.gen.disc.idle import idle_checks
    w = disc.generate(fam, seed, split)
    r = idle_checks(w)
    r["sitter"].pop("per_case")
    return {"seed_used": w.seed_used, "n_laws": len(w.record["laws"]),
            "primary_reaction": int(w.record["detector"]["reaction"]),
            "law_roles": [l.get("role") or l.get("mechanism_type") or w.record["mtype"] for l in w.record["laws"]],
            **r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=DEFAULT)
    ap.add_argument("--n-worlds", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default=str(HERE / "results" / "idle_paths.json"))
    a = ap.parse_args()
    from crucible6.gen import disc
    from crucible6.gen.disc.idle import summarise
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    out = {"schema": "crucible6/disc-idle-paths/v1", "data": "DEVELOPMENT DATA ONLY", "git_head": head,
           "note": "chance pathways with agents present: WAIT-only from state0, and one agent walking to a cell holding "
                   "a law's reactant / catalyst and WAITing on it ('on') or facing it ('next') until the horizon; "
                   "every action cost and the basal upkeep are released as heat in the agent's own cell",
           "families": {}}
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as px:
        for fam in a.families:
            seeds = disc.dev_seeds(fam, a.n_worlds, a.split)
            rows = px.map(job, [(fam, s, a.split) for s in seeds], chunksize=1)
            n_laws = rows[0]["n_laws"]
            out["families"][fam] = {"summary": summarise(rows, n_laws), "law_roles": rows[0]["law_roles"],
                                    "primary_reaction": rows[0]["primary_reaction"],
                                    "per_world": [{"seed_used": r["seed_used"], "wait_only": r["wait_only"],
                                                   "sitter": r["sitter"]} for r in rows]}
            s = out["families"][fam]["summary"]
            print(f"{fam}: wait-only primary {s['wait_only_primary']['k']}/{s['n_worlds']}, sitter primary "
                  f"{s['sitter_primary']['k']}/{s['n_worlds']}, sitter per law "
                  f"{[x['k'] for x in s['sitter_law']]} ({time.time() - t0:.0f}s)", flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
