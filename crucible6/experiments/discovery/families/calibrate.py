"""Learnability calibration of the discovery families (WS-FAM; DEVELOPMENT DATA ONLY).

    PYTHONPATH=src taskset -c 40-47 python experiments/discovery/families/calibrate.py \
        --families A-intake A-thermal ... --n-worlds 32 --transitions 2e7 --workers 8 \
        --out /workspace/crucible6-runs/fam/calib/<run>

Writes, per family, the full calibration record (per-world checks, discoverability tables) to --out/<family>.json
and the evaluator-side mechanism records of the pool to --out/<family>.records.json (both outside the repository),
plus a compact summary to experiments/discovery/families/results/<family>.json (committed). Development seeds only
(gen.disc.dev_seeds, public). Scripted and privileged controllers are feasibility references, never discovery
evidence; random-policy rates are null references.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def cpu_seconds() -> float:
    a = resource.getrusage(resource.RUSAGE_SELF)
    b = resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


def compact(cal: dict) -> dict:
    ch = dict(cal["checks"])
    ch.pop("per_world", None)
    out = {k: v for k, v in cal.items() if k not in ("checks", "discoverability")}
    out["checks"] = ch
    disc = {}
    for pol, d in (cal.get("discoverability") or {}).items():
        if not isinstance(d, dict) or "summary" not in d:
            disc[pol] = d
            continue
        disc[pol] = {"summary": d["summary"], "stage_event": d["stage_event"],
                     "trigger": d["trigger"], "trigger_observed": d["trigger_observed"],
                     "direct_streams": d["direct_streams"], "worlds_with_any_trigger": d["worlds_with_any_trigger"],
                     "worlds": d["worlds"], "n_slots": d["n_slots"], "horizon": d["horizon"],
                     "wall_seconds": d["wall_seconds"]}
    out["discoverability"] = disc
    return out


def compact_chain(cal: dict) -> dict:
    out = {k: v for k, v in cal.items() if k != "checks"}
    ch = dict(cal["checks"])
    pw = ch.pop("per_world", [])
    out["checks"] = ch
    out["stage_observability_example"] = pw[0]["stage_observability"] if pw else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", required=True)
    ap.add_argument("--n-worlds", type=int, default=32)
    ap.add_argument("--checks", type=int, default=None)
    ap.add_argument("--transitions", type=float, default=2e7)
    ap.add_argument("--staged-transitions", type=float, default=2e6)
    ap.add_argument("--n-slots", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-identify", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", default=str(HERE / "results"))
    a = ap.parse_args()
    from crucible6.discovery import calibration as CAL
    from crucible6.gen import disc
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = Path(a.results)
    res.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src"], capture_output=True, text=True,
                                cwd=HERE.parents[2]).stdout.strip())

    def log(m):
        print(time.strftime("%H:%M:%S"), m, flush=True)
    for fam in a.families:
        c0, w0 = cpu_seconds(), time.time()
        if fam.startswith("C-"):
            cal = CAL.calibrate_chain(fam, a.n_worlds, a.split, a.transitions, a.staged_transitions, a.n_slots,
                                      a.seed, a.workers, log=log)
        else:
            cal = CAL.calibrate_family(fam, a.n_worlds, a.split, a.checks, a.transitions, a.n_slots, a.seed,
                                       a.workers, identify=not a.no_identify, log=log)
        cal["run"] = {"commit": commit, "src_dirty": dirty, "argv": sys.argv[1:],
                      "cpu_seconds_total": cpu_seconds() - c0, "wall_seconds_total": time.time() - w0,
                      "taskset": os.sched_getaffinity(0).__len__()}
        (out / f"{fam}.json").write_text(json.dumps(cal, indent=1, sort_keys=True, default=str))
        pool, recs = disc.build_pool(fam, a.n_worlds, a.split, workers=a.workers)
        disc.save_records(out / f"{fam}.records.json", recs)
        comp = compact(cal) if not fam.startswith("C-") else compact_chain(cal)
        comp["full_record"] = {"path": str(out / f"{fam}.json"),
                               "sha256": hashlib.sha256((out / f"{fam}.json").read_bytes()).hexdigest()}
        (res / f"{fam}.json").write_text(json.dumps(comp, indent=1, sort_keys=True, default=str))
        ch = cal["checks"]
        log(f"{fam}: possible {ch['possible']['k']}/{ch['possible']['n']} reachable {ch['reachable']['k']} "
            + (f"observable {ch['observable']['k']} one-life {ch['observable_one_life']['k']} " if "observable" in ch
               else "") + f"cpu {cal['run']['cpu_seconds_total']:.0f}s")


if __name__ == "__main__":
    main()
