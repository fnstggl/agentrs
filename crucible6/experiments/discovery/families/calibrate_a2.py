"""Calibration of family A v2 (WS-FAM R1 round 3; DEVELOPMENT DATA ONLY): the section 6.1 calibration
(``discovery.calibration.calibrate_family``: feasibility, reachability, observability relaxed / one life / type-blind,
identifiability, random discoverability) plus, for thermal / ignition, staged estimates, the idle / sitter check and the
window statistics.

    cd crucible6 && CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONPATH=src taskset -c 38-39,94-95 \\
        /workspace/venvs/crucible/bin/python experiments/discovery/families/calibrate_a2.py \\
        --families A2-thermal A2-ignition A2-intake A2-mixing A2-catalysis --out /workspace/crucible6-runs/fam/calib-a2/r1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", required=True)
    ap.add_argument("--n-worlds", type=int, default=32)
    ap.add_argument("--transitions", type=float, default=2e7)
    ap.add_argument("--staged-transitions", type=float, default=2e6)
    ap.add_argument("--n-slots", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    from calibrate import compact, cpu_seconds
    from crucible6.discovery import calibration as CAL
    from crucible6.gen import disc
    from crucible6.gen.disc import calib_def as CD
    from crucible6.gen.disc.idle import idle_checks, summarise
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                                text=True, cwd=HERE).stdout.strip())

    def log(m):
        line = time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + m
        print(line, flush=True)
        with open(out / "log.txt", "a") as fh:
            fh.write(line + "\n")
    for fam in a.families:
        dst = out / f"{fam}.json"
        if dst.exists():
            log(f"{fam}: exists, skipped (resume)")
            continue
        c0, w0 = cpu_seconds(), time.time()
        cal = CAL.calibrate_family(fam, a.n_worlds, "train", None, a.transitions, a.n_slots, 0, a.workers,
                                   identify=True, log=log)
        worlds = [disc.generate(fam, s, "train") for s in disc.dev_seeds(fam, a.n_worlds, "train")]
        rows = []
        for w in worlds:
            r = idle_checks(w)
            r["sitter"].pop("per_case")
            rows.append(r)
        cal["idle"] = {"summary": summarise(rows, 1), "label": "WAIT-only and sitter (gen.disc.idle), every world"}
        mt = worlds[0].record["mtype"]
        if mt in ("thermal", "ignition"):
            cal["staged"] = CD.staged_a2(fam, a.n_worlds, "train", 4e6, a.staged_transitions, a.n_slots,
                                         log=log)
            per = cal["checks"]["per_world"]
            win = []
            for w, pw in zip(worlds, per):
                wd = w.record["hidden_parameters"]["window"]
                idf = pw.get("identifiability", {})
                win.append({"seed_used": w.seed_used, "T": w.record["hidden_parameters"]["threshold"], **wd,
                            "threshold_max_undistinguished_delta": idf.get("threshold_max_undistinguished_delta"),
                            "evaluated": idf.get("evaluated")})
            cal["window"] = win
        cal["run"] = {"commit": head, "tree_dirty": dirty, "argv": sys.argv[1:],
                      "cpu_seconds_total": cpu_seconds() - c0, "wall_seconds_total": time.time() - w0,
                      "lane": sorted(os.sched_getaffinity(0))}
        dst.write_text(json.dumps(cal, indent=1, sort_keys=True, default=str))
        pool, recs = disc.build_pool(fam, a.n_worlds, "train")
        disc.save_records(out / f"{fam}.records.json", recs)
        comp = compact(cal)
        for k in ("idle", "staged", "window"):
            if k in cal:
                comp[k] = cal[k]
        comp["full_record"] = {"path": str(dst), "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()}
        (HERE / "results" / f"{fam}.json").write_text(json.dumps(comp, indent=1, sort_keys=True, default=str))
        log(f"{fam}: done in {time.time() - w0:.0f}s")


if __name__ == "__main__":
    main()
