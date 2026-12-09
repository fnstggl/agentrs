"""Learnability calibration of the discovery families D-F (WS-FAM; DEVELOPMENT DATA ONLY).

    cd crucible6 && CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu PYTHONPATH=src taskset -c 38-39,94-95 \\
        /workspace/venvs/crucible/bin/python experiments/discovery/families/calibrate_def.py \\
        --families D-hearth D-vessel --n-worlds 32 --transitions 2e7 --workers 3 \\
        --out /workspace/crucible6-runs/fam/calib-def/<run>

Per family: the full calibration record (per-world checks, event rates, staged rates) to --out/<family>.json and the
evaluator-side mechanism records of the pool to --out/<family>.records.json (both outside the repository), plus a
compact summary to experiments/discovery/families/results/<family>.json (committed). A family whose --out record
exists is skipped (resume). Development seeds only. Scripted and privileged controllers are feasibility references,
never discovery evidence; random-policy rates are null references.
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
    out = {k: v for k, v in cal.items() if k not in ("checks",)}
    ch = dict(cal["checks"])
    pw = ch.pop("per_world", [])
    out["checks"] = ch
    out["per_world_summary"] = [{k: r.get(k) for k in ("seed_used", "possible", "reachable", "control_clean",
                                                       "no_artifact_controls_clean", "functional", "observable",
                                                       "observable_one_life", "obs_false_positive")} |
                                {"functional_check": r.get("functional_check"),
                                 "reach_best": r.get("reach_best"),
                                 "identifiability": ({k: r["identifiability"].get(k) for k in
                                                      ("evaluated", "roles_identified", "all_distinguished",
                                                       "threshold_max_undistinguished_delta", "n_alternatives")}
                                                     if r.get("identifiability") else None)} for r in pw]
    def trim(d):
        for key in ("discoverability", "discoverability_observed"):
            if key in d:
                d[key] = [{k: row[k] for k in row if k != "renewal_mc_se"} for row in d[key]]
    for name, d in out.get("direct", {}).items():
        if "discoverability" in d or "world_episodes" in d:          # family D: {policy: summary}
            trim(d)
        else:                                                          # families E / F: {variant: {policy: summary}}
            for dd in d.values():
                trim(dd)
    return out


def write_compact(dst: Path, results: Path, fam: str):
    cal = json.loads(dst.read_text())
    comp = compact(cal)
    comp["full_record_sha256"] = hashlib.sha256(dst.read_bytes()).hexdigest()
    comp["full_record_path"] = str(dst)
    results.mkdir(parents=True, exist_ok=True)
    (results / f"{fam}.json").write_text(json.dumps(comp, indent=1, sort_keys=True, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", required=True)
    ap.add_argument("--n-worlds", type=int, default=32)
    ap.add_argument("--checks", type=int, default=None)
    ap.add_argument("--transitions", type=float, default=2e7)
    ap.add_argument("--staged-transitions", type=float, default=2e6)
    ap.add_argument("--n-slots", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-identify", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", default=str(HERE / "results"))
    a = ap.parse_args()
    from crucible6.gen import disc
    from crucible6.gen.disc import calib_def as CD
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                                text=True, cwd=HERE).stdout.strip())
    log_f = open(out / "log.txt", "a")

    def log(msg):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()
    for fam in a.families:
        dst = out / f"{fam}.json"
        if dst.exists():
            if not (Path(a.results) / f"{fam}.json").exists():
                write_compact(dst, Path(a.results), fam)
                log(f"{fam}: exists, compact summary written from the full record (resume)")
            else:
                log(f"{fam}: exists, skipped (resume)")
            continue
        c0, w0 = cpu_seconds(), time.time()
        letter = fam.split("-", 1)[0]
        if letter == "D":
            cal = CD.calibrate_def(fam, a.n_worlds, a.split, a.transitions, a.staged_transitions, a.n_slots, a.seed,
                                   a.workers, identify=not a.no_identify, checks=a.checks, log=log)
        else:
            cal = CD.calibrate_family_ef(fam, a.n_worlds, a.split, a.transitions, a.staged_transitions, a.n_slots,
                                         a.seed, a.workers, identify=not a.no_identify, checks=a.checks, log=log)
        cal["provenance"] = {"git_head": head, "tree_dirty": dirty, "argv": sys.argv, "lane": os.sched_getaffinity(0)
                             and sorted(os.sched_getaffinity(0)), "cpu_seconds": cpu_seconds() - c0,
                             "wall_seconds": time.time() - w0}
        records = cal.pop("_records", [])
        disc.save_records(out / f"{fam}.records.json", records)
        tmp = out / f"{fam}.json.tmp"
        tmp.write_text(json.dumps(cal, sort_keys=True, default=str))
        os.replace(tmp, dst)
        write_compact(dst, Path(a.results), fam)
        log(f"{fam}: done in {time.time() - w0:.0f}s, {cpu_seconds() - c0:.0f} CPU-s")


if __name__ == "__main__":
    main()
