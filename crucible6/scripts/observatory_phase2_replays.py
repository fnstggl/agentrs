#!/usr/bin/env python
"""Generate the Observatory's evaluator-side replay records of the Phase 2 pilot's frozen checkpoints
(visualization/phase2_replays.py; docs/OBSERVATORY.md section 9). Read-only with respect to the pilot's run tree
(checkpoints are sha256-checked against the run records); writes only under --out. Idempotent: records that exist
for the same checkpoint and generator version are skipped, so re-running adds only new checkpoints (e.g. cam60's).

    cd crucible6
    CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_DYNAMIC=FALSE PYTHONPATH=src \
      taskset -c <lane> /workspace/venvs/crucible/bin/python scripts/observatory_phase2_replays.py \
      [--runs-root /workspace/crucible6-runs/exp/phase2] [--out /workspace/crucible6-runs/obs/replays/phase2] \
      [--arms ppo,cam] [--seeds 0,1,2] [--cam-seeds 0] [--dry-run]

CAM models (about 6 GB RSS each) are loaded one at a time, only after a free-memory check (--cam-min-free-gb), with
2 torch threads, for one episode per chosen world.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

C6 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(C6 / "src"))

from crucible6.visualization import phase2_replays as PR  # noqa: E402


def _ints(s):
    return None if s in (None, "", "all") else tuple(int(x) for x in s.split(","))


def _commit() -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(C6), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default=str(PR.DEFAULT_RUNS_ROOT))
    ap.add_argument("--out", default=str(PR.DEFAULT_OUT))
    ap.add_argument("--arms", default=None, help="comma-separated arms (run_start condition); default all")
    ap.add_argument("--seeds", default="all", help="seeds of the fused arms (default all)")
    ap.add_argument("--cam-seeds", default="0", help="seeds of the CAM arms (default 0: a handful of episodes)")
    ap.add_argument("--cam-min-free-gb", type=float, default=PR.CAM_MIN_FREE_GB)
    ap.add_argument("--max-jobs", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    out, runs_root = Path(a.out).resolve(), Path(a.runs_root).resolve()
    if out == runs_root or runs_root in out.parents:
        raise SystemExit(f"refusing to write {out} inside the pilot's run tree {runs_root}")
    res = PR.generate(runs_root, out, arms=a.arms.split(",") if a.arms else None, seeds=_ints(a.seeds),
                      cam_seeds=_ints(a.cam_seeds), dry_run=a.dry_run, cam_min_free_gb=a.cam_min_free_gb,
                      source_commit=_commit(), max_jobs=a.max_jobs,
                      log=lambda s: print(s, flush=True))
    print(json.dumps({k: v for k, v in res.items() if k != "generated"} | {"generated": len(res["generated"])},
                     indent=1, default=str))
    return 1 if res["failed"] else 0


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    sys.exit(main())
