"""A tiny GPU pool for CAM Reuse jobs that share a machine with CAM Live: a job takes one GPU from the allowed set
(re-read from a file on every attempt, so GPUs can be added or withdrawn while drivers run), holding an exclusive
``flock`` on that GPU's lock file for the job's lifetime, and never starts on a GPU that shows foreign memory use.

    echo 2 > /workspace/cam-reuse/gpu_pool.txt      # allowed GPUs, comma/space separated
"""
from __future__ import annotations

import fcntl
import os
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

POOL_FILE = Path(os.environ.get("CAM_REUSE_GPU_POOL", "/workspace/cam-reuse/gpu_pool.txt"))
LOCK_DIR = Path("/workspace/cam-reuse/locks")
MAX_FOREIGN_MIB = 1500


def allowed() -> List[int]:
    try:
        return [int(x) for x in POOL_FILE.read_text().replace(",", " ").split()]
    except (OSError, ValueError):
        return []


def used_mib(gpu: int) -> Optional[int]:
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return int(out.split()[0])
    except Exception:
        return None


def _priority_waiting() -> bool:
    d = LOCK_DIR / "priority"
    return d.exists() and any(d.iterdir())


def run_on_gpu(argv: Sequence[str], log: Path, env: Dict[str, str], cwd: str, poll: float = 15.0,
               priority: bool = False) -> int:
    """Block until a GPU from the pool is free (our lock + no foreign memory), run argv there, return its exit code.
    A priority job (short interactive checks) registers itself while waiting; ordinary jobs do not start while any
    priority job waits, so it takes the next free GPU."""
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    marker = None
    if priority:
        (LOCK_DIR / "priority").mkdir(exist_ok=True)
        marker = LOCK_DIR / "priority" / f"{os.getpid()}-{time.time():.0f}"
        marker.touch()
    try:
        return _run(argv, log, env, cwd, poll, priority)
    finally:
        if marker is not None:
            marker.unlink(missing_ok=True)


def _run(argv, log, env, cwd, poll, priority) -> int:
    while True:
        if not priority and _priority_waiting():
            time.sleep(poll)
            continue
        for g in allowed():
            fh = open(LOCK_DIR / f"gpu{g}.lock", "w")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                fh.close()
                continue
            mib = used_mib(g)
            if mib is None or mib > MAX_FOREIGN_MIB:              # someone else is on it: leave it alone
                fcntl.flock(fh, fcntl.LOCK_UN)
                fh.close()
                continue
            try:
                with open(log, "a") as lf:
                    lf.write(f"\n[gpu_pool] {time.strftime('%H:%M:%S')} GPU {g}: {' '.join(argv[:3])} ...\n")
                    lf.flush()
                    p = subprocess.Popen(list(argv), cwd=cwd, env=dict(env, CUDA_VISIBLE_DEVICES=str(g)), stdout=lf,
                                         stderr=subprocess.STDOUT)
                    return p.wait()
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
                fh.close()
        time.sleep(poll)


if __name__ == "__main__":                       # python gpu_pool.py [--priority] LOG -- argv...
    import sys
    args = sys.argv[1:]
    prio = args[0] == "--priority"
    if prio:
        args = args[1:]
    logf, argv = Path(args[0]), args[args.index("--") + 1:]
    raise SystemExit(run_on_gpu(argv, logf, dict(os.environ), os.getcwd(), priority=prio, poll=1.0 if prio else 15.0))
