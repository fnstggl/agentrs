"""LC GPU batch driver: run lc_cycle.py jobs on the shared GPU under the machine's lock, in holds of at most
``--hold-s`` seconds (default 720, the rule is <= 840), freeing the GPU between holds.

    python lc_gpu_batch.py CODE_DIR JOBS [JOBS ...] [--slots 8] [--hold-s 720] [--yield-s 90] [--min-free-gb 24]

Per hold: take the lock (``cam_live.nn.gpu.gpu_lock``), wait until enough GPU memory is free (the other tenants
offload their models after losing the lock), start up to ``slots`` pending jobs (a job is pending while its --out
directory has no summary.json), and when the hold approaches its limit create the stop file: every job then saves
its complete state at its next objective boundary and exits (code 75); a job that does not stop in time is killed
and restarts from its last saved state (or from the start). Then the processes are gone (their GPU memory with
them), the lock is released, and after ``yield-s`` the next hold resumes the pending jobs. Jobs are lines of
lc_cycle.py run arguments; runs that finished in an earlier hold or on the CPU are skipped."""
from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
import time


def pending(jobs):
    out = []
    for j in jobs:
        m = re.search(r"--out (\S+)", j)
        if m and not os.path.exists(os.path.join(m.group(1), "summary.json")):
            out.append((j, m.group(1)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("code")
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--hold-s", type=float, default=720.0)
    ap.add_argument("--yield-s", type=float, default=90.0)
    ap.add_argument("--min-free-gb", type=float, default=24.0)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(a.code, "src"))
    os.environ.setdefault("CAM_LIVE_GPU_LOCK", "/workspace/agentrs/runs/cam_unified/gpu_heavy.lock")
    from cam_live.nn.gpu import gpu_lock

    def free_gb() -> float:                     # nvidia-smi: the driver itself never opens a CUDA context
        try:
            o = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=30).stdout
            return float(o.split()[0]) / 1024.0
        except Exception:                        # noqa: BLE001
            return 0.0
    jobs = []
    for f in a.jobs:
        jobs += [x.strip() for x in open(f) if x.strip() and not x.startswith("#")]
    stop = os.path.join(os.path.dirname(os.path.abspath(a.jobs[0])), "STOP_GPU_HOLD")
    env = dict(os.environ, LC_DEVICE="cuda", LC_STOP_FILE=stop, LC_THREADS=str(a.threads),
               OMP_NUM_THREADS=str(a.threads), PYTHONHASHSEED="0", HF_HUB_OFFLINE="1",
               PYTHONPATH=os.path.join(a.code, "src"))
    py = "/workspace/camlive/.venv_ornith/bin/python"
    hold = 0
    while True:
        todo = pending(jobs)
        if not todo:
            print(time.strftime("%H:%M:%S"), "all jobs done", flush=True)
            return 0
        if os.path.exists(stop):
            os.remove(stop)
        hold += 1
        t_ask = time.time()
        with gpu_lock(timeout_s=6 * 3600.0, poll_s=2.0):
            t0 = time.time()
            print(time.strftime("%H:%M:%S"), f"hold {hold}: lock after {t0 - t_ask:.0f} s, {len(todo)} pending",
                  flush=True)
            while free_gb() < a.min_free_gb and time.time() - t0 < 240:
                time.sleep(5)
            free = free_gb()
            slots = min(a.slots, max(1, int((free - 4) // 2.5)))
            print(time.strftime("%H:%M:%S"), f"{free:.1f} GB free -> {slots} slots", flush=True)
            procs = {}
            queue = list(todo)
            while queue or procs:
                elapsed = time.time() - t0
                while queue and len(procs) < slots and elapsed < a.hold_s - 120:
                    j, out = queue.pop(0)
                    os.makedirs(out, exist_ok=True)
                    lf = open(os.path.join(out, "run.log"), "a")
                    cmd = [py, os.path.join(a.code, "scripts", "lc_cycle.py"), "run"] + shlex.split(j)
                    procs[subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)] = (out, lf)
                for p in list(procs):
                    rc = p.poll()
                    if rc is not None:
                        out, lf = procs.pop(p)
                        lf.close()
                        print(time.strftime("%H:%M:%S"), f"rc={rc} {out}", flush=True)
                if elapsed >= a.hold_s and not os.path.exists(stop):
                    open(stop, "w").write("stop\n")
                    queue = []
                    print(time.strftime("%H:%M:%S"), "hold limit: stop requested", flush=True)
                if elapsed >= a.hold_s + 90:                  # <= 840 s in all: whatever did not stop is killed
                    for p, (out, lf) in procs.items():
                        p.kill()
                        print(time.strftime("%H:%M:%S"), f"killed {out}", flush=True)
                    for p, (out, lf) in procs.items():
                        p.wait()
                        lf.close()
                    procs = {}
                if not queue and not procs:
                    break
                time.sleep(2)
            print(time.strftime("%H:%M:%S"), f"hold {hold} released after {time.time() - t0:.0f} s", flush=True)
        if pending(jobs):
            time.sleep(a.yield_s)


if __name__ == "__main__":
    raise SystemExit(main())
