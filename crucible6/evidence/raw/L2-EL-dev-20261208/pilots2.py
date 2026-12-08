#!/usr/bin/env python
"""L2 development pilots, parallel phase (D6-80 lanes; EL_L2_proposal.md section 5; DEVELOPMENT DATA ONLY).
Replaces the serial pilots.py after A1 (finished) and A2 (running on 40-47, left to finish on its own). Two 8-CPU
lanes, 40-47 and 48-55; 96-103 is not used because it shares physical cores with 40-47 (HT siblings), which would
inflate the counted CPU-h. Remaining runs in priority order: A3, A4, A5, A6, A7; each lane takes the next one.
Cap rule (proposal section 5, applied with runs in flight): a run starts only if used + in-flight estimates + its
estimate <= 55; otherwise it and every later run are not started. CPU-h = wall x 8 / 3600 per training process (A2
and earlier from their R2 timing.jsonl)."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilots as P1  # noqa: E402  (run definitions, COMMON, paths)

R, W, PY = P1.R, Path(sys.argv[1]), P1.PY
LANES = ("40-47", "48-55")
CAP = 55.0
QUEUE = [r for r in P1.RUNS if r[0] in ("A3", "A4", "A5", "A6", "A7")]
lock = threading.Lock()
state = {"inflight": {}, "skipped": [], "stop": False}
lp = R / "ledger2.json"


def r2_cpu_h(run_dir: Path) -> float:
    ev = [json.loads(l) for l in open(run_dir / "timing.jsonl")]
    starts = [e["time"] for e in ev if e["event"] == "process_start"]
    ends = [e["time"] for e in ev if e["event"] in ("complete", "deadline")]
    return (max(ends) - min(starts)) * 8 / 3600 if starts and ends else 0.0


led = {"cap_train_cpu_h": CAP, "lanes": list(LANES), "runs": {}, "skipped": []}
old = json.loads((R / "ledger.json").read_text())
led["runs"].update({k: dict(v, lane="40-47") for k, v in old["runs"].items()})


def used():
    return sum(v["cpu_h"] for v in led["runs"].values())


def save():
    led["skipped"] = state["skipped"]
    lp.write_text(json.dumps(led, indent=1))


def wait_a2():
    while not (R / "A2" / "complete.json").exists():
        time.sleep(20)
    with lock:
        led["runs"]["A2"] = {"exit": 0, "cpu_h": r2_cpu_h(R / "A2"), "lane": "40-47",
                             "note": "started by pilots.py, finished after its orchestrator was replaced; CPU-h from "
                                     "R2 timing.jsonl"}
        state["inflight"].pop("A2", None)
        save()
    print(f"A2: complete, {led['runs']['A2']['cpu_h']:.1f} CPU-h, total {used():.1f}", flush=True)


def lane(cpus, first_wait=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", OMP_NUM_THREADS="8",
               XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2")
    if first_wait:
        first_wait()
    while True:
        with lock:
            if state["stop"] or not QUEUE:
                return
            rid, est, cmds = QUEUE[0]
            inflight = sum(state["inflight"].values())
            if used() + inflight + est > CAP:
                state["skipped"] = [r[0] for r in QUEUE]
                state["stop"] = True
                QUEUE.clear()
                save()
                print(f"cap rule: {used():.1f} used + {inflight:.1f} in flight + {est} > {CAP}; not started: "
                      f"{state['skipped']}", flush=True)
                return
            QUEUE.pop(0)
            state["inflight"][rid] = est
        for out, args in cmds:
            cmd = ["taskset", "-c", cpus, PY, "-u", "scripts/l2_train.py", *args, *P1.COMMON, "--out", str(R / out)]
            t0 = time.time()
            with open(R / f"{out}.stdout", "a") as f:
                rc = subprocess.run(cmd, cwd=W, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
            wall = time.time() - t0
            with lock:
                led["runs"][out] = {"exit": rc, "wall_s": wall, "cpu_h": wall * 8 / 3600, "cmd": cmd, "lane": cpus,
                                    "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
                save()
            print(f"{out}: exit {rc} on {cpus}, {wall / 3600:.2f} h wall, total {used():.1f} CPU-h", flush=True)
            if rc != 0:
                with lock:
                    state["stop"] = True
                print(f"{out} failed; stopping", flush=True)
                return
        with lock:
            state["inflight"].pop(rid, None)


def main():
    state["inflight"]["A2"] = 6.5
    save()
    t1 = threading.Thread(target=lane, args=("48-55",))
    t2 = threading.Thread(target=lane, args=("40-47", wait_a2))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    save()
    print("pilots done", flush=True)


if __name__ == "__main__":
    main()
