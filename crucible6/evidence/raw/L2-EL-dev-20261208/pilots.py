#!/usr/bin/env python
"""L2 development pilots (EL_L2_proposal.md section 5; DEVELOPMENT DATA ONLY). Runs A1..A7 serially in priority order
on CPUs 40-47 with the cap rule: before each run, if used CPU-h + the run's estimate > 55, that run and every later
one are not started. CPU-h = wall seconds x 8 / 3600 per process. Ledger: ledger.json (rewritten after every run)."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

R = Path("/workspace/crucible6-runs/l2-el-dev")
W = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace/agentrs-wt-c6-el8/crucible6")
PY = "/workspace/venvs/crucible/bin/python"
CAP_TRAIN = 55.0
COMMON = ["--chunk", "10", "--ckpt-every", "50", "--devices", "4", "--workers", "8"]
L2 = ["--family", "M4-thermal-L2"]
RUNS = [  # (id, estimate CPU-h, [commands (out dir, args)])
    ("A1", 6.5, [("A1", L2 + ["--arm", "predictive", "--seed", "0", "--updates", "1220", "--pred-stride", "4",
                              "--transition-store", "16"])]),
    ("A2", 6.5, [("A2", L2 + ["--arm", "predictive", "--seed", "1", "--updates", "1220", "--pred-stride", "4"])]),
    ("A3", 8.5, [("A3-stage1", ["--family", "M4-thermal", "--arm", "predictive", "--seed", "0", "--updates", "370",
                                "--pred-stride", "4"]),
                 ("A3", L2 + ["--arm", "predictive", "--seed", "0", "--updates", "1220", "--pred-stride", "4",
                              "--init-from", str(R / "A3-stage1")])]),
    ("A4", 8.5, [("A4-stage1", ["--family", "M4-thermal", "--arm", "predictive", "--seed", "1", "--updates", "370",
                                "--pred-stride", "4"]),
                 ("A4", L2 + ["--arm", "predictive", "--seed", "1", "--updates", "1220", "--pred-stride", "4",
                              "--init-from", str(R / "A4-stage1")])]),
    ("A5", 3.5, [("A5", L2 + ["--arm", "modelfree", "--seed", "0", "--updates", "1220"])]),
    ("A6", 6.5, [("A6", L2 + ["--arm", "predictive", "--seed", "0", "--updates", "1220", "--pred-stride", "4",
                              "--shuffled"])]),
    ("A7", 5.4, [("A7", L2 + ["--arm", "predictive", "--seed", "0", "--updates", "1220", "--stop-at", "400",
                              "--pred-stride", "1"])]),
]


def main():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", OMP_NUM_THREADS="8",
               XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2")
    lp = R / "ledger.json"
    led = json.loads(lp.read_text()) if lp.exists() else {"cap_train_cpu_h": CAP_TRAIN, "runs": {}, "skipped": []}
    used = lambda: sum(v["cpu_h"] for v in led["runs"].values())  # noqa: E731
    for rid, est, cmds in RUNS:
        if all(led["runs"].get(o, {}).get("exit") == 0 for o, _ in cmds):
            continue
        if used() + est > CAP_TRAIN:
            led["skipped"] = [r[0] for r in RUNS[[r[0] for r in RUNS].index(rid):]]
            print(f"cap rule: {used():.1f} + {est} > {CAP_TRAIN}; not started: {led['skipped']}", flush=True)
            break
        for out, args in cmds:
            if led["runs"].get(out, {}).get("exit") == 0:
                continue
            cmd = ["taskset", "-c", "40-47", PY, "-u", "scripts/l2_train.py", *args, *COMMON, "--out", str(R / out)]
            t0 = time.time()
            with open(R / f"{out}.stdout", "a") as f:
                rc = subprocess.run(cmd, cwd=W, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
            wall = time.time() - t0
            prev = led["runs"].get(out, {})
            led["runs"][out] = {"exit": rc, "wall_s": prev.get("wall_s", 0.0) + wall,
                                "cpu_h": prev.get("cpu_h", 0.0) + wall * 8 / 3600, "cmd": cmd,
                                "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            lp.write_text(json.dumps(led, indent=1))
            print(f"{out}: exit {rc}, {wall / 3600:.2f} h wall, total {used():.1f} CPU-h", flush=True)
            if rc != 0:
                print(f"{out} failed; stopping", flush=True)
                return
    lp.write_text(json.dumps(led, indent=1))
    print("pilots done", flush=True)


if __name__ == "__main__":
    main()
