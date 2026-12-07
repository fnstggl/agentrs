#!/usr/bin/env python
"""Independent re-execution for the E12/v2 review (c6/r11). Reviewer-written; does not import proc_e12v2.

Unit B1 (seed 12006, single device, 80 updates, chunk 10, ckpt every 10), from a fresh worktree whose crucible6/src and
crucible6/scripts trees equal the registration commit f62485b04.

  ref      uninterrupted, taskset 52-55 (the recorded B1 lane)
  int      taskset 48-51 (the OTHER B lane: stricter than the procedure, which uses the same lane):
             attempt 1  CRUCIBLE6_E12V2_KILL=mid_update:5:0.5   (k >= 4 in a fresh process; not in the recorded plan)
             attempt 2  external SIGKILL sent by this driver the moment a checkpoint *.tmp file appears in the run
                        directory of the resumed process (a kill inside a checkpoint write; not in the plan)
             then re-invoked without the variable until complete.json exists
  ctl      detection control of the reviewer's choosing (not one of (a)-(c)): a copy of the RECORDED B1 controls/base
           (killed after its 2nd commit record, u=20) with one bit flipped in the OLDER committed state file
           state_00010.msgpack; the identical command is re-invoked. Expected: record u=10 REFUSED, it and every later
           record set aside, restart from the initial state, complete equal to the reference. taskset 52-55.

The command line and environment follow proc_e12v2.command exactly (B: XLA_FLAGS unset, OMP_NUM_THREADS=2,
JAX_PLATFORMS=cpu, CUDA_VISIBLE_DEVICES="", PYTHONPATH=<crucible6>/src:<crucible6>/scripts, cwd crucible6/).
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

C6 = Path(sys.argv[1]).resolve()                 # the worktree's crucible6/
OUT = Path(sys.argv[2]).resolve()                # /workspace/crucible6-runs/e12v2-review/B1
RAW = Path(sys.argv[3]).resolve()                # recorded raw dir (read only)
PY = "/workspace/venvs/crucible/bin/python"
KILL = "CRUCIBLE6_E12V2_KILL"
SEED, UPD, CHUNK, CK = 12006, 80, 10, 10


def command(out: Path, cpus: str):
    cmd = ["taskset", "-c", cpus, PY, str(C6 / "scripts" / "m3_pilot.py"), "train", "--family", "F2_assay_novice",
           "--level", "L1i-r", "--arm", "nochannel", "--seed", str(SEED), "--updates", str(UPD), "--chunk", str(CHUNK),
           "--ckpt-every", str(CK), "--devices", "1", "--out", str(out)]
    env = {k: v for k, v in os.environ.items() if k not in (KILL, "XLA_FLAGS", "OMP_NUM_THREADS")}
    env.update(PYTHONPATH=f"{C6 / 'src'}:{C6 / 'scripts'}", JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="2")
    return cmd, env


def committed(d: Path) -> int:
    p = d / "checkpoints.jsonl"
    best = 0
    if p.exists():
        for ln in p.read_bytes().split(b"\n")[:-1]:
            try:
                best = max(best, int(json.loads(ln)["u"]))
            except Exception:                                    # noqa: BLE001
                pass
    return best


def rows(d: Path) -> int:
    p = d / "curve.jsonl"
    return p.read_bytes().count(b"\n") if p.exists() else 0


def listing(d: Path) -> dict:
    return {p.name: p.stat().st_size for p in sorted(d.iterdir()) if p.is_file()} if d.exists() else {}


def run_blocking(cmd, env, log: Path, extra_env=None):
    e = dict(env, **(extra_env or {}))
    t0 = time.time()
    with open(log, "ab") as lf:
        r = subprocess.run(cmd, env=e, cwd=C6, stdout=lf, stderr=subprocess.STDOUT, timeout=7200)
    return {"returncode": r.returncode, "t_launch": t0, "t_end": time.time(), "wall_s": round(time.time() - t0, 2)}


def resumed_seen(d: Path, pid: int) -> bool:
    p = d / "timing.jsonl"
    if not p.exists():
        return False
    for ln in p.read_bytes().split(b"\n")[:-1]:
        try:
            r = json.loads(ln)
        except Exception:                                        # noqa: BLE001
            continue
        if r.get("pid") == pid and r.get("event") in ("started", "resumed"):
            return True
    return False


def job_ref(res):
    d = OUT / "ref"
    cmd, env = command(d, "52-55")
    res["ref"] = dict(run_blocking(cmd, env, OUT / "logs" / "ref.stdout"), cmd=" ".join(cmd))


def job_int(res):
    d = OUT / "int"
    cmd, env = command(d, "48-51")
    log = OUT / "logs" / "int.stdout"
    atts = []
    # attempt 1: internal mid_update, k = 5 (fresh process, so k >= 4 holds), frac 0.5
    a = {"kind": "internal", "spec": "mid_update:5:0.5", "committed_before": committed(d), "rows_before": rows(d)}
    a.update(run_blocking(cmd, env, log, {KILL: a["spec"]}))
    a.update(committed_after=committed(d), rows_after=rows(d), complete=(d / "complete.json").exists(),
             listing_after=listing(d))
    atts.append(a)
    # attempt 2: external SIGKILL the moment a checkpoint .tmp appears in the run directory (after the resume point)
    a = {"kind": "external", "spec": "SIGKILL on first top-level *.tmp after resume", "committed_before": committed(d),
         "rows_before": rows(d)}
    t0 = time.time()
    with open(log, "ab") as lf:
        p = subprocess.Popen(cmd, env=env, cwd=C6, stdout=lf, stderr=subprocess.STDOUT)
        while p.poll() is None and not resumed_seen(d, p.pid):
            time.sleep(0.02)
        seen = None
        while p.poll() is None:
            tmps = [x.name for x in d.iterdir() if x.name.endswith(".tmp")]
            if tmps:
                seen = tmps
                os.kill(p.pid, signal.SIGKILL)                 # by PID
                a["t_kill"] = time.time()
                break
            time.sleep(0.0005)
        rc = p.wait(timeout=7200)
    a.update(pid=p.pid, returncode=rc, t_launch=t0, t_end=time.time(), tmp_seen=seen, committed_after=committed(d),
             rows_after=rows(d), complete=(d / "complete.json").exists(), listing_after=listing(d))
    a["tmp_sizes_after"] = {n: (d / n).stat().st_size for n in (seen or []) if (d / n).exists()}
    atts.append(a)
    fin = []
    for _ in range(4):
        if (d / "complete.json").exists():
            break
        fin.append(run_blocking(cmd, env, log))
    res["int"] = {"attempts": atts, "final_attempts": fin, "complete": (d / "complete.json").exists(),
                  "cmd": " ".join(cmd)}


def job_ctl(res):
    d = OUT / "ctl-oldflip"
    src = RAW / "units" / "B1" / "controls" / "base"
    shutil.copytree(src, d)
    st = d / "state_00010.msgpack"
    b = bytearray(st.read_bytes())
    i = len(b) // 2 + 12345                                   # reviewer's choice
    before = b[i]
    b[i] ^= 1 << 3
    st.write_bytes(bytes(b))
    cmd, env = command(d, "52-55")
    r = run_blocking(cmd, env, OUT / "logs" / "ctl-oldflip.stdout")
    res["ctl"] = dict(r, corrupted="state_00010.msgpack", byte_index=i, bit=3, byte_before=before, byte_after=b[i],
                      base_committed=committed(src), complete=(d / "complete.json").exists(), cmd=" ".join(cmd))


def main():
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    res = {"started": time.time()}
    th = [threading.Thread(target=job_ref, args=(res,)), threading.Thread(target=job_int, args=(res,))]
    for t in th:
        t.start()
    for t in th:
        t.join()
    job_ctl(res)
    res["finished"] = time.time()
    (OUT / "reexec_result.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in res.items()}, default=str)[:4000])


if __name__ == "__main__":
    main()
