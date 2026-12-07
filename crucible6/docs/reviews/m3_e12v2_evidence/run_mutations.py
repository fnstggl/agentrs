#!/usr/bin/env python
"""Driver for the mutation (sensitivity) check, review c6/r11. Not part of the procedure.

For each mutation: build a run directory equivalent to a B1 run killed right after its 7th commit record (u=70), from the
RECORDED B1 reference (identity.json, meta.json, init.msgpack, state/ckpt 10..70, the first 7 commit records, the first 70
curve rows), re-invoke B1's identical command through mutate_resume.py, and compare every compared file with the
recorded reference. "none" must be all-equal (it validates the reconstructed directory and the wrapper); every real
mutation should make the final state differ.

    python run_mutations.py C6_DIR RAW_DIR OUT_DIR LANE MUT [MUT ...]
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

C6, RAW, OUT, LANE = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
MUTS = sys.argv[5:]
PY = "/workspace/venvs/crucible/bin/python"
REF = RAW / "units" / "B1" / "ref"
UNCOMPARED = {"train.log", "timing.jsonl", "SHA256SUMS"}


def build(d: Path, u: int = 70):
    d.mkdir(parents=True)
    for n in ("identity.json", "meta.json", "init.msgpack"):
        shutil.copyfile(REF / n, d / n)
    for v in range(10, u + 1, 10):
        for n in (f"state_{v:05d}.msgpack", f"ckpt_{v:05d}.msgpack"):
            shutil.copyfile(REF / n, d / n)
    recs = (REF / "checkpoints.jsonl").read_bytes().split(b"\n")[: u // 10]
    (d / "checkpoints.jsonl").write_bytes(b"".join(x + b"\n" for x in recs))
    rows = (REF / "curve.jsonl").read_bytes().split(b"\n")[:u]
    (d / "curve.jsonl").write_bytes(b"".join(x + b"\n" for x in rows))


def compare(d: Path):
    a = sorted(p.name for p in REF.iterdir() if p.is_file() and p.name not in UNCOMPARED)
    b = sorted(p.name for p in d.iterdir() if p.is_file() and p.name not in UNCOMPARED)
    diff = [n for n in sorted(set(a) & set(b)) if (REF / n).read_bytes() != (d / n).read_bytes()]
    return {"sets_equal": a == b, "differ": diff, "all_equal": a == b and not diff}


def main():
    res = {}
    for m in MUTS:
        d = OUT / f"mut-{m}"
        build(d)
        mut = "none" if m == "none-logcompiles" else m      # diagnostic: JAX_LOG_COMPILES=1, bytes must not change
        cmd = ["taskset", "-c", LANE, PY, str(Path(__file__).resolve().parent / "mutate_resume.py"), mut, "train",
               "--family", "F2_assay_novice", "--level", "L1i-r", "--arm", "nochannel", "--seed", "12006",
               "--updates", "80", "--chunk", "10", "--ckpt-every", "10", "--devices", "1", "--out", str(d)]
        env = {k: v for k, v in os.environ.items() if k not in ("CRUCIBLE6_E12V2_KILL", "XLA_FLAGS", "OMP_NUM_THREADS")}
        env.update(PYTHONPATH=f"{C6 / 'src'}:{C6 / 'scripts'}", JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="",
                   OMP_NUM_THREADS="2")
        if m == "none-logcompiles":
            env["JAX_LOG_COMPILES"] = "1"
        t0 = time.time()
        log = OUT / "logs" / f"mut-{m}.stdout"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "wb") as lf:
            r = subprocess.run(cmd, env=env, cwd=C6, stdout=lf, stderr=subprocess.STDOUT, timeout=3600)
        txt = log.read_text(errors="replace")
        line = [x for x in txt.splitlines() if x.startswith("MUTATION")]
        res[m] = dict(returncode=r.returncode, wall_s=round(time.time() - t0, 1), wrapper=line,
                      resumed_70="RESUME from the committed checkpoint u=70" in (d / "train.log").read_text(),
                      **compare(d))
        print(m, json.dumps(res[m]), flush=True)
    (OUT / f"mutations-{LANE}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
