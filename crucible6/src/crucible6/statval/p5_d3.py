"""WS-STAT round 5 (docs/STAT_PHASE3_R5.md sections 1-3): D3 per-claim size, m* and the per-type fresh-seed
confirmation at S = 6, by round 2's harness unchanged (a2_eval.run_unit; cells are round 2's with S = 6, named
<name>-S6, so their labels are fresh). EVALUATOR-SIDE, DEVELOPMENT DATA.

    python -m crucible6.statval.p5_d3 run --out DIR --bank-dir DIR --v3-sha SHA [--part a|b] [--types ...] [--ext]
    python -m crucible6.statval.p5_d3 fh --out DIR --bank-dir DIR --v3-sha SHA [--families N]
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import time
from pathlib import Path

S = 6
TYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
PART_A = (("A4_k0", 500), ("A4_k1", 1250), ("A1_k1", 1000), ("L-A4_random", 1000), ("L-A4_wait_only", 1000),
          ("L-A4_contingency_shuffled_replay", 1000), ("G-A4_random", 1000), ("G-A4_wait_only", 1000),
          ("FH-A_k4_E4", 1000), ("FH-A_kinf_E4", 1000))
PART_B = ((2, 1000), (3, 600), (4, 1000), (5, 600), (6, 600))
EXT_N = 8000


def cells(t: str, part: str) -> list:
    from . import a2_eval as AE
    out = []
    if part == "a":
        for nm, n in PART_A:
            out.append(dataclasses.replace(AE.cell_by_name(t, nm), S=S, name=f"{nm}-S{S}", n=n))
        if t in ("mixing", "catalysis"):
            out.append(dataclasses.replace(AE.cell_by_name(t, "V-A"), S=S, name=f"V-A-S{S}", n=2000))
    else:
        base = AE.cell_by_name(t, "A4_k1")
        for k, n in PART_B:
            out.append(dataclasses.replace(base, S=S, name=f"A4_k{k}-S{S}", k=float(k), n=n, role="power"))
    return out


def cell_by_name(t: str, name: str):
    for part in ("a", "b"):
        for c in cells(t, part):
            if c.name == name:
                return c
    raise KeyError(name)


def run(out: Path, bank_dir: Path, v3_sha: str, part: str, types=TYPES, only=None, ext: bool = False, log=print):
    from . import a2_eval as AE
    dproto, dsha = AE.disc_d3_v3(v3_sha)
    done = 0
    for t in types:
        b = AE.A2Bank(bank_dir / f"bank_{t}.npz")
        for c in cells(t, part):
            if only and c.name not in only:
                continue
            if ext:
                c = dataclasses.replace(c, n=EXT_N)
            sol, q, qv = AE.solution(out, b, c)
            if not sol.get("feasible", True) and sol.get("x") is None:
                log(f"[p5 d3 {t} {c.name}] INFEASIBLE")
                continue
            for ch in range(math.ceil(c.n / AE.CHUNK)):
                dest = out / "eval" / t / AE.cell_dir(c, ext) / f"chunk_{ch:03d}.npz"
                if dest.exists():
                    continue
                t0 = time.time()
                AE.run_unit(out, b, c, ch, sol, q, qv, dproto, dsha, ext=ext)
                done += 1
                log(f"[p5 d3 {t} {c.name}{'+ext' if ext else ''} chunk {ch}] ({time.time() - t0:.0f}s)")
    return done


def main():
    ap = argparse.ArgumentParser(prog="crucible6.statval.p5_d3")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--bank-dir", required=True)
    r.add_argument("--v3-sha", required=True)
    r.add_argument("--part", choices=("a", "b"), required=True)
    r.add_argument("--types", nargs="+", default=list(TYPES))
    r.add_argument("--cells", nargs="*", default=None)
    r.add_argument("--ext", action="store_true")
    f = sub.add_parser("fh")
    f.add_argument("--out", required=True)
    f.add_argument("--bank-dir", required=True)
    f.add_argument("--v3-sha", required=True)
    f.add_argument("--families", type=int, default=1000)
    a = ap.parse_args()
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)        # noqa: E731
    if a.cmd == "run":
        print(run(Path(a.out), Path(a.bank_dir), a.v3_sha, a.part, tuple(a.types), a.cells, a.ext, log))
    else:
        from . import a2_fh
        print(a2_fh.run(Path(a.out), Path(a.bank_dir), a.v3_sha, a.families, None, log, S=S,
                        label="crucible6/statval/p5/v1/fh-family/S6"))


if __name__ == "__main__":
    main()
