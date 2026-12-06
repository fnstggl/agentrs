"""R2 pre-registration review of E8/v2: under an injected kernel defect ($f typecodes not checked), T10's F0 walks
produce long ill-typed statements, and the semantic oracle (f0.f0_rule_holds -> logic.Grammar.parse, a memoised
span parser that is polynomial of high degree in the statement length) does not finish in reasonable time. The runner
has no per-unit time limit (proc_e8.run waits on every unit with f.get()), so the defect would hang the evidence
run instead of failing it. This script times the oracle on the first walk theorems under the defect and stops at a
cap. F0 and the pilot F0 seed only. PYTHONPATH = the c6/h crucible6/src.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t10_audit  # noqa: E402

from crucible6.formal import e8cases, f0, kernel  # noqa: E402
from crucible6.formal.logic import Grammar  # noqa: E402
from crucible6.formal.rand import PH_WALK, Draws  # noqa: E402


def oracle(stmt, ehyps, q):
    t0 = time.process_time()
    ok = f0.f0_rule_holds(stmt, ehyps, f0.f0_models_strong())
    q.put((ok, time.process_time() - t0))


def main(cap=60.0, n=60):
    fd = f0.load_f0()
    g = Grammar(fd)
    real = kernel.step
    step = t10_audit.faulty_step("typecode")            # kernel.step without the $f typecode check, caps kept
    kernel.step = step
    dw = Draws(9_999_000, PH_WALK)
    rows = []
    for _w in range(n):
        hyps = e8cases.random_hyps(g, dw, dw.below(3))
        t = e8cases.walk_theorem(fd, (), hyps, dw)
        if t is None:
            continue
        q = mp.Queue()
        p = mp.Process(target=oracle, args=(t.stmt, t.ehyps, q))
        t0 = time.time()
        p.start()
        p.join(cap)
        if p.is_alive():
            p.terminate()
            rows.append({"stmt_len": len(t.stmt), "oracle": "TIMEOUT", "wall_s": round(time.time() - t0, 1),
                         "stmt_head": " ".join(t.stmt[:24])})
            break
        ok, cpu = q.get()
        rows.append({"stmt_len": len(t.stmt), "oracle": ok, "cpu_s": round(cpu, 3)})
    kernel.step = real
    out = {"cap_s": cap, "theorems": rows, "max_len": max(r["stmt_len"] for r in rows),
           "timed_out": any(r["oracle"] == "TIMEOUT" for r in rows),
           "false_caught": sum(r["oracle"] is False for r in rows)}
    print(json.dumps(out, indent=1))
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
