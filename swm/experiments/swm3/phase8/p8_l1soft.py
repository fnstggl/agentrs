"""Cycle 6: L1 end to end with a graded read phase (pre-registered in P8_LEDGER.md).

    python p8_l1soft.py run --order L1_main --spread fixed --workers 2      # or --spread learned
    python p8_l1soft.py report
"""
from __future__ import annotations

import argparse
import json

import p8common as C
from p8common import RES, WS, Stream, paired

import ws_run
from swm2.sl.l1soft import GradedL1

B = 5000


def name(order, spread):
    return f"p8_graded_{spread}_{order}_B{B}"


def cmd_run(a):
    class Learner(GradedL1):
        spread = 0.3 if a.spread == "fixed" else None
    ws_run.WakeSleepLearner = Learner
    argv = ["stream", "--run", name(a.order, a.spread), "--n", "1071", "--budget", str(B), "--sleep-every", "16", "--n-dreams", "600", "--recog-base",
            "--ckpts", "0,128,512,1071", "--workers", str(a.workers)] + (["--shuffle-experience"] if a.order == "L1_shuf" else [])
    run_main(argv)


def run_main(argv):
    import sys
    old, sys.argv = sys.argv, ["ws_run.py"] + argv
    try:
        ws_run.main()
    finally:
        sys.argv = old


def rows(run):
    p = WS / run / "stream.jsonl"
    r = [json.loads(l) for l in p.open()] if p.exists() else []
    return {x["pos"]: x for x in r} if len(r) == 1071 else None


def cmd_report(a):
    out = {}
    for o in ("L1_main", "L1_shuf"):
        st = Stream(o)
        cl = {p: st.fam[p - 1] for p in range(1, 1072)}
        R = {"L1": rows(f"p8_{o}_B{B}"), "L1 + graded, fixed": rows(name(o, "fixed")), "L1 + graded, learned": rows(name(o, "learned"))}
        R = {k: v for k, v in R.items() if v}
        V = {k: {p: int(bool(x["corpus"])) for p, x in v.items()} for k, v in R.items()}
        for k, v in R.items():
            assert [v[p]["tid"] for p in sorted(v)] == st.tids, "different task order"
            q = out[f"{o}|{k}"] = {"verified": sum(V[k].values()), "later": sum(V[k][p] for p in range(513, 1072)), "selected correct": sum(bool(x["test_correct_selected"]) for x in v.values()),
                                   "by reading": sum(any(z["phase"] == "read" and z["first"] is not None for z in x["phases"]) for x in v.values()),
                                   "Mevals": round(sum(x["evals"] for x in v.values()) / 1e6, 2), "wake cpu s": round(sum(x["cpu"] for x in v.values())),
                                   "by quarter": [sum(V[k][p] for p in range(lo + 1, hi + 1)) for lo, hi in ((0, 268), (268, 536), (536, 804), (804, 1071))]}
            print(o, k, json.dumps(q))
        for x, y in (("L1 + graded, fixed", "L1"), ("L1 + graded, learned", "L1"), ("L1 + graded, learned", "L1 + graded, fixed")):
            if x in V and y in V:
                for lab, lo in (("all", 1), ("later", 513)):
                    d = out[f"{o}|{x} - {y}|{lab}"] = paired({p: V[x][p] for p in range(lo, 1072)}, {p: V[y][p] for p in range(lo, 1072)}, cl)
                    print(f"  {lab:5s} {x} - {y}: {C.fmt(d)}")
    (RES / "l1_graded.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--order", default="L1_main")
    ap.add_argument("--spread", default="fixed")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)
