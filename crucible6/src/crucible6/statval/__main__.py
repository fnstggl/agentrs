"""CLI: python -m crucible6.statval {bank,evaluate,report} --out DIR ... (docs/STAT_C6SCI3.md section 11)."""
from __future__ import annotations

import argparse
import json
import time


def main():
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)        # noqa: E731
    ap = argparse.ArgumentParser(prog="crucible6.statval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bank")
    b.add_argument("--out", required=True)
    b.add_argument("--types", nargs="+", default=None)
    b.add_argument("--n-worlds", type=int, default=None)
    b.add_argument("--start", type=int, default=None)
    b.add_argument("--hours", type=float, default=None)
    b.add_argument("--shard", default="0/1")
    e = sub.add_parser("evaluate")
    e.add_argument("--out", required=True)
    e.add_argument("--types", nargs="+", default=None)
    e.add_argument("--cells", nargs="+", default=None)
    e.add_argument("--shard", default="0/1")
    e.add_argument("--hours", type=float, default=None)
    e.add_argument("--extend", nargs="*", default=[], help="type/cell=n (an UNRESOLVED cell extended to n)")
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    r.add_argument("--evidence", default=None, help="also export the compact evidence to this directory")
    a = ap.parse_args()
    if a.cmd == "bank":
        from .bank import TYPES, build
        dl = None if a.hours is None else time.time() + 3600 * a.hours
        print(json.dumps(build(a.out, tuple(a.types or TYPES), a.n_worlds, a.start, dl, a.shard, log=log)))
    elif a.cmd == "evaluate":
        from .bank import TYPES
        from .evaluate import evaluate
        ext = {}
        for x in a.extend:
            k, n = x.split("=")
            t, c = k.split("/")
            ext[(t, c)] = int(n)
        print(json.dumps(evaluate(a.out, tuple(a.types or TYPES), a.cells, a.shard, a.hours, ext, log=log)))
    else:
        from .report import report
        res = report(a.out)
        if a.evidence:
            from .report import export_evidence
            export_evidence(a.out, a.evidence)
        print(json.dumps({"overall": res["overall"], "types": {t: v["verdict"] for t, v in res["types"].items()}}))


if __name__ == "__main__":
    main()
