"""Model-side evaluation process for frozen reader arms (A0 blind, A* oracle-in-context, R-arms later).

Reads ONLY stripped views (testsets.view) and the public system text(s); never imports the environment package.
Writes one JSON line per item (prediction, candidate scores as float.hex for bitwise checks, CPU seconds), appending
and resuming by item id, so a long run can be interrupted.

  taskset -c 103 python demo/reader_eval.py --model SmolLM2-360M --views RUN/views.jsonl \
      --system RUN/manual.txt [--system-extra RUN/oracle.txt] --out RUN/preds_<arm>_<model>.jsonl [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from demo.decoder import Reader  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--views", required=True)
    ap.add_argument("--system", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    system = "\n\n".join(open(p).read().strip() for p in a.system)
    views = [json.loads(x) for x in open(a.views)]
    if a.ids:
        keep = set(open(a.ids).read().split())
        views = [v for v in views if v["id"] in keep]
    if a.limit:
        views = views[: a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(x)["id"] for x in open(a.out) if x.strip()}
    t0 = time.process_time()
    r = Reader(a.model)
    r.set_system(system)
    setup_cpu = time.process_time() - t0
    # content-free calibration scores (Holtzman et al. 2021 / Zhao et al. 2021): candidate sums given user "N/A",
    # computed once per system text; the grader may rank by sum - null ("pmi" rule). Syntax-only, shared by all arms.
    null = {}
    P = len(r.prefix_ids)
    for v in views:
        key = "valid_actions" if "valid_actions" in v else "valid" if "valid" in v else None
        if key and key not in null:
            last = r._extend(r._encode("N/A"))
            null[key] = {"strings": v[key], "sum": r.choose(last, v[key])["sum"]}
            r._crop(P)
    json.dump(null, open(a.out + ".null.json", "w"))
    with open(a.out, "a") as f:
        for v in views:
            if v["id"] in done:
                continue
            t = time.process_time()
            res = r.answer(v)
            res = {"id": v["id"], **res, "cpu_s": time.process_time() - t}
            f.write(json.dumps(res) + "\n")
            f.flush()
    print(json.dumps({"done": len(views), "setup_cpu_s": setup_cpu, "total_cpu_s": time.process_time() - t0}))


if __name__ == "__main__":
    main()
