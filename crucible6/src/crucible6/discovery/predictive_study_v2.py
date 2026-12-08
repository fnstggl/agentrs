"""Second calibration run of the in-context D1 / D2 scorer, under predictive.PRED v2 (protocol section 8.8).
EVALUATOR-SIDE, CPU, DEVELOPMENT DATA.

    python -m crucible6.discovery.predictive_study_v2 --out DIR

The cases, expected verdicts and target checks are predictive_study.CASES, unchanged. What changes is the scorer
(predictive.PRED v2: both feasible slots per world; the per-world rule over untied worlds), declared after the v1 run
showed the ceiling-tie artefact and BEFORE this run, and the world blocks: fresh / test-novel val blocks 4100-4131
and the train store 5200-5327, disjoint from every earlier block (v1: 4000-4031, 5000-5127). This file and
predictive.py are committed before the run; their sha256 and PRED's are written to DIR/labels_v2.json first.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

DESIGN_V2 = {"start": 4100, "store_start": 5200}


def main():
    from . import predictive as PR
    from . import predictive_study as V1
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    labels = {"predictive_study_v2_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "predictive_study_sha256": V1.module_sha256(),
              "predictive_sha256": hashlib.sha256((here / "predictive.py").read_bytes()).hexdigest(),
              "pred_protocol": PR.PRED, "pred_protocol_sha256": PR.pred_protocol_sha256(),
              "design_v2": DESIGN_V2, "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if not (out / "labels_v2.json").exists():
        (out / "labels_v2.json").write_text(json.dumps(labels, indent=1, sort_keys=True))
    V1.DESIGN.update(DESIGN_V2)
    s = V1.run(out, log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
    print(json.dumps(s["rates"], indent=1, default=str))


if __name__ == "__main__":
    main()
