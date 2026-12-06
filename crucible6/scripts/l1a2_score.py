#!/usr/bin/env python
"""L1-A2 scoring (evaluator role): re-score the L1-A checkpoints and the controls on the sealed set.

    CUDA_VISIBLE_DEVICES="" taskset -c <cores> python crucible6/scripts/l1a2_score.py [--out DIR]

A separate process that never trains (crucible6.evalx.l1a2_scoring imports no trainer). It refuses to run unless:
no *SALT* environment variable is set (the salt is read from /root/.crucible6_sealed/l1a2/salt only); no l1_run.py
process is alive; docs/EXPERIMENT_REGISTRY.json holds the registered L1-A2 entry with this code's protocol hash and
the sealed commitment recorded; the sealed set verifies (0700/0600, salt -> seeds -> registered commitment, content
hashes, regenerated spot checks); every checkpoint matches its run's SHA256SUMS and predates the sealed set.
Writes /workspace/crucible6-runs/l1a2/<run_id>/{manifest.json, decision.json, eval/*.npz, SHA256SUMS} (sealed world
INDICES only, never seeds) and prints the verdict (PASS / FAIL / INVALID).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    from crucible6.evalx import l1a2 as P
    from crucible6.evalx.l1a2_scoring import ROOT, code_commit, score
    ap = argparse.ArgumentParser()
    ap.add_argument("--sealed-dir", default=P.SEALED_DIR)
    ap.add_argument("--registry", default=str(ROOT / "docs" / "EXPERIMENT_REGISTRY.json"))
    ap.add_argument("--run-dirs", nargs="+", default=list(P.L1A_RUN_DIRS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--spot-check", type=int, default=8, help="sealed worlds regenerated and compared (-1: all)")
    a = ap.parse_args()
    out = a.out or f"/workspace/crucible6-runs/l1a2/score-{time.strftime('%Y%m%dT%H%M%S')}-{code_commit()[:9]}"
    if Path(out).exists() and any(Path(out).iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    res = score(a.sealed_dir, a.registry, a.run_dirs, out, spot_check=a.spot_check, log=log)
    print(json.dumps({"verdict": res["verdict"], "valid": res["validity"]["valid"],
                      "tests": {k: {kk: t[kk] for kk in ("delta", "margin", "ci95", "p_holm", "pass")}
                                for k, t in res["decision"]["tests"].items()}, "out": out}, indent=1))


if __name__ == "__main__":
    main()
