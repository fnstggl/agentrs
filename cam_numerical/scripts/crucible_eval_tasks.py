"""N6 - build the fixed Crucible evaluation tasks (validated, public validation seed range at a fresh offset) and run
Crucible's own reference learners on them, so every learner of this workstream is compared on identical worlds.

Families: the 6 single-seat training families (new worlds of trained mechanisms) and the 4 single-seat validation
families (held-out mechanisms). Test families / sealed sets are never used here.
Offset 400: Crucible's report already consumed validation offsets 0-11 and 100-111.

usage: crucible_eval_tasks.py --n 4 --offset 400 --out DIR [--baselines hold,random,probe_exploit]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from crucible.research.envs import MechVecEnv, run_episodes
from crucible.research.learners import make
from crucible.research.tasks import eval_tasks, families_by


def tasks(n: int, offset: int, workers: int = 16):
    tr = eval_tasks(families_by("train"), n, offset=offset, workers=workers, skip_failures=True)
    va = eval_tasks(families_by("val"), n, offset=offset, workers=workers, skip_failures=True)
    return tr, va


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--offset", type=int, default=400)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baselines", default="hold,random,probe_exploit")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr, va = tasks(a.n, a.offset)
    (out / "tasks.json").write_text(json.dumps({"offset": a.offset, "n": a.n, "train_family_tasks": [t.id for t in tr],
                                                "val_family_tasks": [t.id for t in va]}, indent=1))
    res = {}
    for name in [b for b in a.baselines.split(",") if b]:
        res[name] = {}
        for split, ts in (("train_families", tr), ("val_families", va)):
            learner = make(name, seed=0)
            recs = run_episodes(MechVecEnv(ts), learner)
            sc = [r["score"] for r in recs if r.get("score") is not None]
            res[name][split] = {"score": float(np.mean(sc)), "success": float(np.mean([bool(r["success"]) for r in recs])),
                                "n": len(sc)}
        print(name, json.dumps(res[name]), flush=True)
    (out / "baselines.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
