"""The original f200_ours learning stream, replayed in this container (the original final state lives on a Mac's
Colima VM this session cannot reach), with AUTHENTIC intermediate checkpoints.

    stream_snap.py stream <the run.py stream arguments>

Exactly run.py's ``stream`` command (same learner, same code path, guarded model client). In addition, before the
first action on an instance of a task family the learner has never met, the learner's state AS IT THEN IS (the end
state of the previous round) is written to $CARC_WORK/<name>/snapshots/f<families met>_i<instances played>.json.
Nothing of the learner's behaviour changes: the snapshot reads state only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

R = common.load_run()
_orig_make_learner = R.make_learner


def make_learner(a, *, arm, state, frozen, trace):
    L = _orig_make_learner(a, arm=arm, state=state, frozen=frozen, trace=trace)
    snapdir = Path(trace).parent / "snapshots"
    snapdir.mkdir(exist_ok=True)
    orig_act = L.act
    done: set[int] = set()

    def act(obs):
        if obs.step not in done:
            done.add(obs.step)
            st = L.stores.state
            met = set(st["demos"]) | set(st["status"]) | set(st["ens"])
            if obs.task_id not in met:
                snap = L.state()
                p = snapdir / f"f{len(met):02d}_i{obs.step:03d}.json"
                p.write_text(json.dumps({"families_met": len(met), "instances_played": obs.step,
                                         "state_sha256": common.sha(snap["stores"]), **snap}))
        return orig_act(obs)
    L.act = act
    return L


R.make_learner = make_learner

if __name__ == "__main__":
    meta = {"code": common.code_hashes(["experiments/swm3/transfer/stream_snap.py",
                                        "experiments/swm3/transfer/common.py"]), "argv": sys.argv[1:],
            "budget": common.BUDGET.status()}
    print(json.dumps(meta), flush=True)
    sys.argv = [sys.argv[0]] + sys.argv[1:]
    R.main()
