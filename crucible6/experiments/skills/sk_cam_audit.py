"""WS-SK: functional audit of CAM-baseline's "8 skills" with the skill-verification instrument (DEVELOPMENT;
docs/SKILLS.md section 10). READ-ONLY with respect to CAM: the vendored sl core and learners/cam_adapter.py are not
modified; an evaluator-side subclass only READS the adapter's per-actor skill index (CamAdapter.state["z"], the skill
sl's runner chose at the last decision) after each act.

    python experiments/skills/sk_cam_audit.py --checkpoint <WS-EXP Phase 2 CAM checkpoint> [--control <the run's
        0-transition checkpoint>] [--threads 4]

Worlds: WS-SK's A-mixed development sets (CAM was trained by WS-EXP on A-mixed, Phase 2 pilot): D = the first 12
worlds of "val", V = the first 16 of "test-same" (both never training worlds), one episode per world, explicit tier
only (CAM's skill index), T = horizon. Torch threads are set to --threads after each construction (an evaluation-only
choice; it can change float summation order, never weights). The CAM checkpoints are WS-EXP's (adapter v5.0, defect
C6-CAM-1 in its training); their bytes are hashed and never written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sk_sanity as SAN  # noqa: E402

ROOT = SAN.ROOT


def make_cam_factory(cfg, seed: int, threads: int):
    import numpy as np
    import torch

    from crucible6.learners.cam_adapter import CamAdapter

    class CamSkillRead(CamAdapter):
        """CAM-baseline unchanged + evaluator-side read accessors (no write, no numerics)."""

        def skill_levels(self):
            return 1

        def skill_count(self):
            return int(self.model.c.skills)

        def skill_index(self):
            return np.asarray(self.state["z"].detach().cpu().numpy(), np.int64).reshape(-1)

    def make():
        L = CamSkillRead("CAM-baseline")
        L.initialize(cfg, seed)
        torch.set_num_threads(int(threads))
        return L
    return make


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--control", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--d-worlds", type=int, default=12)
    ap.add_argument("--v-worlds", type=int, default=16)
    a = ap.parse_args(argv)
    from crucible6.evalx.l2.isolation import private_dir
    from crucible6.skills import rollout as RO
    from crucible6.skills import verifier as VF
    from crucible6.skills.records import dumps
    D = SAN.load_pool("A-mixed", "D")[1].subset(range(a.d_worlds))
    V = SAN.load_pool("A-mixed", "heldout")[1].subset(range(a.v_worlds))
    cfg = D.cfg
    mk = make_cam_factory(cfg, a.seed, a.threads)
    out = private_dir(ROOT / "cam_audit")
    control = None
    for role, path in (("control", a.control), ("checkpoint", a.checkpoint)):
        if path is None:
            continue
        blob = Path(path).read_bytes()
        sha = hashlib.sha256(blob).hexdigest()
        t0 = time.time()
        res = VF.verify_policy(lambda: RO.LearnerPolicy(mk, blob, f"cam:{Path(path).name}"), cfg, {"D": D, "V": V},
                               episodes=1, label=f"cam-audit/{Path(path).name}", implicit=False, control=control,
                               learner=True, log=lambda *x: print(*x, flush=True))
        full = res.pop("_full")
        if role == "control":
            control = {"_full": full}
        res.update(role=role, checkpoint_path=str(path), checkpoint_sha256=sha, wall_s=time.time() - t0,
                   option_usage_V={cid: {"segments": r["V"]["n_segments"], "time_share": r["V"]["time_share"],
                                         "median_extent": r["V"]["median_extent"],
                                         "learner_terminated_fraction": r["V"]["switch_end_fraction"],
                                         "best_excess": {p: s["mean"] for p, s in r["V"]["pred"].items()}}
                                   for cid, r in full.items() if "V" in r})
        f = out / f"cam-{Path(path).stem}.json"
        f.write_text(dumps(res))
        os.chmod(f, 0o600)
        print(json.dumps({"role": role, "sha256": sha[:16], "wall_s": round(time.time() - t0),
                          "verdicts": {cid: c["verdict"] for cid, c in res["candidates"].items()},
                          "usage": res["option_usage_V"]}, default=str), flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    main()
