"""Claim 8 supplement: (a) MechLearner NIG statistics (G, h) modified in place between learning events of a governed
mech agent — detected? (adv_operator.py's first attempt looked for the wrong attribute names and did not apply);
(b) is the context-prior memory that the governed rehab agent leaves unsealed decision-relevant? Same decision state,
one memory entry added outside the operator: does the ordinary policy distribution change, and is it detected?
usage: python adv_operator2.py -> results/cam_rehab/VERIFY-C/adv_operator2.json"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from adv_operator import EV_INFO, check, drive  # noqa: E402
from vc_common import OUT_ROOT, atomic_json  # noqa: E402

torch.set_num_threads(1)
from rehab_b.operator import BypassError  # noqa: E402
from rehab_c.agents_c import make_agent_c  # noqa: E402


def nig_write(a):
    for st in a.ml.out:
        lib = a.ml.libs[st.lib]
        for v in lib.versions.values():
            if v.stats.n > 0:
                v.stats.h[0] += 1e-6
                v.stats._post = None
                return f"lib {st.lib} version {v.vid}: stats.h[0] += 1e-6"
    return "no version with data"


def main():
    out = {}
    mk_m = lambda: make_agent_c("mech", seed=105, governed=True)  # noqa: E731
    out["mech_nig_write_after_2_episodes"] = check(mk_m, nig_write, "MechLearner NIG statistics h[0] += 1e-6")
    # the first attempt found no version with data after 2 episodes: drive 20 episodes, then perturb
    a = mk_m()
    drive(a, n=20)
    a.op.adopt("reviewer re-seal")
    det = nig_write(a)
    try:
        a.begin_episode(dict(EV_INFO))
        out["mech_nig_write_after_20_episodes"] = {"detail": det, "detected": False}
    except BypassError as e:
        out["mech_nig_write_after_20_episodes"] = {"detail": det, "detected": True, "msg": str(e)[:300]}
    # archive item contents (adv_operator.py's attempt found no top-level array in the (record, targets) tuple and
    # therefore did not change anything): modify an ndarray attribute of the archived record object in place
    def archive_write2(a):
        if not len(a.archive):
            return None
        for x in a.archive.items[0]:
            for k in sorted(getattr(x, "__dict__", {}) or {}):
                v = getattr(x, k)
                if isinstance(v, np.ndarray) and v.size and v.dtype.kind == "f":
                    v.reshape(-1)[0] += 1.0
                    return f"archived {type(x).__name__}.{k}[0] += 1"
            if isinstance(x, dict):
                for k, v in x.items():
                    if isinstance(v, np.ndarray) and v.size and v.dtype.kind == "f":
                        v.reshape(-1)[0] += 1.0
                        return f"archived targets[{k!r}][0] += 1"
        return None
    a = make_agent_c("rehab", seed=105, rehab_cfg={"governed": True})
    drive(a, n=6)
    a.gov.op.adopt("reviewer re-seal")
    det = archive_write2(a)
    if det is None:
        out["rehab_archive_item_write"] = {"applied": False, "archive_len": len(a.archive)}
    else:
        try:
            a.begin_episode(dict(EV_INFO))
            out["rehab_archive_item_write"] = {"applied": True, "detail": det, "detected": False}
        except BypassError as e:
            out["rehab_archive_item_write"] = {"applied": True, "detail": det, "detected": True, "msg": str(e)[:200]}
    # (b) decision relevance of the unsealed rehab context memory
    a = make_agent_c("rehab", seed=105, rehab_cfg={"governed": True})
    drive(a)
    a.gov.op.adopt("reviewer re-seal")
    a.set_mode({"learning": False, "explore": False, "policy": "ordinary"})
    a.begin_episode(dict(EV_INFO, obs=np.full(4, 0.2, np.float32), goal=np.array([1, 0, 0, 0, 0.9, 1], np.float32)))
    cands = np.random.default_rng(7).uniform(-1, 1, (6, 2)).astype(np.float32)
    p0 = a.p_ctx(a.ep.obs, cands, a.ep.goal).numpy()
    a.ctx.add(a.ep.obs, cands[0], a.ep.goal, 2.0)           # one fabricated "verified success" entry
    p1 = a.p_ctx(a.ep.obs, cands, a.ep.goal).numpy()
    try:
        a.set_mode({"learning": True, "explore": True})
        det = False
    except BypassError:
        det = True
    out["rehab_ctx_memory_decision_relevance"] = {"p_ctx_before": p0.tolist(), "p_ctx_after": p1.tolist(),
                                                  "max_abs_change": float(np.abs(p1 - p0).max()),
                                                  "detected_at_end_of_evaluation_block": det}
    atomic_json(os.path.join(OUT_ROOT, "adv_operator2.json"), out)
    print(out)


if __name__ == "__main__":
    main()
