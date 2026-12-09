"""REHAB-VERIFY leakage audit of REHAB-A's evaluator / agents (empirical; own measurement code).

1. Does held-out evaluation (heldout_eval, both policies) or prediction_eval change ANY learned / memory state of the
   agent? For each condition: train a few episodes in-process, deep-digest the agent (generic object walk: every
   tensor, model parameter and buffer, optimiser state, generators, memories, stores, LCL / betting state, fast state),
   run the evaluator's held-out calls, digest again, list the differing paths. Pure bookkeeping fields (decision log,
   current-episode view, eval RNG, mode flags, the stale `pending` dict of unverified eval decisions) are reported
   separately from learned / memory state.
2. Do training and evaluation episodes overlap? Exact duplicates of (start state, objective, proposals) between the
   training stream and the sealed evaluation / prediction streams, for the A2 / A4 formulas, fresh and builder seeds.
3. Payload audit: the set of keys the learner process receives per call (recorded through a wrapping handle).
usage: python leak_a.py <out.json>
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "cam_rehab", "common"), os.path.join(ROOT, "src"), HERE]
import torch  # noqa: E402

torch.set_num_threads(1)
from indep_b1 import deep_digest  # noqa: E402  (own generic digest; OWN_PREFIXES includes camrehab)

BOOKKEEPING = ("L.decisions", "L.ep", "L.eval_rng", "L.eval_policy", "L.learning", "L.explore", "L.pending")


class RecordingHandle:
    def __init__(self, inner):
        self.inner, self.keys = inner, {}

    def call(self, method, payload=None):
        if isinstance(payload, dict):
            ks = sorted(payload)
            if method == "predict":
                ks = ks + ["queries[]:" + ",".join(sorted(payload["queries"][0]))] + \
                    (["history[]:" + ",".join(sorted(payload["queries"][0]["history"][0]))]
                     if payload["queries"][0]["history"] else [])
        elif isinstance(payload, list) and payload and isinstance(payload[0], dict):
            ks = ["[]:" + ",".join(sorted(payload[0]))]
        else:
            ks = [type(payload).__name__]
        self.keys.setdefault(method, set()).update(ks)
        return self.inner.call(method, payload)


def eval_state_change(cond, seed=11):
    from camrehab.envs import EnvConfig, Evaluator
    from camrehab.harness import LearnerHandle
    ev = Evaluator(EnvConfig(regime="informative"), n_families=1, sealed_seed=123_456 + seed, family_offset=40)
    h = RecordingHandle(LearnerHandle("inproc", cond, {"seed": seed}))
    h.call("begin_run", {"run_id": "run0", "family": ev.labels[0]})
    ev.run_block(h, 0, 6, stream="train")
    agent = h.inner.agent
    d0 = deep_digest(agent, "L")
    ev.heldout_eval(h, 0, 6, key="eval", policy="ordinary")
    ev.heldout_eval(h, 0, 6, key="eval", policy="learned")
    ev.prediction_eval(h, 0, 8, key="pred")
    d1 = deep_digest(agent, "L")
    diff = sorted(k for k in set(d0) | set(d1) if d0.get(k) != d1.get(k))
    book = [k for k in diff if k.startswith(BOOKKEEPING)]
    learned = [k for k in diff if not k.startswith(BOOKKEEPING)]
    # continue training: identical to a twin that never ran the evaluation?
    return {"n_leaves": len(d0), "n_changed": len(diff), "changed_bookkeeping_prefixes":
            sorted({k.split("[")[0].split(".")[0] + "." + k.split("[")[0].split(".")[1] for k in book}),
            "changed_learned_or_memory": learned[:30], "payload_keys": {m: sorted(v) for m, v in h.keys.items()}}


def twin_check(cond, seed=11):
    """Agent A: train 6 eps -> evaluate -> train 6 eps. Agent B: train 6 + 6 eps, no evaluation (same streams).
    Learned state after training must be identical if evaluation leaves no trace."""
    from camrehab.envs import EnvConfig, Evaluator
    from camrehab.harness import LearnerHandle
    D = {}
    for arm in ("with_eval", "no_eval"):
        ev = Evaluator(EnvConfig(regime="informative"), n_families=1, sealed_seed=123_456 + seed, family_offset=40)
        h = LearnerHandle("inproc", cond, {"seed": seed})
        h.call("begin_run", {"run_id": "run0", "family": ev.labels[0]})
        ev.run_block(h, 0, 6, stream="train")
        if arm == "with_eval":
            ev.heldout_eval(h, 0, 6, key="eval", policy="ordinary")
            ev.prediction_eval(h, 0, 8, key="pred")
        ev.run_block(h, 0, 6, stream="train")
        D[arm] = deep_digest(h.agent, "L")
    diff = sorted(k for k in set(D["with_eval"]) | set(D["no_eval"]) if D["with_eval"].get(k) != D["no_eval"].get(k))
    return {"n_differ": len(diff), "differ_non_bookkeeping": [k for k in diff if not k.startswith(BOOKKEEPING)][:30],
            "differ_bookkeeping_n": sum(k.startswith(BOOKKEEPING) for k in diff)}


def overlap():
    from camrehab.envs import EnvConfig, Evaluator, _seed
    out = {}
    for name, sealed, off in (("A2 seed 0", 8_000_000, 0), ("A2 seed 7", 8_000_007, 7),
                              ("A4 seed 4", 9_000_004, 24)):
        ev = Evaluator(EnvConfig(regime="informative"), n_families=1, sealed_seed=sealed, family_offset=off)
        sig = lambda p: (round(float(p["s0"][0]), 9), round(float(p["tau"]), 9), p["props"].tobytes())
        tr = set()
        for blk in range(4):                                  # 4 blocks x 30 episodes as in A2 (ep_counter offsets)
            rng = np.random.default_rng(_seed(ev.sealed, "train", 0, blk * 30))
            for _ in range(30):
                tr.add(sig(ev._episode_params(0, rng)))
        for key in ("eval", "pred"):
            rng = np.random.default_rng(_seed(ev.sealed, key, 0))
            te = {sig(ev._episode_params(0, rng)) for _ in range(48)}
            out[f"{name} train∩{key}"] = len(tr & te)
        out[f"{name} n_train"] = len(tr)
    return out


if __name__ == "__main__":
    res = {"overlap": overlap()}
    print(res["overlap"], flush=True)
    for cond in ("retrieval", "context", "parametric", "cam_live", "combined"):
        res[f"eval_change/{cond}"] = eval_state_change(cond)
        res[f"twin/{cond}"] = twin_check(cond)
        print(cond, {k: v for k, v in res[f"eval_change/{cond}"].items() if k != "payload_keys"},
              res[f"twin/{cond}"], flush=True)
    with open(sys.argv[1] + ".tmp", "w") as f:
        json.dump(res, f, indent=1, default=list)
    os.replace(sys.argv[1] + ".tmp", sys.argv[1])
