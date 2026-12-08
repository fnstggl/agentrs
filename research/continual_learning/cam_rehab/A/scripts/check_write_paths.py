"""Check the research copy's write-path claims on real runs:
(1) the frozen proxy buffers of every A1 final state are bitwise equal to a fresh construction with the same seed;
(2) during a short run, every change of a trainable parameter happens inside CamLearner.apply_step or rollback
    (parameter versions are snapshotted around every learner / agent call).
"""
from __future__ import annotations

import glob
import json
import os

import torch

import expkit  # noqa: F401
from expkit import REAL_RESULTS, atomic_json

from camrehab.agents import CamAgent
from camrehab.envs import RAW_DIMS, EnvConfig, Evaluator
from camrehab.harness import LearnerHandle
from camrehab.learner import CamLearner
from camrehab.model import CamResearchModel, ModelConfig


def proxy_check():
    out = []
    for p in sorted(glob.glob(os.path.join(REAL_RESULTS, "CAM-REHAB-A1", "*", "seed*", "agent_final.pt"))):
        sd = torch.load(p, weights_only=False)["learner"]["model"]
        seed = int(p.split("seed")[-1].split(os.sep)[0])
        ref = CamResearchModel(ModelConfig(seed=seed), RAW_DIMS).state_dict()
        keys = [k for k in sd if k.startswith("proxy_")]
        out.append({"file": os.path.relpath(p, REAL_RESULTS), "proxy_tensors": len(keys),
                    "bitwise_equal": all(torch.equal(sd[k], ref[k]) for k in keys)})
    return out


def write_path_check(n_runs: int = 3, episodes: int = 25):
    """Exact attribution: for every agent event, (parameter-version increase during the event) minus (increase inside
    CamLearner.apply_step / rollback / load_state_dict calls made during it) must be 0 for every parameter."""
    ev = Evaluator(EnvConfig(), n_families=n_runs, sealed_seed=4242)
    h = LearnerHandle("inproc", "cam_live", {"seed": 3})
    agent: CamAgent = h.agent
    params = dict(agent.model.named_parameters())

    def versions():
        return {n: p._version for n, p in params.items()}
    inside = {"delta": {n: 0 for n in params}, "calls": {"apply_step": 0, "rollback": 0, "load_state_dict": 0}}
    originals = {}
    for name in ("apply_step", "rollback", "load_state_dict"):
        f = getattr(CamLearner, name)
        originals[name] = f

        def g(self, *a, f=f, name=name, **k):
            v0 = versions()
            try:
                return f(self, *a, **k)
            finally:
                v1 = versions()
                inside["calls"][name] += 1
                for n in params:
                    inside["delta"][n] += v1[n] - v0[n]
        setattr(CamLearner, name, g)
    outside = {}
    events = 0
    for method in ("begin_run", "begin_episode", "decide", "result", "verified", "end_episode", "end_run", "set_mode",
                   "predict"):
        f = getattr(agent, method)

        def wrapped(payload=None, f=f, method=method):
            nonlocal events
            events += 1
            v0 = versions()
            d0 = dict(inside["delta"])
            res = f(payload)
            v1 = versions()
            for n in params:
                extra = (v1[n] - v0[n]) - (inside["delta"][n] - d0[n])
                if extra:
                    outside.setdefault(method, set()).add(n)
            return res
        setattr(agent, method, wrapped)
    v_start = versions()
    for r in range(n_runs):
        h.call("begin_run", {"run_id": f"r{r}", "family": ev.labels[r]})
        ev.run_block(h, r, episodes)
        ev.heldout_eval(h, r, 4)
        h.call("end_run", {})
    changed = [n for n, v in versions().items() if v != v_start[n]]
    for name, f in originals.items():
        setattr(CamLearner, name, f)
    return {"events": events, "calls": inside["calls"], "params_changed": len(changed), "params_total": len(params),
            "writes_outside_declared_paths": {k: sorted(v) for k, v in outside.items()},
            "rollbacks_seen": inside["calls"]["rollback"], "promotions": agent.learner.counters}


if __name__ == "__main__":
    res = {"proxy": proxy_check(), "write_paths": write_path_check()}
    atomic_json(os.path.join(REAL_RESULTS, "write_path_check.json"), res)
    print(json.dumps(res, indent=1))
