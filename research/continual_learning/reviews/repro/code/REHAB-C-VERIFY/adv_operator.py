"""Claim 8: does REHAB-C's operator (rehab_c.rehab.GovernorC on REHAB-B's LearningOperator; MechAgent's own registry)
seal the process-global Python / numpy / torch RNGs and module train/eval flags, and what else can be written between
two learning events without detection? Reviewer's own adversarial battery (not REHAB-C's tests).

For each perturbation: drive the governed agent a few public episodes, re-seal (operator.adopt), apply ONE write outside
the operator, then send the next public event; DETECTED iff BypassError is raised. Each perturbation runs on a fresh
agent (no interaction between perturbations).
usage: python adv_operator.py -> results/cam_rehab/VERIFY-C/adv_operator.json
"""
from __future__ import annotations

import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from vc_common import OUT_ROOT, atomic_json  # noqa: E402

torch.set_num_threads(1)
from rehab_b.operator import BypassError  # noqa: E402
from rehab_c.agents_c import make_agent_c  # noqa: E402
from rehab_c.tasks import TaskEvaluator  # noqa: E402


class H:
    def __init__(self, a):
        self.a = a

    def call(self, m, p=None):
        return getattr(self.a, m)(p)


def drive(agent, n=2, seed=4242):
    ev = TaskEvaluator("markov", seed, family_offset=60)
    h = H(agent)
    if agent.n_runs == 0:
        h.call("begin_run", {"run_id": "run0", "family": ev.labels[0]})
    ev.run_block(h, 0, n)
    return ev, h


EV_INFO = {"episode_id": "probe-1", "family": "task", "goal": np.zeros(6, np.float32), "obs": np.zeros(4, np.float32),
           "time": 1e6}


def all_modules(root, max_depth=6):
    """Every torch.nn.Module reachable from the agent's attributes (DFS over __dict__, lists, tuples, dicts)."""
    seen, out = set(), []

    def visit(o, depth, path):
        if id(o) in seen or depth > max_depth:
            return
        seen.add(id(o))
        if isinstance(o, torch.nn.Module):
            out.append((path, o))
            for n, m in o.named_modules():
                seen.add(id(m))
            return
        if isinstance(o, dict):
            for k, v in list(o.items())[:200]:
                visit(v, depth + 1, f"{path}[{k!r}]")
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(list(o)[:200]):
                visit(v, depth + 1, f"{path}[{i}]")
        elif hasattr(o, "__dict__") and not isinstance(o, (np.ndarray, torch.Tensor, type)):
            for k, v in vars(o).items():
                visit(v, depth + 1, f"{path}.{k}")
        elif hasattr(o, "__slots__"):
            for k in getattr(o, "__slots__", ()):
                if hasattr(o, k):
                    visit(getattr(o, k), depth + 1, f"{path}.{k}")
    visit(root, 0, "agent")
    return out


def check(make, perturb, name, event=lambda a: a.begin_episode(dict(EV_INFO))):
    a = make()
    drive(a)
    op = a.gov.op if hasattr(a, "gov") and a.gov is not None else a.op
    op.adopt("reviewer: re-seal before perturbation")
    try:
        detail = perturb(a)
    except Exception as e:  # noqa: BLE001
        return {"perturbation": name, "applied": False, "error": repr(e)[:300]}
    try:
        event(a)
        return {"perturbation": name, "applied": True, "detected": False, "detail": detail}
    except BypassError as e:
        return {"perturbation": name, "applied": True, "detected": True, "detail": detail, "msg": str(e)[:300]}
    except Exception as e:  # noqa: BLE001
        return {"perturbation": name, "applied": True, "detected": None, "detail": detail,
                "other_error": repr(e)[:300]}


def flip(m):
    m.training = not m.training
    return {"now_training": m.training}


def main():
    out = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rehab": [], "mech": [], "modules": {}}
    mk_r = lambda: make_agent_c("rehab", seed=105, rehab_cfg={"governed": True})  # noqa: E731

    # module inventory: covered (GovernorC._modules) vs reachable
    a = mk_r()
    drive(a)
    covered = {id(m) for mod in a.gov._modules().values() for _, m in mod.named_modules()}
    reach = all_modules(a)
    unc = [(p, type(m).__name__) for p, m in reach if any(id(x) not in covered for _, x in m.named_modules())]
    out["modules"] = {"reachable_roots": [(p, type(m).__name__) for p, m in reach], "uncovered_roots": unc,
                      "covered_keys": list(a.gov._modules())}

    R = []
    R.append(check(mk_r, lambda a: random.random(), "python global RNG consumed"))
    R.append(check(mk_r, lambda a: float(np.random.random()), "numpy global (legacy) RNG consumed"))
    R.append(check(mk_r, lambda a: float(torch.rand(1)), "torch global RNG consumed"))
    R.append(check(mk_r, lambda a: flip(a.model), "model root train/eval flag flipped"))
    R.append(check(mk_r, lambda a: flip(list(a.model.modules())[-1]), "one leaf submodule flag flipped"))
    R.append(check(mk_r, lambda a: flip(a.learner.ref.obj), "frozen reference snapshot flag flipped"))
    for p, _ in unc[:6]:
        R.append(check(mk_r, lambda a, p=p: flip(eval(p, {"agent": a})), f"uncovered module flag flipped: {p}"))
    R.append(check(mk_r, lambda a: [next(a.model.parameters()).data.add_(1e-6), "param"][1], "parameter in-place +1e-6"))
    R.append(check(mk_r, lambda a: [g.__setitem__("lr", g["lr"] * 1.01) for o in a.learner.optimizers.values()
                                    for g in o.param_groups][:1], "optimiser lr x1.01"))
    R.append(check(mk_r, lambda a: a.ctx.add(np.zeros(4), np.zeros(2), np.zeros(6), 2.0),
                   "context-prior memory (ctx KernelMemory) entry added"))
    R.append(check(mk_r, lambda a: a.retr.add(np.zeros(4), np.zeros(2), np.zeros(6), 2.0),
                   "retrieval memory (retr KernelMemory) entry added"))
    R.append(check(mk_r, lambda a: a.ctx.vals.__setitem__(0, a.ctx.vals[0] + 1.0) if a.ctx.vals else "empty",
                   "context-prior memory value modified"))

    def store_write(a):
        recs = getattr(a.store, "records", None)
        if not recs:
            return "no records attr"
        r = recs[0] if isinstance(recs, list) else next(iter(recs.values()))
        if hasattr(r, "goal") and isinstance(r.goal, np.ndarray):
            r.goal[0] += 1.0
            return "record.goal[0] += 1"
        return f"record type {type(r).__name__}"
    R.append(check(mk_r, store_write, "experience-store record modified in place"))

    def archive_write(a):
        if not len(a.archive):
            return "archive empty"
        it = a.archive.items[0]
        arr = next((x for x in (it if isinstance(it, (list, tuple)) else [it]) if isinstance(x, np.ndarray)), None)
        if arr is None:
            return f"item type {type(it).__name__}"
        arr.reshape(-1)[0] += 1.0
        return "archive item array[0] += 1"
    R.append(check(mk_r, archive_write, "raw-record archive item modified in place"))
    out["rehab"] = R

    mk_m = lambda: make_agent_c("mech", seed=105, governed=True)  # noqa: E731
    M = []
    M.append(check(mk_m, lambda a: random.random(), "python global RNG consumed"))
    M.append(check(mk_m, lambda a: float(np.random.random()), "numpy global RNG consumed"))
    M.append(check(mk_m, lambda a: float(torch.rand(1)), "torch global RNG consumed"))
    M.append(check(mk_m, lambda a: a.ctx.add(np.zeros(4), np.zeros(2), np.zeros(6), 2.0), "ctx memory entry added"))
    M.append(check(mk_m, lambda a: setattr(a.lcl_state, "r_n", a.lcl_state.r_n + 1), "betting state r_n += 1"))

    def ml_write(a):
        for st in a.ml.out:
            lib = a.ml.libs[st.lib]
            for v in lib.versions.values():
                if v.stats.n > 0:
                    for k in ("m", "mu", "b", "B"):
                        x = getattr(v.stats, k, None)
                        if isinstance(x, np.ndarray):
                            x.reshape(-1)[0] += 1e-6
                            return f"version stats .{k}[0] += 1e-6"
        return "no stats array found"
    M.append(check(mk_m, ml_write, "MechLearner version statistics modified in place"))
    M.append(check(mk_m, lambda a: setattr(a.ml.cfg, list(vars(a.ml.cfg))[0], 0.123), "MechLearner config field changed"))
    out["mech"] = M
    atomic_json(os.path.join(OUT_ROOT, "adv_operator.json"), out)
    for k in ("rehab", "mech"):
        for r in out[k]:
            print(k, r["perturbation"], "->", "DETECTED" if r.get("detected") else
                  ("NOT detected" if r.get("detected") is False else f"n/a {r.get('error') or r.get('other_error')}"),
                  r.get("detail"))
    print("uncovered module roots:", out["modules"]["uncovered_roots"])


if __name__ == "__main__":
    main()
