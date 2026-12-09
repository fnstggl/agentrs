"""REHAB-VERIFY independent checks of CAM-REHAB-B1 (unified learning operator).

The builder's B1 compares the operator registry's OWN digests (raw vs governed; before vs after a rejected
transaction). A state entry the registry does not cover would be invisible to that comparison. Here the measurement
is independent of the registry: `deep_digest` walks the learner object graph generically (every tensor, every module
parameter AND buffer incl. non-persistent, optimiser state_dicts, torch / python / numpy generators, the experience
store, plain attributes of rehab_b / cam_live objects) plus the process-global torch / python / numpy RNG states.

  part "equal":  raw vs governed CAM schedule (the builder's `governed()` recipe: ema=True, families 0-3, block 32,
                 validate_every 0) -> every leaf path compared.
  part "stress": governed run where each call is routed, with probability 0.3 (own RNG, seed 777), to a rejecting
                 twin of its pathway; deep digest before vs after every rejected transaction.
  part "adversarial": own write paths against a toy registry (Linear + BatchNorm + non-persistent buffer + AdamW +
                 aux + sealed torch RNG + unsealed python RNG): which bypasses does verify_sealed detect, and does a
                 rejected transaction restore the deep state (incl. lazily created moments)?
The substrate (camsim CamLearner / Sim / operator) is the builder's; the measurement is ours.
usage: python indep_b1.py <out.json> <part> [seeds...]
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "cam_rehab", "B"), os.path.join(ROOT, "src")]
torch.set_num_threads(1)

OWN_PREFIXES = ("rehab_b", "cam_live", "camrehab", "camlive_c8db8c48a")


def _h(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:24]


SKIP_ATTRS = ("_mnames",)       # id(param) -> name caches: keys are memory addresses, not state


def deep_digest(obj, path="L", out=None, stack=None):
    """Leaf hashes by path. Every occurrence of a shared object is hashed at every path (aliasing does not move a
    leaf between paths); `stack` holds the ids of the objects on the current recursion path (cycle guard only)."""
    out = {} if out is None else out
    stack = set() if stack is None else stack
    if isinstance(obj, (str, int, bool, type(None))):
        out[path] = repr(obj)
        return out
    if isinstance(obj, float):
        out[path] = obj.hex()
        return out
    if isinstance(obj, torch.Tensor):
        t = obj.detach().cpu().contiguous()
        out[path] = _h(f"{t.dtype}{tuple(t.shape)}".encode() + (t.reshape(-1).view(torch.uint8).numpy().tobytes()
                                                                  if t.numel() else b""))
        return out
    if isinstance(obj, np.ndarray):
        a = np.ascontiguousarray(obj)
        out[path] = _h(f"{a.dtype}{a.shape}".encode() + (a.tobytes() if a.dtype != object else repr(a.tolist()).encode()))
        return out
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        out[path] = repr(obj.item())
        return out
    if id(obj) in stack:
        out[path] = "<cycle>"
        return out
    stack.add(id(obj))
    try:
        if isinstance(obj, torch.nn.Module):
            for n, p in obj.named_parameters(recurse=True):
                deep_digest(p, f"{path}.P.{n}", out, stack)
            for n, b in obj.named_buffers(recurse=True):          # includes non-persistent buffers
                deep_digest(b, f"{path}.B.{n}", out, stack)
            for n, m in obj.named_modules():
                for k, v in vars(m).items():
                    if k.startswith("_") or k == "training":
                        continue
                    if isinstance(v, (str, int, float, bool, type(None))):
                        deep_digest(v, f"{path}.A.{n}.{k}", out, stack)
                out[f"{path}.T.{n}"] = repr(m.training)
        elif isinstance(obj, torch.optim.Optimizer):
            deep_digest(obj.state_dict(), f"{path}.opt", out, stack)
        elif isinstance(obj, torch.Generator):
            deep_digest(obj.get_state(), f"{path}.gen", out, stack)
        elif isinstance(obj, random.Random):
            out[path] = _h(repr(obj.getstate()).encode())
        elif isinstance(obj, np.random.Generator):
            out[path] = _h(repr(obj.bit_generator.state).encode())
        elif isinstance(obj, dict):
            for k in sorted(obj, key=repr):
                deep_digest(obj[k], f"{path}[{k!r}]", out, stack)
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                deep_digest(v, f"{path}[{i}]", out, stack)
        elif isinstance(obj, (set, frozenset)):
            out[path] = _h(repr(sorted(map(repr, obj))).encode())
        elif type(obj).__module__.split(".")[0] in OWN_PREFIXES:
            for k, v in vars(obj).items():
                if k in SKIP_ATTRS or (callable(v) and not isinstance(v, (torch.nn.Module, torch.Generator))):
                    continue
                deep_digest(v, f"{path}.{k}", out, stack)
        else:
            out[path] = f"<{type(obj).__module__}.{type(obj).__name__}>"
    finally:
        stack.discard(id(obj))
    return out


def global_rngs():
    return {"G.torch": _h(torch.get_rng_state().numpy().tobytes()), "G.python": _h(repr(random.getstate()).encode()),
            "G.numpy": _h(repr(np.random.get_state()).encode())}


def full_digest(L, S=None):
    d = deep_digest(L, "L")
    if S is not None:
        deep_digest({k: t.state_dict() for k, t in S.trackers.items()}, "S.trackers", d)
        d["S.rng"] = _h(repr(S.rng.bit_generator.state).encode())
    d.update(global_rngs())
    return d


def diff(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def part_equal(seed, block=32):
    from rehab_b.camsim import CamConfig, CamLearner, RehabWorld, WorldConfig
    from rehab_b.sim import Sim
    out, D = {}, {}
    for mode in ("raw", "governed"):
        random.seed(12345)                      # global RNGs identical at the start of both runs
        np.random.seed(12345)
        torch.manual_seed(12345)
        wc, cc = WorldConfig(), CamConfig()
        L = CamLearner(wc, cc, seed=seed, ema=True)
        S = Sim(L, RehabWorld(wc, seed), seed, mode=mode, validate_every=0)
        t0 = time.perf_counter()
        S.run([0, 1, 2, 3], block)
        out[f"seconds_{mode}"] = time.perf_counter() - t0
        D[mode] = full_digest(L, S)
        if mode == "governed":
            out["op_stats"] = dict(S.op.stats)
    dd = diff(D["raw"], D["governed"])
    out.update(n_leaves=len(D["raw"]), n_leaves_governed=len(D["governed"]), n_differ=len(dd), differ=dd[:40],
               n_tensor_leaves=sum(1 for k in D["raw"] if ".P." in k or ".B." in k or ".opt" in k))
    return out


def part_stress(seed, block=32, p=0.3):
    from rehab_b.camsim import CamConfig, CamLearner, RehabWorld, WorldConfig
    from rehab_b.operator import FnValidator, Verdict
    from rehab_b.sim import Sim
    wc, cc = WorldConfig(), CamConfig()
    L = CamLearner(wc, cc, seed=seed, ema=True)
    S = Sim(L, RehabWorld(wc, seed), seed, mode="governed", validate_every=8)
    rej = FnValidator("verify_reject", post_fn=lambda op, tx: Verdict(False, "REHAB-VERIFY stress"))
    for name, pw in list(S.op.pathways.items()):
        S.op.declare(name + "__vrej", pw.write_set + ("rng:torch",), pw.validators + [rej])
    rs = random.Random(777)
    stats = {"rejected": 0, "deep_equal": 0, "changed_before_rollback": 0, "by_pathway": {}, "failures": []}
    orig = Sim.call

    def call(self, pathway, fn, *a, evidence=None, **kw):
        if rs.random() >= p:
            return orig(self, pathway, fn, *a, evidence=evidence, **kw)
        before = full_digest(self.L, self)
        tx = self.op.apply(pathway + "__vrej", fn, *a, evidence=evidence, **kw)
        after = full_digest(self.L, self)
        dd = diff(before, after)
        stats["rejected"] += 1
        stats["deep_equal"] += int(not dd)
        stats["changed_before_rollback"] += int(bool(tx.changed))
        bp = stats["by_pathway"].setdefault(pathway, [0, 0])
        bp[0] += 1
        bp[1] += int(not dd)
        if dd and len(stats["failures"]) < 20:
            stats["failures"].append({"pathway": pathway, "paths": dd[:12]})
        return tx.result
    S.call = call.__get__(S, Sim)
    S.run([0, 1, 2, 3], block)
    stats["op_stats"] = dict(S.op.stats)
    return stats


def part_adversarial():
    from rehab_b.operator import (BypassError, FnValidator, LearningOperator, OperatorError, StateRegistry,
                                  UndeclaredWriteError, Verdict)

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 3)
            self.bn = torch.nn.BatchNorm1d(3)
            self.register_buffer("np_buf", torch.zeros(3), persistent=False)

    res = {}

    def fresh():
        torch.manual_seed(0)
        m = Toy()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
        aux = {"v": 0}
        R = StateRegistry()
        R.add_module("m", m)
        R.add_optimizer("o", opt)
        R.add_aux("aux", lambda: dict(aux), lambda v: (aux.clear(), aux.update(v)))
        R.add_rng("torch", "torch")
        R.add_rng("python", "python", sealed=False)
        op = LearningOperator(R)
        op.declare("train", ("param:m.*", "opt:o:*", "buffer:m.bn.*", "rng:torch"))
        op.declare("train_rej", ("param:m.*", "opt:o:*", "buffer:m.bn.*", "rng:torch"),
                   [FnValidator("rej", post_fn=lambda o, t: Verdict(False, "reject"))])
        return m, opt, aux, op

    def step(m, opt):
        x = torch.randn(8, 4)
        m.train()
        loss = m.bn(m.lin(x)).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    attacks = {
        "param .data write": lambda m, o, a: m.lin.weight.data.add_(1e-7),
        "param in-place under no_grad": lambda m, o, a: torch.no_grad()(lambda: m.lin.bias.mul_(1.0000001))(),
        "optimizer.step outside operator": lambda m, o, a: step(m, o),
        "AdamW exp_avg tamper": lambda m, o, a: next(iter(o.state.values()))["exp_avg"].add_(1e-9),
        "AdamW step-count tamper": lambda m, o, a: next(iter(o.state.values()))["step"].add_(1),
        "lr hyper-parameter change": lambda m, o, a: o.param_groups[0].__setitem__("lr", 2e-2),
        "persistent buffer side effect (BN forward in train mode)": lambda m, o, a: (m.train(), m.bn(torch.randn(5, 3))),
        "non-persistent buffer write": lambda m, o, a: m.np_buf.add_(1.0),
        "aux state write": lambda m, o, a: a.__setitem__("v", 1),
        "sealed torch RNG consumption": lambda m, o, a: torch.rand(1),
        "unsealed python RNG consumption": lambda m, o, a: random.random(),
        "module flag flip (train->eval), no tensor change": lambda m, o, a: m.eval(),
    }
    for name, fn in attacks.items():
        m, opt, aux, op = fresh()
        op.apply("train", step, m, opt)            # creates moments; sealed state after a committed step
        m.train()
        try:
            fn(m, opt, aux)
            op.verify_sealed("REHAB-VERIFY probe")
            res[name] = "NOT detected"
        except BypassError as e:
            res[name] = f"detected ({len(e.args[0]) if e.args else ''})"
    # rejected transactions: deep state restored? (incl. lazily created moments on the first step)
    out = {}
    for label, pre_steps in (("first step (moments created lazily)", 0), ("after 3 committed steps", 3)):
        m, opt, aux, op = fresh()
        for _ in range(pre_steps):
            op.apply("train", step, m, opt)
        d0 = {**deep_digest({"m": m, "opt": opt, "aux": aux}, "T"), **global_rngs()}
        op.apply("train_rej", step, m, opt)
        d1 = {**deep_digest({"m": m, "opt": opt, "aux": aux}, "T"), **global_rngs()}
        dd = diff(d0, d1)
        out[label] = {"deep_equal": not dd, "differ": dd[:10]}
    # an undeclared write inside a transaction
    m, opt, aux, op = fresh()

    def sneaky(m, opt):
        step(m, opt)
        aux["v"] = 99
    d0 = {**deep_digest({"m": m, "opt": opt, "aux": aux}, "T"), **global_rngs()}
    try:
        op.apply("train", sneaky, m, opt)
        out["undeclared aux write inside tx"] = {"raised": False}
    except UndeclaredWriteError:
        d1 = {**deep_digest({"m": m, "opt": opt, "aux": aux}, "T"), **global_rngs()}
        out["undeclared aux write inside tx"] = {"raised": True, "deep_equal_after_rollback": not diff(d0, d1),
                                                  "differ": diff(d0, d1)[:10]}
    return {"bypass_detection": res, "rollback": out}


if __name__ == "__main__":
    path, part = sys.argv[1], sys.argv[2]
    seeds = [int(s) for s in sys.argv[3:]]
    res = json.load(open(path)) if os.path.exists(path) else {}
    if part == "adversarial":
        res["adversarial"] = part_adversarial()
        print(json.dumps(res["adversarial"], indent=1))
    else:
        for s in seeds:
            key = f"{part}_seed{s}"
            if key in res:
                continue
            t0 = time.time()
            res[key] = part_equal(s) if part == "equal" else part_stress(s)
            res[key]["wall_s"] = time.time() - t0
            print(key, {k: v for k, v in res[key].items() if k not in ("differ",)}, flush=True)
            tmp = path + ".tmp"
            json.dump(res, open(tmp, "w"), indent=1)
            os.replace(tmp, path)
    tmp = path + ".tmp"
    json.dump(res, open(tmp, "w"), indent=1)
    os.replace(tmp, path)
