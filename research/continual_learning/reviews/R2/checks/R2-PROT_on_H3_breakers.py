"""R2-PROT on H3: executable counterexamples to the dependency closure of committed-displacement projection (Thm A1,
Prop A5, Cor A1.2) under conditions H3 did not test, using H3's own code (proposals/H3/proto/nsp.py, learners.py).

B1  EMA leak: evaluation/deployment weights = EMA of the trained weights (Polyak/EMA averaging). Every committed
    displacement of the live weights is projected, yet the EMA increment (1-b)(W - W_ema) carries pre-protection
    displacement. Also the repair (project the EMA increment with a protector built from EMA site inputs).
B2  Rank tolerance x step size: the protector drops directions with singular value <= 1e-10 * max row norm. A new
    input that "looks old" (distance gamma from a protected input) gets a large committed weight along a dropped
    direction; the protected neighbour moves by ~ (delta/gamma) * |output change| -- unbounded in the step size,
    contradicting "at any step size" outside exact arithmetic, and far above Prop A5's O(eps_mach ||D|| ||u||).
B3  Discontinuous ops: top-1 (argmax) routing on a projected router is "compatible" (Cor A1.2) in exact arithmetic;
    in floating point a protected probe whose router margin is below the drift flips expert -> O(1) output change.
B4  Configuration is not in the persisted/verified closure: an H3Learner state loads silently into a learner with
    proj="grad" (Adam) or a different key seed (keys are regenerated from the seed, neither stored nor hashed).
B5  RoutedNSPLearner (the 7.5x-capacity variant): state_dict()/load_state_dict() persist weights only, not the
    per-expert protectors; learning after a restart is unprotected.

Run (from research root):
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONPATH=src taskset -c 49 /workspace/venvs/clr/bin/python reviews/R2/checks/R2-PROT_on_H3_breakers.py
Output: reviews/R2/checks/R2-PROT_on_H3_breakers.json (+ .out)
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
import copy  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
H3 = os.path.join(ROOT, "proposals", "H3", "proto")
sys.path.insert(0, H3)
sys.path.insert(0, os.path.join(ROOT, "src"))
torch.set_num_threads(1)
from nsp import Net, Opt, Protector  # noqa: E402
from learners import H3Learner, RoutedNSPLearner  # noqa: E402
from clr import streams as S  # noqa: E402
from clr.core import BOUNDARIES, RunConfig, Stream, run_stream  # noqa: E402

OUT = os.path.join(HERE, "R2-PROT_on_H3_breakers.json")
DT = torch.float64


def rel(now, ref):
    return float((now - ref).abs().max() / max(float(ref.abs().max()), 1e-300))


def fwd_with(net, Ws, x):
    saved = [w.detach().clone() for w in net.W]
    with torch.no_grad():
        for w, a in zip(net.W, Ws):
            w.copy_(a)
        o, ins = net.forward(x, return_inputs=True)
        for w, a in zip(net.W, saved):
            w.copy_(a)
    return o, ins


# ---------------------------------------------------------------------------------------------------------------------
def b1_ema(seed=0, beta=0.99, steps0=300, tasks=5, steps=100):
    g = torch.Generator().manual_seed(seed)
    net = Net(32, 8, (128, 128), "tanh", seed=seed)
    prot = Protector(net.dims_in, "exact")
    opt = Opt(net.W, "adam", 1e-2, proj="disp")
    ema = [w.detach().clone() for w in net.W]
    prot_ema = Protector(net.dims_in, "exact")
    ema_fixed = None

    def train(x, y, n, ema_list, ema_fix=None):
        for _ in range(n):
            loss = ((net.forward(x) - y) ** 2).mean()
            loss.backward()
            opt.step(prot)
            with torch.no_grad():
                for l, (e, w) in enumerate(zip(ema_list, net.W)):
                    e.mul_(beta).add_((1 - beta) * w)
                if ema_fix is not None:    # repaired EMA: project the EMA increment on the EMA protector
                    for l, (e, w) in enumerate(zip(ema_fix, net.W)):
                        inc = (1 - beta) * (w - e)
                        e.add_(prot_ema.project(l, inc))
    x0, y0 = torch.randn(64, 32, generator=g, dtype=DT), torch.randn(64, 8, generator=g, dtype=DT)
    train(x0, y0, steps0, ema)
    ema_fixed = [e.clone() for e in ema]
    P = torch.randn(40, 32, generator=g, dtype=DT)
    with torch.no_grad():
        ref_live, ins_live = net.forward(P, return_inputs=True)
    ref_ema, ins_ema = fwd_with(net, ema, P)
    prot.add(ins_live)
    prot_ema.add(ins_ema)
    pre_gap = rel(ref_ema, ref_live)
    out = {"ema_vs_live_output_gap_at_protection": pre_gap, "per_task": []}
    for t in range(tasks):
        x, y = torch.randn(32, 32, generator=g, dtype=DT), torch.randn(32, 8, generator=g, dtype=DT)
        train(x, y, steps, ema, ema_fixed)
        with torch.no_grad():
            live = net.forward(P)
        e_out, _ = fwd_with(net, ema, P)
        f_out, _ = fwd_with(net, ema_fixed, P)
        out["per_task"].append({"task": t + 1, "live_max_rel_dev": rel(live, ref_live),
                                "ema_max_rel_dev": rel(e_out, ref_ema),
                                "ema_projected_increment_max_rel_dev": rel(f_out, ref_ema)})
    return out


# ---------------------------------------------------------------------------------------------------------------------
def b2_rank_tolerance(seed=0):
    g = torch.Generator().manual_seed(seed)
    d = 16
    net = Net(d, 1, (), "tanh", seed=seed)            # a single linear site: y = W [x; 1]
    p1 = torch.randn(1, d, generator=g, dtype=DT)
    e = torch.randn(1, d, generator=g, dtype=DT)
    e = e - (e @ p1.T) / (p1 @ p1.T) * p1
    e = e / e.norm()
    res = {"delta": [], "notes": "p2 = p1 + delta*e; new input x3 = p1 + gamma*e; target = f(x3) + 1"}
    for delta, gamma in [(1e-11, 1e-6), (1e-11, 1e-8), (1e-11, 1e-10), (5e-11, 1e-9)]:
        P = torch.cat([p1, p1 + delta * e])
        prot = Protector(net.dims_in, "exact")
        with torch.no_grad():
            ref, ins = net.forward(P, return_inputs=True)
        added = prot.add(ins)
        x3 = p1 + gamma * e
        row = {"delta": delta, "gamma": gamma, "protector_rank": prot.rank()[0], "directions_added": added[0],
               "sgd_single_step": [], "adam": []}
        for lr in [1.0, 1e3, 1e6, 1e9, 1e12]:
            W0 = [w.detach().clone() for w in net.W]
            opt = Opt(net.W, "sgd", lr, proj="disp")
            with torch.no_grad():
                tgt = net.forward(x3) + 1.0
            loss = ((net.forward(x3) - tgt) ** 2).mean()
            loss.backward()
            opt.step(prot)
            with torch.no_grad():
                now = net.forward(P)
                fit = float((net.forward(x3) - tgt).abs().max())
            row["sgd_single_step"].append({"lr": lr, "probe_p1_abs_dev": float((now[0] - ref[0]).abs().max()),
                                           "probe_p2_abs_dev": float((now[1] - ref[1]).abs().max()),
                                           "probe_rel_dev": rel(now, ref), "new_input_residual": fit})
            with torch.no_grad():
                for w, a in zip(net.W, W0):
                    w.copy_(a)
        # Adam, many steps (scale-invariant updates)
        W0 = [w.detach().clone() for w in net.W]
        opt = Opt(net.W, "adam", 1e-2, proj="disp")
        with torch.no_grad():
            tgt = net.forward(x3) + 1.0
        for s in range(1, 5001):
            loss = ((net.forward(x3) - tgt) ** 2).mean()
            loss.backward()
            opt.step(prot)
            if s in (100, 1000, 5000):
                with torch.no_grad():
                    now = net.forward(P)
                    fit = float((net.forward(x3) - tgt).abs().max())
                row["adam"].append({"steps": s, "probe_rel_dev": rel(now, ref), "new_input_residual": fit})
        with torch.no_grad():
            for w, a in zip(net.W, W0):
                w.copy_(a)
        # control: exact rank (tol=0) keeps both directions -> x3 is (numerically) inside the protected span
        prot0 = Protector(net.dims_in, "exact", tol=0.0)
        prot0.add(ins)
        row["rank_with_tol0"] = prot0.rank()[0]
        res["delta"].append(row)
    res["H3_failure_threshold_rel"] = 1e-9
    return res


# ---------------------------------------------------------------------------------------------------------------------
def b3_argmax_margin(seed=0, n_steps=200):
    """Top-1 router site Wr (2 x (d+1)) with projected committed displacement; two frozen 'experts' give outputs 0 / 1.
    Probe p has router margin m (relative to |logit|); count flips of the selected expert over projected updates."""
    g = torch.Generator().manual_seed(seed)
    d = 32
    out = []
    for m in [0.0, 1e-17, 1e-16, 1e-15, 1e-14, 1e-12]:
        flips_any, first_flip, init_margins = 0, None, []
        for trial in range(20):
            p = torch.randn(1, d, generator=g, dtype=DT)
            pb = torch.cat([p, torch.ones(1, 1, dtype=DT)], 1)
            Wr = torch.randn(2, d + 1, generator=g, dtype=DT)
            l = (Wr @ pb.T).squeeze(1)
            # set row 1 so that logit1 = logit0 * (1 - m)  (margin m, expert 0 selected)
            target = float(l[0]) * (1 - m) if float(l[0]) > 0 else float(l[0]) * (1 + m)
            Wr[1] = Wr[1] + (target - float(l[1])) * pb[0] / float(pb @ pb.T)
            Wr.requires_grad_(True)
            prot = Protector([d], "exact")
            prot.add([pb])
            opt = Opt([Wr], "adam", 1e-2, proj="disp")
            sel0 = int(torch.argmax(Wr.detach() @ pb.T))
            lg = (Wr.detach() @ pb.T).squeeze(1)
            init_margins.append(float((lg[0] - lg[1]).abs() / lg.abs().max()))
            flipped = False
            for s in range(n_steps):
                xb = torch.cat([torch.randn(16, d, generator=g, dtype=DT), torch.ones(16, 1, dtype=DT)], 1)
                yb = torch.randint(0, 2, (16,), generator=g)
                loss = torch.nn.functional.cross_entropy(xb @ Wr.T, yb)
                loss.backward()
                opt.step(prot)
                if int(torch.argmax(Wr.detach() @ pb.T)) != sel0:
                    flipped = True
                    first_flip = s if first_flip is None else min(first_flip, s)
                    break
            flips_any += int(flipped)
        out.append({"rel_margin": m, "actual_initial_rel_margin_median": float(np.median(init_margins)), "trials": 20, "trials_with_expert_flip": flips_any, "earliest_flip_step": first_flip})
    return out


# ---------------------------------------------------------------------------------------------------------------------
def audit_dev(L, audit):
    mx = 0.0
    with torch.no_grad():
        for P, ctx, ref in audit:
            now = L.net.forward(P, ctx).numpy()
            mx = max(mx, float(np.abs(now - ref).max() / max(np.abs(ref).max(), 1e-12)))
    return mx


def continue_tasks(L, tasks, seed=0):
    rng = np.random.default_rng(seed + 99)
    for t in tasks:
        for _ in range(10):
            for xb, yb in t.train_batches(32, rng, 1):
                L.observe(xb, yb)
        L.end_task()


def b4_config_closure(seed=0):
    st = S.gaussian_class_incremental(10, 2, 32, seed=seed)
    first, rest = Stream(st.name, st.tasks[:6], st.in_dim, st.out_dim, st.kind), st.tasks[6:8]
    res = {}
    for kind in ("nsp-probe", "kns-ridge"):
        kw = dict(protect="exact", protect_set=10)
        if kind == "kns-ridge":
            kw.update(key_kind="binary", router="ridge")
        L = H3Learner(st.in_dim, st.out_dim, True, kind, seed=seed, **kw)
        run_stream(L, first, BOUNDARIES, RunConfig(seed=seed, epochs=10, eval_every=6, curve_points=1))
        sd = copy.deepcopy(L.state_dict())
        audit = copy.deepcopy(L.audit)
        r = {"anchors": int(sum(len(a[0]) for a in audit))}
        variants = {"control_same_cfg": {}, "loaded_into_proj_grad": {"proj": "grad"},
                    "loaded_into_adam_wd0.05_proj_grad": {"wd": 0.05, "opt": "adam", "proj": "grad"},
                    "loaded_with_seed+1": {"seed": seed + 1}}
        for vname, over in variants.items():
            c = dict(sd["cfg"]); c.update(over)
            L2 = H3Learner(name=kind, **c)
            try:
                L2.load_state_dict(copy.deepcopy(sd))
                loaded = True
            except Exception as e:  # pragma: no cover
                r[vname] = {"loaded": False, "err": repr(e)[:200]}
                continue
            dev0 = audit_dev(L2, audit)            # immediately after load (stored computation, stored ctx)
            continue_tasks(L2, rest, seed)
            r[vname] = {"loaded": loaded, "max_rel_dev_after_load": dev0, "max_rel_dev_after_2_more_tasks":
                        audit_dev(L2, audit)}
        res[kind] = r
    return res


def b5_routed_restart(seed=0):
    st = S.gaussian_class_incremental(10, 2, 32, seed=seed)
    L = RoutedNSPLearner(32, st.out_dim, True, "routed", n_planes=3, hidden=(64,), seed=seed, lr=1e-3,
                         protect_set=10)
    rng = np.random.default_rng(seed)
    for t in st.tasks[:6]:
        for _ in range(10):
            for xb, yb in t.train_batches(32, rng, 1):
                L.observe(xb, yb)
        L.end_task()
    sd = copy.deepcopy(L.state_dict())
    ctrl = copy.deepcopy(L)
    L2 = RoutedNSPLearner(32, st.out_dim, True, "routed", n_planes=3, hidden=(64,), seed=seed, lr=1e-3,
                          protect_set=10)
    L2.load_state_dict(sd)
    L2.audit = copy.deepcopy(L.audit)
    rank_after_load = [p.rank() for p in L2.prots]
    for M in (ctrl, L2):
        rr = np.random.default_rng(seed + 5)
        for t in st.tasks[6:8]:
            for _ in range(10):
                for xb, yb in t.train_batches(32, rr, 1):
                    M.observe(xb, yb)
            M.end_task()
    return {"state_dict_keys": sorted(sd.keys()), "protector_ranks_before_save": [p.rank() for p in L.prots][:4],
            "protector_ranks_after_load": rank_after_load[:4],
            "audit_max_rel_dev_no_restart": ctrl.audit_report()["audit_max_rel"],
            "audit_max_rel_dev_after_restart": L2.audit_report()["audit_max_rel"]}


def main():
    t0 = time.time()
    res = {"torch": torch.__version__}
    for name, fn in [("B1_ema_leak", b1_ema), ("B2_rank_tolerance_step_size", b2_rank_tolerance),
                     ("B3_argmax_router_margin", b3_argmax_margin), ("B4_config_not_in_closure", b4_config_closure),
                     ("B5_routed_restart_drops_protectors", b5_routed_restart)]:
        t1 = time.time()
        res[name] = fn()
        res[name + "_wall_s"] = time.time() - t1
        print(name, json.dumps(res[name])[:3000], flush=True)
        with open(OUT + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(OUT + ".tmp", OUT)
    res["wall_s"] = time.time() - t0
    with open(OUT + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(OUT + ".tmp", OUT)


if __name__ == "__main__":
    main()
