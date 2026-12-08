"""Experiment runner for the causal-world benchmarks (IMPL-W). One JSON per (experiment, config, learner, seed).

Usage (from research/continual_learning, CPU lane, <= 2 threads):
  PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 taskset -c 48-55,96-103 \
      /workspace/venvs/clr/bin/python results/worlds/run_worlds.py <exp> --seed S [--agent A] [...]
Experiments: control | supervised | ident | growth | mechlib | revision | stage9
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.environ["REPRO2_WORLDS_OUT"]  # REPRO-2: outputs redirected (builder code otherwise unchanged)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "src"))

from clr import ORACLE, BOUNDARIES, RunConfig, run_stream  # noqa: E402
from clr import metrics as M  # noqa: E402
from clr import planning as P  # noqa: E402
from clr import worlds as W  # noqa: E402
from clr.analytic import AnalyticLearner, FeatureMap  # noqa: E402
from clr.streams import split_heldout  # noqa: E402


def _torch_threads():
    try:
        import torch
        torch.set_num_threads(1)     # 2+ OMP threads spin badly on this oversubscribed lane (measured ~50x slower)
    except Exception:
        pass


def _dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, default=conv)


# ---------------------------------------------------------------------------------------------------------------------
# learners
# ---------------------------------------------------------------------------------------------------------------------
LOSSE_D = 100    # paper: 300 projections for a 30-d input (26 state + 4 action); our input is 8-d (26-d with codes)


def make_model(name: str, in_dim: int, out_dim: int, seed: int):
    d_l = LOSSE_D if in_dim <= 12 else 200
    if name == "oa":                                  # faithful OA: Losse + sparse FTL (Eq. 4), reg 0.005
        return P.LosseFTL(in_dim, out_dim, d=d_l, n_bins=9, reg=0.005, mode="sparse", seed=seed)
    if name == "oa-exact":                            # same statistics, exact joint ridge solve
        return P.LosseFTL(in_dim, out_dim, d=d_l, n_bins=9, reg=0.005, mode="exact", seed=seed)
    if name in ("rff", "rff-unc"):
        return P.RidgeWM(FeatureMap("rff", in_dim, 500, seed=seed + 7, scale=1.0), out_dim, lam=1e-2,
                         name="AnalyticRFF500")
    if name == "linear":
        return P.RidgeWM(FeatureMap("identity", in_dim, in_dim), out_dim, lam=1e-2, name="AnalyticLinear")
    if name == "mlp-ft":
        return P.MLPLearner(in_dim, out_dim, steps=100, seed=seed, name="MLP-finetune")
    if name == "mlp-replay":
        return P.MLPLearner(in_dim, out_dim, steps=100, replay=2000, seed=seed, name="MLP-replay2000")
    raise ValueError(name)


SUP_STEPS = 10   # Adam steps per observed batch (supervised streams)


def make_sup_learner(name: str, in_dim: int, out_dim: int, seed: int, rffd: int = 1000, losse_d: int = 150):
    if name == "oa-exact":
        return P.LosseFTL(in_dim, out_dim, d=losse_d, n_bins=9, reg=0.005, mode="exact", seed=seed,
                          name=f"OA-LosseFTL{losse_d}(exact)")
    if name == "rff":
        return AnalyticLearner(FeatureMap("rff", in_dim, rffd, seed=seed + 7, scale=1.0), out_dim, lam=1e-2,
                               name=f"AnalyticRFF{rffd}")
    if name == "linear":
        return AnalyticLearner(FeatureMap("identity", in_dim, in_dim), out_dim, lam=1e-2, name="AnalyticLinear")
    if name == "mechlib-code":                       # factored library, task-agnostic routing by observed codes
        n, c = out_dim, 3
        m = in_dim - n * (1 + c)
        return P.MechLibLearner(in_dim, out_dim, d=300, seed=seed, ctx_layout=(n, m, c), name="MechLib-codeRouted")
    if name == "mlp-ft":
        return P.MLPLearner(in_dim, out_dim, steps=SUP_STEPS, window=200, seed=seed, name="MLP-finetune")
    if name == "mlp-replay":
        return P.MLPLearner(in_dim, out_dim, steps=SUP_STEPS, window=200, replay=1000, seed=seed,
                            name="MLP-replay1000")
    raise ValueError(name)


# ---------------------------------------------------------------------------------------------------------------------
# (b) control streams
# ---------------------------------------------------------------------------------------------------------------------
def exp_control(a):
    _torch_threads()
    cs = W.make_control_stream(n_tasks=a.tasks, kind=a.kind, n_variants=a.variants, context=a.context,
                               n_eval_eps=a.eval_eps, ep_len=a.ep_len, n_unseen=a.unseen, seed=a.seed)
    cal_path = os.path.join(HERE, "control", f"calib_{a.kind}_T{a.tasks}_V{a.variants}_{a.context}"
                                             f"_ep{a.ep_len}_e{a.eval_eps}_s{a.seed}.json")
    os.makedirs(os.path.dirname(cal_path), exist_ok=True)
    import fcntl
    with open(cal_path + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)              # one calibration per stream, shared by all agents
        if not os.path.exists(cal_path):
            t0 = time.time()
            P.calibrate(cs, seed=a.seed)
            _dump({str(t.task_id): {k: t.meta[k] for k in ("ret_oracle", "ret_random", "valid")}
                   for t in cs.tasks + cs.unseen}, cal_path)
            print(f"calibrated in {time.time() - t0:.0f}s", flush=True)
        fcntl.flock(lk, fcntl.LOCK_UN)
    cal = json.load(open(cal_path))
    for t in cs.tasks + cs.unseen:
        t.meta.update(cal[str(t.task_id)])
    f = cs.family
    in_dim = f.n + f.m + cs.ctx_dim
    pc = P.PlannerCfg(pop=a.pop, horizon=a.horizon, iters=a.iters)
    if a.agent == "fqi":
        agent = P.FQIAgent(f, seed=a.seed)
    elif a.agent == "random":
        agent = P.RandomAgent(f, seed=a.seed)
    else:
        if a.agent == "rff-unc":
            pc.unc_beta = a.unc_beta
        agent = P.ModelBasedAgent(make_model(a.agent, in_dim, f.n, a.seed), pc, f, explore_std=0.2, seed=a.seed)
    cfg = P.ControlCfg(train_rounds=a.rounds, n_par=a.npar, eval_every=a.eval_every, seed=a.seed,
                       per_step_update=a.agent in ("oa", "rff", "rff-unc", "linear"))
    res = P.run_control_stream(agent, cs, cfg, log=lambda s: print(s, flush=True))
    out = res.to_json()
    out["summary"] = P.control_summary(res)
    out["stream"] = cs.name
    out["args"] = vars(a)
    out["unseen_objectives"] = [u.meta["objective"] for u in cs.unseen]
    out["task_variants"] = [t.meta["variant"] for t in cs.tasks]
    _dump(out, os.path.join(HERE, "control", f"{a.kind}_T{a.tasks}_V{a.variants}_{a.context}",
                            f"{a.agent}_s{a.seed}.json"))
    print(json.dumps(out["summary"], default=float), flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# (a) supervised transition streams
# ---------------------------------------------------------------------------------------------------------------------
def _sup_run(learner, stream, setting, cfg):
    """run_stream on the in-distribution test sets, plus the OOD (held-out state region) score of every task at the
    same evaluation points (via on_row)."""
    ood_rows = []

    def on_row(t, row):
        r = np.full(len(stream.tasks), np.nan)
        for i, tk in enumerate(stream.tasks):
            x = tk.meta["x_test_ood"][:cfg.max_eval] if cfg.max_eval else tk.meta["x_test_ood"]
            y = tk.meta["y_test_ood"][:cfg.max_eval] if cfg.max_eval else tk.meta["y_test_ood"]
            from clr.core import score
            r[i] = score("regression", learner.predict(x), y, tk.score_floor)
        ood_rows.append(r)
    res = run_stream(learner, stream, setting, cfg, on_row=on_row)
    return res, np.array(ood_rows)


def exp_supervised(a):
    _torch_threads()
    spec = W.WorldSpec(seed=a.seed, n_mech=a.mechs)
    st = W.transition_stream(spec, n_tasks=a.tasks, n_variants=a.variants, context=a.context, n_train=a.ntrain,
                             n_test=a.ntest, n_heldout_variants=a.heldout_variants, seed=a.seed)
    train, held = split_heldout(st)
    learner = make_sup_learner(a.agent, st.in_dim, st.out_dim, a.seed, a.rffd, a.losse_d)
    cfg = RunConfig(batch_size=32, epochs=1, eval_every=a.eval_every, curve_points=a.curve_points, seed=a.seed,
                    eval_unseen=False, max_eval=a.max_eval)
    res, ood = _sup_run(learner, train, BOUNDARIES, cfg)
    summ = M.summarize(res)
    from clr.core import score
    held_scores = [score("regression", learner.predict(t.x_test), t.y_test) for t in held]
    held_ood = [score("regression", learner.predict(t.meta["x_test_ood"]), t.meta["y_test_ood"]) for t in held]
    fin_ood = ood[-1]
    out = {"summary": summ, "ood_final_mean": float(np.mean(fin_ood)), "ood_final_min": float(np.min(fin_ood)),
           "heldout_variant_in": held_scores, "heldout_variant_ood": held_ood, "R": res.R, "R_ood": ood,
           "eval_rows": res.eval_rows, "diag": M.diag_scores(res), "stream": st.name, "args": vars(a),
           "resources": res.resources, "sequence": st.meta["sequence"], "wall_s": res.wall_s}
    _dump(out, os.path.join(HERE, "supervised", f"T{a.tasks}_V{a.variants}_{a.context}",
                                f"{learner.name}_s{a.seed}.json"))
    print(json.dumps({k: summ[k] for k in ("learner", "acc_final", "acc_final_min", "forgetting_mean",
                                           "forgetting_max", "learning_acc")}, default=float),
          "ood", out["ood_final_mean"], "heldout", np.mean(held_scores) if held_scores else None, flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# identification: observational vs interventional data
# ---------------------------------------------------------------------------------------------------------------------
def exp_ident(a):
    spec = W.WorldSpec(n_hidden=1, hidden_fanout=3, seed=a.seed)
    fam = W.WorldFamily(spec)
    r = np.random.default_rng(a.seed)
    v = fam.random_variant(r)
    truth = fam.adjacency()
    ctx = np.zeros(0)
    cs = W.make_control_stream(spec, n_tasks=8, kind="objective", n_eval_eps=2, ep_len=25, n_unseen=0, seed=a.seed)
    for t in cs.tasks:                                   # same world/variant as the identification data
        t.mech_ids = v
    P.calibrate(cs, seed=a.seed)
    pi_b = W.behaviour_policy(fam, seed=a.seed + 4242)
    rows = []
    for regime in ("observational", "interventional"):
        for n in a.sizes:
            xs, A, Y = W.collect(fam, v, n, np.random.default_rng(a.seed * 100 + n), regime=regime, policy=pi_b)
            X = np.concatenate([xs, A], 1)
            for name in a.learners:
                if name == "linear":
                    m = AnalyticLearner(FeatureMap("identity", X.shape[1], X.shape[1]), fam.n, lam=1e-2)
                elif name == "rff":
                    m = P.RidgeWM(FeatureMap("rff", X.shape[1], 500, seed=a.seed + 7), fam.n, lam=1e-2)
                elif name == "oa-exact":
                    m = P.LosseFTL(X.shape[1], fam.n, mode="exact", seed=a.seed)
                m.observe(X, Y)
                eff = W.effect_matrix(m.predict, fam, ctx, seed=a.seed)
                em = W.edge_metrics(eff, truth)
                r2_int = W.interventional_error(m.predict, fam, v, ctx, seed=a.seed + 1)
                # observational (on-distribution) fit for reference
                xo, Ao, Yo = W.collect(fam, v, 1000, np.random.default_rng(a.seed + 999), regime=regime,
                                       policy=pi_b)
                Po = m.predict(np.concatenate([xo, Ao], 1))
                r2_on = float(1 - ((Po - Yo) ** 2).mean() / Yo.var(0).mean())
                ag = P.ModelBasedAgent(m, P.PlannerCfg(), fam, explore_std=0.0, seed=a.seed)
                raw = P._evaluate(ag, cs, cs.tasks, seed=a.seed + 5)
                norm = [P.normalized(x, t) for x, t in zip(raw, cs.tasks)]
                ctrl = float(np.nanmean(norm))
                # confounded (hidden-parent) pairs: spurious edges into hidden children
                row = {"regime": regime, "n": n, "learner": name, **em, "r2_interventional": r2_int,
                       "r2_on_distribution": r2_on, "control_norm_return": ctrl,
                       "control_norm_median": float(np.nanmedian(norm)), "control_raw": raw.tolist(),
                       "ret_oracle": [t.meta["ret_oracle"] for t in cs.tasks],
                       "ret_random": [t.meta["ret_random"] for t in cs.tasks]}
                rows.append(row)
                print(json.dumps(row), flush=True)
    _dump({"rows": rows, "truth": truth, "hidden_children": fam.hidden_children, "variant": v,
           "args": vars(a)}, os.path.join(HERE, "ident", f"ident_s{a.seed}.json"))


# ---------------------------------------------------------------------------------------------------------------------
# growth / capacity vs number of variants and number of mechanisms
# ---------------------------------------------------------------------------------------------------------------------
def exp_growth(a):
    """Fixed-feature analytic learner (exact cumulative ridge == joint): final mean in-distribution R^2 over all
    variants as a function of (V variants, M mechanisms in the pool, feature dimension d). The capacity needed
    d*(V, M) = smallest d with mean R^2 >= target."""
    rows = []
    for M_ in a.mech_list:
        for V in a.var_list:
            spec = W.WorldSpec(seed=a.seed, n_mech=16)
            st = W.transition_stream(spec, n_tasks=a.tasks, n_variants=V, mech_pool=list(range(M_)),
                                     context="codes", n_train=a.ntrain, n_test=100, seed=a.seed)
            X = np.concatenate([t.x_train for t in st.tasks])
            Y = np.concatenate([t.y_train for t in st.tasks])
            for d in a.dims:
                fm = FeatureMap("rff", st.in_dim, d, seed=a.seed + 3, scale=1.0)
                ln = AnalyticLearner(fm, st.out_dim, lam=1e-2)
                ln.observe(X, Y)
                sc = [t.score(ln.predict(t.x_test)) for t in st.tasks]
                distinct_v = len({tuple(t.meta["mech_ids"]) for t in st.tasks})
                row = {"M": M_, "V": V, "V_seen": distinct_v, "M_used": st.meta["n_mech_used"], "d": d,
                       "r2_mean": float(np.mean(sc)), "r2_min": float(np.min(sc))}
                rows.append(row)
                print(json.dumps(row), flush=True)
    _dump({"rows": rows, "args": vars(a)}, os.path.join(HERE, "growth", f"growth_s{a.seed}.json"))


def exp_mechlib(a):
    """Expandable factored learner (function-novelty allocation of per-variable modules, no context): number of
    modules vs V and M, module purity vs ground truth, oracle-routed accuracy (ORACLE setting: reported as such)."""
    rows = []
    for M_ in a.mech_list:
        for V in a.var_list:
            spec = W.WorldSpec(seed=a.seed, n_mech=16)
            st = W.transition_stream(spec, n_tasks=a.tasks, n_variants=V, mech_pool=list(range(M_)),
                                     context="none", n_train=a.ntrain, n_test=100, seed=a.seed)
            ln = P.MechLibLearner(st.in_dim, st.out_dim, d=300, tau=a.tau, seed=a.seed)
            res = run_stream(ln, st, ORACLE, RunConfig(batch_size=50, eval_every=a.tasks, curve_points=1,
                                                       seed=a.seed, eval_unseen=False))
            pur = ln.purity([t.meta["mech_ids"] for t in st.tasks])
            distinct_pairs = len({(j, int(t.meta["mech_ids"][j])) for t in st.tasks for j in range(st.out_dim)})
            distinct_v = len({tuple(t.meta["mech_ids"]) for t in st.tasks})
            row = {"M": M_, "V": V, "V_seen": distinct_v, "M_used": st.meta["n_mech_used"],
                   "distinct_var_mech_pairs": distinct_pairs, "modules": ln.n_modules(), **pur,
                   "acc_final_oracle_routing": float(np.mean(res.R[-1])), "acc_min": float(np.min(res.R[-1])),
                   "persistent_bytes": ln.resources()["persistent_bytes"]}
            rows.append(row)
            print(json.dumps(row), flush=True)
    _dump({"rows": rows, "args": vars(a)}, os.path.join(HERE, "growth", f"mechlib_s{a.seed}.json"))


# ---------------------------------------------------------------------------------------------------------------------
# revision (silent mechanism shifts) and stage-9 option
# ---------------------------------------------------------------------------------------------------------------------
def exp_revision(a):
    st = W.revision_stream(n_tasks=a.tasks, shift_every=a.shift_every, n_train=a.ntrain, seed=a.seed)
    out = {"args": vars(a), "phases": st.meta["phases"], "learners": {}}
    for name, mk in [("ftl_g1", lambda: AnalyticLearner(FeatureMap("rff", st.in_dim, 500, seed=a.seed + 7),
                                                         st.out_dim, lam=1e-2, name="AnalyticRFF500")),
                     ("ftl_g0.995", lambda: AnalyticLearner(FeatureMap("rff", st.in_dim, 500, seed=a.seed + 7),
                                                            st.out_dim, lam=1e-2, gamma=0.995,
                                                            name="AnalyticRFF500-g0.995")),
                     ("oa_g1", lambda: P.LosseFTL(st.in_dim, st.out_dim, mode="exact", seed=a.seed)),
                     ("mlp-ft", lambda: P.MLPLearner(st.in_dim, st.out_dim, steps=SUP_STEPS, window=200,
                                                     seed=a.seed)),
                     ("mlp-replay", lambda: P.MLPLearner(st.in_dim, st.out_dim, steps=SUP_STEPS, window=200,
                                                         replay=1000, seed=a.seed))]:
        if name not in a.learners:
            continue
        _torch_threads()
        ln = mk()
        per = []                                      # per task: (changed-var R2 on current dynamics, unchanged R2)
        rng = np.random.default_rng(cfg_seed := a.seed + 5)
        for t, task in enumerate(st.tasks):
            for s0 in range(0, len(task.x_train), 32):
                ln.observe(task.x_train[s0:s0 + 32], task.y_train[s0:s0 + 32])
            ln.end_task()
            cur = np.array(task.meta["mech_ids"])
            P_ = ln.predict(task.x_test)
            r2v = 1 - ((P_ - task.y_test) ** 2).mean(0) / task.y_test.var(0)
            # variables whose mechanism changed in the last 2 phases vs never changed since phase 0
            ph = st.meta["phases"]
            k = task.meta["phase"]
            changed = np.zeros(len(cur), bool)
            for q in range(max(0, k - 1), k + 1):
                if q > 0:
                    changed |= np.array(ph[q]) != np.array(ph[q - 1])
            stable = np.all(np.array(ph[:k + 1]) == np.array(ph[0]), axis=0)
            # retention of unchanged mechanisms on OLD tasks' data (phase 0 test sets)
            old = [tt for tt in st.tasks[:t + 1] if tt.meta["phase"] == 0]
            ret = np.mean([1 - ((ln.predict(tt.x_test)[:, stable] - tt.y_test[:, stable]) ** 2).mean(0).mean()
                           / tt.y_test[:, stable].var(0).mean() for tt in old]) if stable.any() else np.nan
            per.append({"t": t, "phase": k, "r2_current_all": float(r2v.mean()),
                        "r2_current_recently_changed": float(r2v[changed].mean()) if changed.any() else None,
                        "r2_old_tasks_stable_vars": float(ret)})
        out["learners"][name] = {"name": ln.name, "per_task": per}
        rc = [p["r2_current_recently_changed"] for p in per if p["r2_current_recently_changed"] is not None]
        print(name, "current", np.mean([p["r2_current_all"] for p in per]), "changed", np.mean(rc),
              "stable-old", np.nanmean([p["r2_old_tasks_stable_vars"] for p in per]), flush=True)
    _dump(out, os.path.join(HERE, "revision", f"revision_s{a.seed}.json"))


def exp_stage9(a):
    _torch_threads()
    st = W.stage9_stream(n_tasks=a.tasks, seed=a.seed, history=a.history)
    learner = make_sup_learner(a.agent, st.in_dim, st.out_dim, a.seed, a.rffd, a.losse_d)
    cfg = RunConfig(batch_size=32, eval_every=a.eval_every, curve_points=a.curve_points, seed=a.seed,
                    eval_unseen=False)
    res, ood = _sup_run(learner, st, BOUNDARIES, cfg)
    summ = M.summarize(res)
    out = {"summary": summ, "ood_final_mean": float(np.mean(ood[-1])), "R": res.R, "R_ood": ood,
           "eval_rows": res.eval_rows, "stream": st.name, "args": vars(a)}
    _dump(out, os.path.join(HERE, "stage9", f"h{a.history}_{a.agent}_s{a.seed}.json"))
    print(json.dumps({k: summ[k] for k in ("learner", "acc_final", "acc_final_min", "forgetting_mean",
                                           "forgetting_max", "learning_acc")}, default=float),
          "ood", out["ood_final_mean"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--agent", default="oa")
    ap.add_argument("--tasks", type=int, default=30)
    ap.add_argument("--kind", default="objective")
    ap.add_argument("--variants", type=int, default=4)
    ap.add_argument("--mechs", type=int, default=8)
    ap.add_argument("--context", default="none")
    ap.add_argument("--eval-eps", dest="eval_eps", type=int, default=3)
    ap.add_argument("--ep-len", dest="ep_len", type=int, default=30)
    ap.add_argument("--unseen", type=int, default=6)
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--unc-beta", dest="unc_beta", type=float, default=1.0)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--npar", type=int, default=2)
    ap.add_argument("--eval-every", dest="eval_every", type=int, default=5)
    ap.add_argument("--ntrain", type=int, default=100)
    ap.add_argument("--ntest", type=int, default=200)
    ap.add_argument("--heldout-variants", dest="heldout_variants", type=int, default=0)
    ap.add_argument("--sizes", type=int, nargs="+", default=[500, 2000, 8000])
    ap.add_argument("--learners", nargs="+", default=["linear", "rff", "oa-exact"])
    ap.add_argument("--mech-list", dest="mech_list", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--var-list", dest="var_list", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    ap.add_argument("--dims", type=int, nargs="+", default=[100, 200, 400, 800, 1600])
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--shift-every", dest="shift_every", type=int, default=10)
    ap.add_argument("--history", type=int, default=1)
    ap.add_argument("--rffd", type=int, default=1000)
    ap.add_argument("--losse-d", dest="losse_d", type=int, default=150)
    ap.add_argument("--curve-points", dest="curve_points", type=int, default=1)
    ap.add_argument("--max-eval", dest="max_eval", type=int, default=0)
    a = ap.parse_args()
    {"control": exp_control, "supervised": exp_supervised, "ident": exp_ident, "growth": exp_growth,
     "mechlib": exp_mechlib, "revision": exp_revision, "stage9": exp_stage9}[a.exp](a)


if __name__ == "__main__":
    main()
