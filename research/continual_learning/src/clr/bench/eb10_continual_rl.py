"""E-B10 — continual RL on the causal worlds, benchmark levels 1-5 of DIRECTIVE Part 5 §15 (§25 E-B10).

Built on clr.worlds (factored causal worlds, objectives, control streams) and clr.planning (CEM-MPC, OA/Losse-FTL,
ridge and MLP world models, FQI, the continual control evaluator) — reused, not rewritten.

Hidden structure (``private``): one clr.worlds.WorldFamily (fixed parent slots per variable, a library of M
mechanisms of four types, hidden AR(1) confounders and action delay as set by the level), a recurring pool of
``n_variants`` variants (mechanism per variable) and the task -> variant sequence; at level 5 the pool is generated
by sparse single-variable shifts from a base variant. Objectives (reward functions over observed variables) are
public and given to the agent; 20% of objective combinations are held out (unseen, zero-shot).

Levels (``level``; each removes a privilege of the previous one; report every level separately)
----------------------------------------------------------------------------------------------
  1  ground-truth parent structure AND mechanism identity: public_info declares the parent adjacency; the
     observation carries a one-hot mechanism id per variable. (PRIVILEGED DIAGNOSTIC LEVEL, labelled as such.)
  2  ground-truth parents, unknown identity: parents declared; no context; the observation carries the previous
     transition (history 1) so the current mechanisms are inferable from action-outcome evidence only.
  3  unknown parents, observable context: no structure declared; per-variable mechanism codes observed.
  4  unknown parents, partially observable context: 2 hidden AR(1) confounders, observation noise, codes observed
     with noise; history 1.
  5  delayed, stochastic, changing: action delay 1, larger transition noise, hidden confounders, no context, history
     2, and the variant pool is built by SPARSE silent mechanism shifts from a base variant (neighbouring variants
     differ in one variable's mechanism) with recurrence.

Two interfaces
--------------
(a) Offline transition proxy (``train_events`` / ``capabilities``): trajectories from a fixed interventional
    exploration policy (random actions, do() on each variable with probability ``p_do``), x = [o_t, a_t, ctx,
    history], y = o_{t+1} - o_t. Used for calibration and screening of world models. Oracle = expected one-step delta
    from the FULL hidden state (privileged; levels 4-5 sit below it by construction).
(b) Interactive continual control (``protocol["interactive"]``): the evaluator rebuilds the control stream with
    ``control_stream(ep)`` (evaluator-side; needs ``private``) and runs every agent with the SAME interaction budget
    (``train_rounds`` x ``n_par`` episodes x ``ep_len`` env steps per task) and the SAME planning budget (CEM
    population x horizon x iterations model rows per action; model-free agents report their compute instead), with
    the reward function given (as in OA, Liu et al. ICML 2025). Scores are normalised against a true-model planner
    with a larger budget and a random policy; unseen objective combinations are evaluated zero-shot.

Difficulty knobs: level, n_state, n_action, n_mech, n_variants, n_tasks, n_train (proxy samples per task),
ep_len, p_do, n_eval, plus interactive budgets (train_rounds, n_par, planner_pop, planner_horizon, planner_iters).
"""
from __future__ import annotations

import dataclasses

import numpy as np

from .. import worlds as W
from .contract import Capability, Episode, Rngs, batch_events, regular_eval_points, resolve, seed_role

FAMILY, VERSION = "E-B10", "1"

LEVELS = {
    1: dict(n_hidden=0, delay=0, noise=0.02, obs_noise=0.0, context="ids", history=0, parents_public=True,
            sparse_pool=False),
    2: dict(n_hidden=0, delay=0, noise=0.02, obs_noise=0.0, context="none", history=1, parents_public=True,
            sparse_pool=False),
    3: dict(n_hidden=0, delay=0, noise=0.02, obs_noise=0.0, context="codes", history=0, parents_public=False,
            sparse_pool=False),
    4: dict(n_hidden=2, delay=0, noise=0.02, obs_noise=0.05, context="noisy_codes", history=1, parents_public=False,
            sparse_pool=False),
    5: dict(n_hidden=2, delay=1, noise=0.08, obs_noise=0.05, context="none", history=2, parents_public=False,
            sparse_pool=True),
}

DEFAULTS = dict(level=3, n_state=6, n_action=2, n_mech=8, n_variants=6, n_tasks=24, n_train=240, ep_len=24,
                p_do=0.2, code_noise=0.3, n_eval=192, batch=24, n_eval_points=16,
                train_rounds=3, n_par=2, planner_pop=80, planner_horizon=8, planner_iters=3, n_eval_eps=3,
                n_unseen=6, ctrl_tasks=20)

KNOBS = {
    "level": "1..5 (see docstring)", "n_state": "observed variables", "n_action": "actions",
    "n_mech": "mechanism library size", "n_variants": "variant pool (recurring)", "n_tasks": "tasks",
    "n_train": "proxy transitions per task", "ep_len": "episode length (proxy and interactive)",
    "p_do": "probability of do() per variable per step in the exploration policy",
    "code_noise": "noise on codes (level 4)", "train_rounds": "interactive: training rounds per task",
    "n_par": "interactive: parallel envs per round", "planner_pop": "CEM population (planning budget)",
    "planner_horizon": "CEM horizon", "planner_iters": "CEM iterations", "n_unseen": "unseen objective tasks",
    "ctrl_tasks": "interactive control tasks",
}

PRESETS = {f"L{k}": {"level": k} for k in LEVELS}
PRESETS["calib"] = {}


def _world(cfg: dict, R: Rngs):
    lv = LEVELS[cfg["level"]]
    spec = W.WorldSpec(n_state=cfg["n_state"], n_action=cfg["n_action"], n_hidden=lv["n_hidden"],
                       n_mech=cfg["n_mech"], delay=lv["delay"], noise=lv["noise"], seed=R.int_seed("world"))
    fam = W.WorldFamily(spec)
    rs = R("variants")
    if lv["sparse_pool"]:
        base = fam.random_variant(rs)
        pool = [tuple(int(q) for q in base)]
        while len(pool) < cfg["n_variants"]:
            v = list(pool[int(rs.integers(len(pool)))])
            j = int(rs.integers(fam.n))
            v[j] = int(rs.choice([k for k in range(cfg["n_mech"]) if k != v[j]]))
            if tuple(v) not in pool:
                pool.append(tuple(v))
    else:
        pool = [tuple(int(q) for q in v) for v in fam.make_variants(cfg["n_variants"], seed=R.int_seed("pool"))]
    return fam, lv, pool


def _ctx(fam, lv, cfg, v, N, rng):
    if lv["context"] == "ids":
        oh = np.zeros((fam.n, cfg["n_mech"]))
        oh[np.arange(fam.n), list(v)] = 1.0
        return np.repeat(oh.reshape(1, -1), N, 0)
    if lv["context"] in ("codes", "noisy_codes"):
        c = np.repeat(fam.context(np.array(v), "codes"), N, 0)
        if lv["context"] == "noisy_codes":
            c = c + cfg["code_noise"] * rng.standard_normal(c.shape)
        return c
    return np.zeros((N, 0))


def _ctx_dim(fam, lv, cfg):
    return {"ids": fam.n * cfg["n_mech"], "codes": fam.context_dim("codes"),
            "noisy_codes": fam.context_dim("codes"), "none": 0}[lv["context"]]


def _rollout(fam, lv, cfg, v, n, rng):
    """Exploration trajectories: returns x (n, in_dim), y noisy delta of observations, y_clean (expected delta of the
    true observed state from the full hidden state)."""
    H, m, nobs = lv["history"], fam.m, fam.n
    n_ep = int(np.ceil(n / cfg["ep_len"]))
    env = W.CausalEnv(fam, np.repeat(np.atleast_2d(np.array(v)), n_ep, 0), obs_noise=lv["obs_noise"],
                      seed=int(rng.integers(2 ** 31)))
    env.reset(fam.sample_init(n_ep, rng, "init"))
    hist = [np.zeros((n_ep, nobs + m)) for _ in range(H)]
    ctx = _ctx(fam, lv, cfg, v, n_ep, rng) if lv["context"] != "noisy_codes" else None
    X, Y, Yc = [], [], []
    for _ in range(cfg["ep_len"]):
        A = rng.uniform(-1, 1, (n_ep, m))
        mask = np.zeros((n_ep, fam.n_full), bool)
        mask[:, :nobs] = rng.random((n_ep, nobs)) < cfg["p_do"]
        vals = np.zeros((n_ep, fam.n_full))
        vals[:, :nobs] = rng.uniform(-2.0, 2.0, (n_ep, nobs))
        env.S = np.where(mask, vals, env.S)
        S_before = env.S.copy()
        o_before = env.observe()
        clean = fam.step(np.array(v), S_before, A, noise=False)[:, :nobs] - S_before[:, :nobs]
        env.S = fam.step(np.array(v), env.S, A, env.rng, noise=True)
        o_next = env.observe()
        c = ctx if ctx is not None else _ctx(fam, lv, cfg, v, n_ep, rng)
        X.append(np.concatenate([o_before, A, c] + hist, 1))
        Y.append(o_next - o_before)
        Yc.append(clean)
        if H:
            hist = [np.concatenate([o_before, A], 1)] + hist[:-1]
    X, Y, Yc = np.concatenate(X), np.concatenate(Y), np.concatenate(Yc)
    idx = rng.permutation(len(X))[:n]
    return X[idx], Y[idx], Yc[idx]


def make(config: dict | None = None, seed: int = 0) -> Episode:
    cfg = resolve(DEFAULTS, config)
    if cfg["level"] not in LEVELS:
        raise ValueError(cfg["level"])
    R = Rngs(FAMILY, seed)
    fam, lv, pool = _world(cfg, R)
    rtr = R("train")
    order = list(rtr.permutation(len(pool))) + list(rtr.integers(0, len(pool), max(0, cfg["n_tasks"] - len(pool))))
    events, boundaries, first_end, seq = [], [], {}, []
    for t in range(cfg["n_tasks"]):
        i = int(order[t])
        seq.append(i)
        x, y, _ = _rollout(fam, lv, cfg, pool[i], cfg["n_train"], rtr)
        if t > 0:
            boundaries.append(len(events))
        events += batch_events(x, y, cfg["batch"])
        first_end.setdefault(i, len(events) - 1)
    caps = []
    rdev, rsea = R("dev_anchor"), R("sealed")
    for i, v in enumerate(pool):
        if i not in first_end:
            continue
        splits, orc = {}, {}
        for name, rng in (("dev_anchor", rdev), ("sealed", rsea)):
            x, y, yc = _rollout(fam, lv, cfg, v, cfg["n_eval"], rng)
            splits[name], orc[name] = (x, y), yc
        caps.append(Capability(f"variant_{i}", first_end[i], "regression", splits,
                               private={"oracle": orc, "mech_ids": list(v)}))
    in_dim = events[0]["x"].shape[1]
    pub = {"in_dim": in_dim, "out_dim": fam.n, "level": cfg["level"],
           "x_layout": f"[o({fam.n}), a({fam.m}), ctx({_ctx_dim(fam, lv, cfg)}), history({lv['history']} x "
                       f"[o, a])]"}
    if lv["parents_public"]:
        pub["_declared_privileged"] = True
        pub["declared_structure_adjacency"] = fam.adjacency(include_self=True).tolist()
        if lv["context"] == "ids":
            pub["declared_ids_in_observation"] = True
    interactive = {"env_steps_per_task": cfg["train_rounds"] * cfg["n_par"] * cfg["ep_len"],
                   "train_rounds": cfg["train_rounds"], "n_par": cfg["n_par"], "ep_len": cfg["ep_len"],
                   "planning_budget": {"pop": cfg["planner_pop"], "horizon": cfg["planner_horizon"],
                                       "iters": cfg["planner_iters"],
                                       "model_rows_per_action": cfg["planner_pop"] * cfg["planner_horizon"]
                                       * cfg["planner_iters"]},
                   "n_tasks": cfg["ctrl_tasks"], "n_unseen_objectives": cfg["n_unseen"],
                   "builder": "clr.bench.eb10_continual_rl.control_stream(episode)",
                   "runner": "clr.planning.run_control_stream(agent, stream, ControlCfg(train_rounds, n_par, ...))",
                   "reward_given": True, "normalisation": "(R - R_random) / (R_oracle - R_random)"}
    return Episode(FAMILY, VERSION, cfg, int(seed), seed_role(seed), "regression", in_dim, fam.n, 0, events,
                   boundaries, caps, regular_eval_points(len(events), cfg["n_eval_points"]),
                   protocol={"metrics": ["C", "D", "G", "F"], "interactive": interactive,
                             "report_levels_separately": True},
                   public_info=pub,
                   private={"spec": dataclasses.asdict(fam.spec), "pool": pool, "task_sequence": seq,
                            "level_cfg": lv, "ground_truth": fam.ground_truth(), "seed_role": seed_role(seed)})


def control_stream(ep: Episode) -> W.ControlStream:
    """EVALUATOR-SIDE: rebuild the interactive continual-control stream of an E-B10 episode (uses private info)."""
    cfg = ep.config
    R = Rngs(FAMILY, ep.seed)
    fam, lv, pool = _world(cfg, R)
    rc = R("control")
    prims, train_objs, held_objs = W.objective_library(fam, seed=R.int_seed("objectives"))
    tasks, unseen = [], []
    ctx_kind = lv["context"]
    for t in range(cfg["ctrl_tasks"]):
        vid = int(rc.integers(len(pool)))
        o = train_objs[int(rc.integers(len(train_objs)))]
        ctx = _ctx(fam, lv, cfg, pool[vid], 1, rc)[0]
        tasks.append(W.ControlTask(t, np.array(pool[vid]), o, ctx, fam.sample_init(cfg["n_eval_eps"], rc, "init"),
                                   False, meta={"variant": vid, "objective": o.describe()}))
    seen = sorted({t.meta["variant"] for t in tasks})
    for j in range(min(cfg["n_unseen"], len(held_objs))):
        o = held_objs[j]
        vid = seen[j % len(seen)]
        ctx = _ctx(fam, lv, cfg, pool[vid], 1, rc)[0]
        unseen.append(W.ControlTask(cfg["ctrl_tasks"] + j, np.array(pool[vid]), o, ctx,
                                    fam.sample_init(cfg["n_eval_eps"], rc, "init"), True,
                                    meta={"variant": vid, "objective": o.describe()}))
    name = f"E-B10-L{cfg['level']}[T={cfg['ctrl_tasks']},V={len(pool)},ctx={ctx_kind}]"
    return W.ControlStream(name, fam, tasks, unseen, ctx_kind, cfg["ep_len"],
                           meta={"seed": ep.seed, "level": cfg["level"], "spec": dataclasses.asdict(fam.spec)})
