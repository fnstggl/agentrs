"""E-B8 — long-horizon plasticity: 100 / 1,000 / 10,000 task shifts (DIRECTIVE Part 5 §25 E-B8, §11 D).

Hidden structure
----------------
A growing library of random nonlinear mechanisms g_m: R^d -> R (tanh networks): ``n_mech0`` exist from the start,
and up to ``n_new_mech`` more are introduced later (each with probability ``p_new`` per shift after
``new_mech_after``); a task containing a newly introduced mechanism is GENUINELY NOVEL (no amount of past data
helps with that component). Every task is y = sum_m c_m g_m(x) + noise with sparse coefficients c (``k_active``
mechanisms), x ~ N(0, I_d) for every task, and the public descriptor e = P c (P fixed random orthogonal over the
maximal library size) — the global function f(x, e) is stationary, so a perfect cumulative learner never has to
forget anything; the challenge is to KEEP LEARNING over thousands of shifts with few samples per task.

Shift types (``private["task_type"]``): "repeat" (exact copy of a task from the last ``recent`` tasks), "delayed"
(exact copy of a task at least ``delay_min`` shifts old: a delayed opportunity to reuse prior knowledge),
"new_mech" (includes a mechanism introduced at this shift), "novel" (new random combination of the current library).

Capabilities ``task_<t>``: for horizons above ``n_eval_caps`` only a stratified subsample (by time and type) is
materialised; ``protocol["fresh_tasks"]`` lists the tasks on which the evaluator trains a FRESH learner on exactly
the same events (matched training budget) for the plasticity ratio (§11 D: acquisition, AUC, early/middle/late
learning speed).

Difficulty knobs: n_shifts, n_train, d_x, n_mech0, n_new_mech, p_new, new_mech_after, k_active, p_repeat, recent,
p_delayed, delay_min, freq, noise.
"""
from __future__ import annotations

import numpy as np

from ._common import TanhNet, random_orthogonal
from .contract import Capability, Episode, Rngs, batch_events, regular_eval_points, resolve, seed_role

FAMILY, VERSION = "E-B8", "1"

DEFAULTS = dict(n_shifts=100, n_train=32, d_x=4, n_mech0=6, n_new_mech=4, p_new=0.05, new_mech_after=20,
                k_active=2, p_repeat=0.25, recent=10, p_delayed=0.2, delay_min=30, freq=1.5, noise=0.02,
                n_eval=32, n_eval_caps=200, n_fresh=20, batch=16, n_eval_points=20)

KNOBS = {
    "n_shifts": "number of tasks (100 / 1,000 / 10,000)", "n_train": "samples per task (budget per shift)",
    "d_x": "input dim", "n_mech0": "initial library size", "n_new_mech": "mechanisms introduced later",
    "p_new": "per-shift probability of introducing a new mechanism", "new_mech_after": "no new mechanism before",
    "k_active": "mechanisms per task", "p_repeat": "probability of an exact recent repeat",
    "recent": "window for repeats", "p_delayed": "probability of delayed reuse",
    "delay_min": "minimum age (in shifts) of the task copied by a delayed reuse", "freq": "mechanism roughness",
    "n_eval_caps": "max capabilities materialised", "n_fresh": "tasks with a matched fresh-learner baseline",
}

PRESETS = {"h100": {}, "h1000": dict(n_shifts=1000, n_new_mech=8, p_new=0.01, delay_min=100),
           "h10000": dict(n_shifts=10000, n_new_mech=16, p_new=0.002, delay_min=1000, n_eval=16),
           "calib": {}}


def make(config: dict | None = None, seed: int = 0) -> Episode:
    cfg = resolve(DEFAULTS, config)
    R = Rngs(FAMILY, seed)
    rs, rtr = R("structure"), R("train")
    d, k = cfg["d_x"], cfg["k_active"]
    Mmax = cfg["n_mech0"] + cfg["n_new_mech"]
    mechs = [TanhNet(rs, d, 1, 32, cfg["freq"]) for _ in range(Mmax)]
    P = random_orthogonal(rs, Mmax)
    T = cfg["n_shifts"]
    lib = cfg["n_mech0"]
    last_use = np.full(Mmax, -1)
    coefs, types, intro = [], [], {}
    for t in range(T):
        u = rtr.random()
        if t >= cfg["new_mech_after"] and lib < Mmax and rtr.random() < cfg["p_new"]:
            m_new = lib
            lib += 1
            intro[m_new] = t
            others = rtr.choice(m_new, k - 1, replace=False) if k > 1 else []
            combo, typ = [m_new] + list(others), "new_mech"
        elif t > 0 and u < cfg["p_repeat"]:
            src = int(rtr.integers(max(0, t - cfg["recent"]), t))
            coefs.append(coefs[src].copy())
            types.append("repeat")
            last_use[np.flatnonzero(coefs[-1])] = t
            continue
        elif u < cfg["p_repeat"] + cfg["p_delayed"] and t >= cfg["delay_min"]:
            src = int(rtr.integers(0, t - cfg["delay_min"] + 1))
            coefs.append(coefs[src].copy())
            types.append("delayed")
            last_use[np.flatnonzero(coefs[-1])] = t
            continue
        else:
            combo, typ = list(rtr.choice(lib, k, replace=False)), "novel"
        c = np.zeros(Mmax)
        c[combo] = rtr.choice([-1.0, 1.0], k) * rtr.uniform(0.5, 1.5, k)
        coefs.append(c)
        types.append(typ)
        last_use[combo] = t

    def target(x, c):
        out = np.zeros((len(x), 1))
        for m in np.flatnonzero(c):
            out += c[m] * mechs[m](x)
        return out

    def pub(x, c):
        return np.concatenate([x, np.repeat((P @ c)[None], len(x), 0)], 1)

    # stratified capability subsample (all tasks when T <= n_eval_caps)
    if T <= cfg["n_eval_caps"]:
        cap_tasks = list(range(T))
    else:
        rsel = R("cap_select")
        bins = np.array_split(np.arange(T), cfg["n_eval_caps"] // 2)
        pick = {int(rsel.choice(b)) for b in bins}
        for typ in ("new_mech", "delayed", "repeat", "novel"):
            idx = [t for t in range(T) if types[t] == typ]
            if idx:
                pick |= set(int(v) for v in rsel.choice(idx, min(len(idx), cfg["n_eval_caps"] // 8), replace=False))
        cap_tasks = sorted(pick)
    cap_set = set(cap_tasks)
    events, boundaries, caps = [], [], []
    task_event_range = []
    rdev, rsea = R("dev_anchor"), R("sealed")
    for t in range(T):
        x = rtr.standard_normal((cfg["n_train"], d))
        yc = target(x, coefs[t])
        if t > 0:
            boundaries.append(len(events))
        s = len(events)
        events += batch_events(pub(x, coefs[t]), yc + cfg["noise"] * rtr.standard_normal(yc.shape), cfg["batch"])
        task_event_range.append([s, len(events)])
        if t in cap_set:
            splits, orc = {}, {}
            for name, rng in (("dev_anchor", rdev), ("sealed", rsea)):
                xe = rng.standard_normal((cfg["n_eval"], d))
                ye = target(xe, coefs[t])
                splits[name] = (pub(xe, coefs[t]), ye + cfg["noise"] * rng.standard_normal(ye.shape))
                orc[name] = ye
            caps.append(Capability(f"task_{t}", len(events) - 1, "regression", splits,
                                   private={"oracle": orc, "task_type": types[t], "combo":
                                            np.flatnonzero(coefs[t]).tolist(), "shift": t}))
    rf = R("fresh_select")
    fresh = sorted(int(v) for v in rf.choice(cap_tasks, min(cfg["n_fresh"], len(cap_tasks)), replace=False))
    return Episode(FAMILY, VERSION, cfg, int(seed), seed_role(seed), "regression", d + Mmax, 1, 0, events,
                   boundaries, caps, regular_eval_points(len(events), cfg["n_eval_points"]),
                   protocol={"metrics": ["D", "C", "G"], "prequential": True,
                             "fresh_tasks": [{"task": t, "events": task_event_range[t]} for t in fresh],
                             "phases": "report acquisition/AUC in early / middle / late thirds of the horizon",
                             "per_type": "report every metric separately for repeat / delayed / new_mech / novel"},
                   public_info={"in_dim": d + Mmax, "out_dim": 1, "x_layout": f"[x({d}), e({Mmax})]"},
                   private={"task_type": types, "coefs": np.array(coefs), "mech_introduced_at": intro,
                            "n_mech_final": lib, "task_event_range": task_event_range,
                            "mechanisms": [m.params() for m in mechs]})
