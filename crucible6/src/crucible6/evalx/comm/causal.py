"""Causal influence of received messages on listener actions (INTERFACE_CONTRACTS_v3 8.2, ruling M9: a PRIMARY,
meaning-free L3 statistic).

Two complementary interventions:

* **Policy level (CIC, Lowe et al. 2019).** For a listener record (observation o_t with a delivered message m,
  recurrent state h_t), draw K counterfactual messages m' from the empirical message distribution P_hat(M), rewrite
  the observation (``intervene(o_t, m')``) and compare the listener's action distributions:
  ``CIC = mean JS(pi(.|o_t, h_t) || pi(.|o_t[m -> m'], h_t))`` (bits, in [0, 1]), through the learner's evaluator-only
  probe ``policy_dist`` (no update). Deterministic listeners report the FLIP RATE (fraction of interventions that
  change the argmax action).
* **World level (message swap on a world fork).** Copy the world at tick t (a fork), replace the sender's delivered
  utterance in the copy (``state["agent_utter"][sender]``), and run both branches for H ticks with the same
  policies (deterministic given state and tick, or with common random numbers). The listener's action sequences and
  any registered outcome are compared: first-action flip, first divergent tick, outcome difference. This measures
  influence through the whole loop (the listener's later behaviour and the world), at the cost of changing what
  every receiver in range hears.

Both are summarised with bootstrap CIs over the sampled (episode, tick) records; ``hierarchical`` CIs over learner
seeds and episodes come from ``evalx.stats.hierarchical_bootstrap``.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def js_divergence(p, q, eps: float = 1e-12) -> float:
    """Jensen-Shannon divergence in bits (base 2, in [0, 1]) between two discrete distributions."""
    p = np.asarray(p, np.float64)
    q = np.asarray(q, np.float64)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def kl(a, b):
        nz = a > eps
        return float((a[nz] * np.log2(a[nz] / np.maximum(b[nz], eps))).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def _boot_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> list:
    if len(x) == 0:
        return [None, None]
    g = np.random.default_rng(seed)
    means = x[g.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def cic(records, policy_dist: Callable, intervene: Callable, message_pool, K: int = 8, seed: int = 0) -> dict:
    """Policy-level causal influence of communication.

    records: iterable of dicts {"obs", "h" (recurrent state or None), "message" (the delivered message), optional
    "group" (e.g. (seed, episode) for hierarchical CIs)}. policy_dist(obs, h) -> action probabilities (evaluator-only
    probe, no update). intervene(obs, m') -> obs with the delivered message replaced by m'. message_pool: the
    empirical messages P_hat(M) is drawn from (e.g. all delivered messages of the evaluation)."""
    pool = list(message_pool)
    if not pool:
        raise ValueError("empty message pool")
    g = np.random.default_rng(seed)
    per, flips, groups = [], [], []
    for rec in records:
        p0 = np.asarray(policy_dist(rec["obs"], rec.get("h")), np.float64)
        a0 = int(np.argmax(p0))
        js, fl = [], []
        for _ in range(int(K)):
            m2 = pool[int(g.integers(0, len(pool)))]
            p1 = np.asarray(policy_dist(intervene(rec["obs"], m2), rec.get("h")), np.float64)
            js.append(js_divergence(p0, p1))
            fl.append(int(np.argmax(p1)) != a0)
        per.append(float(np.mean(js)))
        flips.append(float(np.mean(fl)))
        groups.append(rec.get("group"))
    per_a, flips_a = np.asarray(per), np.asarray(flips)
    return {"n_records": int(len(per)), "K": int(K), "cic_mean": float(per_a.mean()) if len(per) else None,
            "cic_ci95": _boot_ci(per_a, seed=seed + 1), "flip_rate": float(flips_a.mean()) if len(per) else None,
            "flip_rate_ci95": _boot_ci(flips_a, seed=seed + 2), "per_record": per, "groups": groups}


def flip_rate(records, act: Callable, intervene: Callable, message_pool, K: int = 8, seed: int = 0) -> dict:
    """Deterministic listeners (Track D): fraction of interventions that change the chosen action."""
    pool = list(message_pool)
    g = np.random.default_rng(seed)
    out = []
    for rec in records:
        a0 = act(rec["obs"], rec.get("h"))
        out.append(np.mean([act(intervene(rec["obs"], pool[int(g.integers(0, len(pool)))]), rec.get("h")) != a0
                            for _ in range(int(K))]))
    x = np.asarray(out, np.float64)
    return {"n_records": int(len(x)), "K": int(K), "flip_rate": float(x.mean()) if len(x) else None,
            "flip_rate_ci95": _boot_ci(x, seed=seed + 1)}


def _copy(state: dict) -> dict:
    return {k: np.array(v, copy=True) for k, v in state.items()}


def message_swap_fork(step_fn: Callable, cfg, params, state: dict, policy: Callable, listener: int, sender: int,
                      new_utter, horizon: int, outcome: Callable | None = None) -> dict:
    """World-level counterfactual: fork ``state`` (a deep copy), set the fork's ``agent_utter[sender] = new_utter``
    (what receivers observe next), and run both branches ``horizon`` ticks with ``policy(state) -> (actions[A],
    utter[A, B])`` and ``step_fn(cfg, params, state, actions, utter) -> (state, events)``. Returns the listener's
    first-action flip, the first tick at which its actions differ, the fraction of differing listener actions,
    and ``outcome(final_state) `` for both branches when given."""
    a = _copy(state)
    b = _copy(state)
    nu = np.asarray(new_utter, dtype=b["agent_utter"].dtype)
    if np.array_equal(b["agent_utter"][sender], nu):
        same = True
    else:
        same = False
    b["agent_utter"][sender] = nu
    acts_a, acts_b = [], []
    for _ in range(int(horizon)):
        xa, ua = policy(a)
        xb, ub = policy(b)
        acts_a.append(int(np.asarray(xa)[listener]))
        acts_b.append(int(np.asarray(xb)[listener]))
        a, _ = step_fn(cfg, params, a, np.asarray(xa), np.asarray(ua))
        b, _ = step_fn(cfg, params, b, np.asarray(xb), np.asarray(ub))
    diff = [x != y for x, y in zip(acts_a, acts_b)]
    out = {"swap_is_identity": same, "first_action_changed": bool(diff[0]) if diff else False,
           "first_divergent_tick": (int(state["tick"]) + diff.index(True)) if any(diff) else None,
           "fraction_actions_changed": float(np.mean(diff)) if diff else 0.0}
    if outcome is not None:
        out["outcome_intact"] = float(outcome(a))
        out["outcome_swapped"] = float(outcome(b))
        out["outcome_diff"] = out["outcome_swapped"] - out["outcome_intact"]
    return out


def swap_study(samples, step_fn, cfg, params_of: Callable, policy_of: Callable, message_pool, horizon: int,
               outcome: Callable | None = None, seed: int = 0) -> dict:
    """Many world-fork swaps. samples: iterable of dicts {"state", "listener", "sender", "group"?, "world"?};
    params_of(sample) -> params; policy_of(sample) -> policy. Each sample gets one counterfactual utterance drawn from
    the pool, redrawn (up to 16 times) while it equals the sent one."""
    pool = [np.asarray(m) for m in message_pool]
    g = np.random.default_rng(seed)
    rows = []
    for s in samples:
        cur = np.asarray(s["state"]["agent_utter"][s["sender"]])
        m2 = pool[int(g.integers(0, len(pool)))]
        for _ in range(16):
            if not np.array_equal(m2, cur):
                break
            m2 = pool[int(g.integers(0, len(pool)))]
        r = message_swap_fork(step_fn, cfg, params_of(s), s["state"], policy_of(s), s["listener"], s["sender"], m2,
                              horizon, outcome)
        r["group"] = s.get("group")
        rows.append(r)
    first = np.asarray([r["first_action_changed"] for r in rows], np.float64)
    frac = np.asarray([r["fraction_actions_changed"] for r in rows], np.float64)
    out = {"n": len(rows), "first_action_flip_rate": float(first.mean()) if rows else None,
           "first_action_flip_ci95": _boot_ci(first, seed=seed + 1),
           "fraction_actions_changed": float(frac.mean()) if rows else None,
           "fraction_actions_changed_ci95": _boot_ci(frac, seed=seed + 2), "rows": rows}
    if outcome is not None and rows:
        d = np.asarray([r["outcome_diff"] for r in rows])
        out["outcome_diff_mean"], out["outcome_diff_ci95"] = float(d.mean()), _boot_ci(d, seed=seed + 3)
    return out


__all__ = ["js_divergence", "cic", "flip_rate", "message_swap_fork", "swap_study"]
