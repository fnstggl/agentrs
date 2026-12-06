"""Evaluator-side message-intervention hook (contract v3 8; WS-N causal influence of received messages).

SIMULATOR / EVALUATOR ROLE ONLY. It needs the full world state and params (it re-renders observations), so it lives
with the simulator-side code; it is never passed to, stored in or imported by a learner (crucible6.learn does not
import it; a jailed learner can import only crucible6_client, ISOLATION_DESIGN.md section 2; a test checks both).

    obs_cf = counterfactual_obs(cfg, params, state, receivers, replace)
    out = intervene(policy_dist, ls_snapshot, cfg, params, state, rec_state, receivers, replace, first=None)

`replace(sent int32[A, B]) -> int32[A, B]` gives the frames the `receivers` get from every sender instead of what was
sent (e.g. silence: `lambda s: s * 0`; a fixed symbol; a shuffle). It is applied through ref.step3.inbox's
receiver-side delivery filter, so who is within reach never changes; other receivers see the factual frames.
`policy_dist` is the learner object's evaluator probe (PopLearner.policy_dist: distributions only, no update, the
snapshot untouched); `intervene` returns the factual and counterfactual distributions of the receivers' slots.
"""
from __future__ import annotations

import numpy as np

from .observe import observe
from .public import public_params, sensing_v3


def counterfactual_obs(cfg, params: dict, state: dict, receivers, replace) -> dict:
    receivers = [int(j) for j in receivers]

    def f(sent):
        A, B = sent.shape
        frames = np.array(np.broadcast_to(sent, (A, A, B)))
        new = np.asarray(replace(sent.copy()), np.int32)
        if new.shape != (A, B):
            raise ValueError(f"replace must return int32[{A}, {B}]")
        frames[receivers] = new
        return frames

    return observe(np, cfg, public_params(params), state, sensing=sensing_v3(cfg, params, state, deliver_filter=f))


def intervene(policy_dist, ls_snapshot, cfg, params: dict, state: dict, rec_state, receivers, replace,
              first=None) -> dict:
    """Factual vs counterfactual policy distributions of the `receivers` (one world; batch axis of size 1)."""
    receivers = [int(j) for j in receivers]
    fact = observe(np, cfg, public_params(params), state, sensing=sensing_v3(cfg, params, state))
    cf = counterfactual_obs(cfg, params, state, receivers, replace)
    f1 = None if first is None else np.asarray(first, bool)[None]
    pf = policy_dist(ls_snapshot, {k: v[None] for k, v in fact.items()}, rec_state, first=f1)
    pc = policy_dist(ls_snapshot, {k: v[None] for k, v in cf.items()}, rec_state, first=f1)
    return {"receivers": receivers,
            "factual": {k: np.asarray(pf[k])[0, receivers] for k in ("action_probs", "symbol_probs", "value")},
            "counterfactual": {k: np.asarray(pc[k])[0, receivers] for k in ("action_probs", "symbol_probs", "value")},
            "obs_changed": bool(any(not np.array_equal(fact[k][receivers], cf[k][receivers]) for k in fact))}
