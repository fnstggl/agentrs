"""Reference backend: the semantic source of truth for the world transition (INTERFACE_CONTRACTS section 3).

    state1, events = ref.step(cfg, params, state0, actions)
    state, events_list = ref.rollout(cfg, params, state, action_fn, n_ticks)
    report = ref.invariants(cfg, params, state0, state)
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..config import WorldConfig
from .invariants import invariants, total_atoms, total_energy
from .step import decode_action, step


def rollout(cfg: WorldConfig, params: dict, state: dict, action_fn: Callable[[dict], np.ndarray], n_ticks: int,
            keep_events: bool = True, check_invariants: bool = False):
    """Run n_ticks with ``actions = action_fn(state)`` each tick. Returns (final state, list of per-tick events)
    (an empty list when keep_events is False). With check_invariants, raises AssertionError at the first tick whose
    section 3.4 invariants fail (relative to the starting state)."""
    s0 = state
    events_list = []
    for _ in range(int(n_ticks)):
        state, ev = step(cfg, params, state, action_fn(state))
        if keep_events:
            events_list.append(ev)
        if check_invariants:
            rep = invariants(cfg, params, s0, state)
            if not rep["ok"]:
                raise AssertionError(f"invariants failed at tick {int(state['tick'])}: {rep}")
    return state, events_list


def wait_actions(cfg: WorldConfig) -> Callable[[dict], np.ndarray]:
    """action_fn that makes every agent WAIT."""
    return lambda state: np.zeros(cfg.n_agents, dtype=np.int32)


__all__ = ["step", "rollout", "invariants", "total_energy", "total_atoms", "decode_action", "wait_actions"]
