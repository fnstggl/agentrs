"""Environment-provided learning signals (INTERFACE_CONTRACTS section 5, DECISION_LOG D6-7).

    r = signal(xp, cfg, mode, state_prev, state_next) -> f32[A]   (any leading world axes are kept)

Modes are declared per experiment and are the ONLY rewards the environment provides:
* `observation_only`: 0 for every agent;
* `viability`: agent_last_denergy / 16 (the agent's own energy change over the tick);
* `survival`: 1 for every agent alive after the tick.
Agents already dead in `state_prev` receive 0 in every mode (their episode has ended). Intrinsic rewards are computed
by learners, never here.
"""
from __future__ import annotations

from ..config import WorldConfig

MODES = ("observation_only", "viability", "survival")


def signal(xp, cfg: WorldConfig, mode: str, state_prev, state_next):
    if mode not in MODES:
        raise ValueError(f"unknown signal mode {mode!r}; declared modes: {MODES}")
    was_alive = (xp.asarray(state_prev["agent_alive"]) > 0).astype(xp.float32)
    if mode == "observation_only":
        return xp.zeros_like(was_alive)
    if mode == "viability":
        return xp.asarray(state_next["agent_last_denergy"]).astype(xp.float32) / 16.0 * was_alive
    return (xp.asarray(state_next["agent_alive"]) > 0).astype(xp.float32) * was_alive
