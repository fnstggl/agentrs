"""Environment-provided learning signals (INTERFACE_CONTRACTS section 5, DECISION_LOG D6-7).

    r = signal(xp, cfg, mode, state_prev, state_next) -> f32[A]   (any leading world axes are kept)

Modes are declared per experiment and are the ONLY rewards the environment provides:
* `observation_only`: 0 for every agent;
* `viability`: agent_last_denergy / 16 (the agent's own energy change over the tick);
* `survival`: 1 for every agent alive after the tick;
* `intake` (D6-22): the net chemical energy the world credited to the agent for the reaction its own successful
  REACT catalysed this tick, / 16 (same scale as viability): rx_delta_e of the applied reaction minus any excess above
  the energy cap released as heat; 0 on every other tick. Computed from the two states as
  agent_last_denergy + basal_cost + react_cost on ticks where agent_last_action == REACT and agent_last_ok == 1, which
  equals crucible6.evalx.l1a2.react_attribution's `credited` exactly whenever react_cost >= 1 (a successful REACT then
  implies the full upkeep and REACT cost were paid; tested bit for bit on both backends). A reaction followed by its
  reverse nets exactly 0, so cycling cannot raise it. It is a RESOURCE signal (not observation-only learning).
Agents already dead in `state_prev` receive 0 in every mode (their episode has ended). Intrinsic rewards are computed
by learners, never here.
"""
from __future__ import annotations

from ..config import WorldConfig

MODES = ("observation_only", "viability", "survival", "intake")


def signal(xp, cfg: WorldConfig, mode: str, state_prev, state_next):
    if mode not in MODES:
        raise ValueError(f"unknown signal mode {mode!r}; declared modes: {MODES}")
    was_alive = (xp.asarray(state_prev["agent_alive"]) > 0).astype(xp.float32)
    if mode == "observation_only":
        return xp.zeros_like(was_alive)
    if mode == "viability":
        return xp.asarray(state_next["agent_last_denergy"]).astype(xp.float32) / 16.0 * was_alive
    if mode == "intake":
        return intake_energy(xp, cfg, state_prev, state_next).astype(xp.float32) / 16.0
    return (xp.asarray(state_next["agent_alive"]) > 0).astype(xp.float32) * was_alive


def intake_energy(xp, cfg: WorldConfig, state_prev, state_next):
    """int32 [..., A]: net chemical energy credited this tick to each agent by its own successful REACT (0 otherwise)."""
    if cfg.react_cost < 1:
        raise ValueError("intake attribution from states needs react_cost >= 1 (see module docstring)")
    from ..schema import a_react
    was_alive = xp.asarray(state_prev["agent_alive"]) > 0
    ok = (was_alive & (xp.asarray(state_next["agent_last_action"]) == a_react(cfg))
          & (xp.asarray(state_next["agent_last_ok"]) > 0))
    den = xp.asarray(state_next["agent_last_denergy"]).astype(xp.int32)
    return xp.where(ok, den + (cfg.basal_cost + cfg.react_cost), 0).astype(xp.int32)
