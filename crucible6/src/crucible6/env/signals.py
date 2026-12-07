"""Environment-provided learning signals (INTERFACE_CONTRACTS section 5, DECISION_LOG D6-7).

    r = signal(xp, cfg, mode, state_prev, state_next) -> f32[A]   (any leading world axes are kept)

Modes are declared per experiment and are the ONLY rewards the environment provides:
* `observation_only`: 0 for every agent;
* `viability`: agent_last_denergy / 16 (the agent's own energy change over the tick);
* `survival`: 1 for every agent alive after the tick;
* `team_intake` (v3 worlds; contract v3 6, D6-25 ruling M4): mean `intake` over the agent's team (a declared
  cooperative objective; never a reward for communicating);
* `intake` (D6-22): the net chemical energy the world credited to the agent for the reaction its own successful
  REACT catalysed this tick, / 16 (same scale as viability): rx_delta_e of the applied reaction minus any excess above
  the energy cap released as heat; 0 on every other tick. Computed from the two states as
  agent_last_denergy + basal_cost + react_cost on ticks where agent_last_action == REACT and agent_last_ok == 1, which
  equals crucible6.evalx.l1a2.react_attribution's `credited` exactly whenever react_cost >= 1 (a successful REACT then
  implies the full upkeep and REACT cost were paid; tested bit for bit on both backends). A reaction followed by its
  reverse nets exactly 0, so cycling cannot raise it. It is a RESOURCE signal (not observation-only learning).
* `priced_intake` (D6-68, L1-V; v1 worlds): the agent's own energy change with the cost of its own action priced at
  lambda in [0, 1]:
      r_t = [dE_t + basal_paid_t + (1 - lambda_t) * spent_t] / 16
  dE_t = agent_last_denergy (its energy change over the tick: credited chemistry, net of cap spill, minus upkeep and
  the energy its action spent); basal_paid_t = min(basal_cost, E_{t-1}); spent_t = cost_paid_t + heat_moved_t with
  cost_paid_t = c(a_{t-1}) if E_{t-1} - basal_paid_t >= c(a_{t-1}) else 0 (the v1 charging rule: an action the agent
  cannot afford fails uncharged; an afforded action stays charged even when its effect fails; c = the DECLARED
  action-cost table schema.action_cost_table(cfg)) and heat_moved_t = min(heat_units, E_{t-1} - basal_paid_t -
  heat_cost) when a_{t-1} is APPLY_HEAT and last_ok = 1 (the energy APPLY_HEAT moves into the front cell), else 0.
  Every term is computable from the agent's own consecutive observations (energy, last action, last_ok) and the
  declared configuration: it reads only agent_alive, agent_energy (previous state), agent_last_denergy,
  agent_last_action and agent_last_ok (next state), all in env.observe's STATE_KEYS_READ; never world params, pool
  records or simulator internals. Endpoints: lambda = 0
  gives exactly `intake` (D6-22); lambda = 1 gives the net balance B = (dE + basal_paid) / 16 = (intake - cost) / 16
  (WAIT scores 0). Cap spill is inside dE at every lambda. lambda_t comes from an ENVIRONMENT-SIDE schedule fixed
  before training (VecEnv(..., signal_schedule={"ramp_steps": R}): lambda = min(1, steps / R), steps = env steps
  taken by this environment instance since reset; R = 0 means lambda = 1).
Agents already dead in `state_prev` receive 0 in every mode (their episode has ended). Intrinsic rewards are computed
by learners, never here.
"""
from __future__ import annotations

from ..config import WorldConfig

MODES = ("observation_only", "viability", "survival", "intake", "team_intake", "priced_intake")
PRICED_INTAKE_KEYS = {"prev": ("agent_alive", "agent_energy"),
                      "next": ("agent_last_denergy", "agent_last_action", "agent_last_ok")}


def signal(xp, cfg: WorldConfig, mode: str, state_prev, state_next, lam=None):
    if mode not in MODES:
        raise ValueError(f"unknown signal mode {mode!r}; declared modes: {MODES}")
    if mode == "priced_intake":
        if lam is None:
            raise ValueError("priced_intake needs lambda from the environment's declared schedule")
        return priced_intake(xp, cfg, state_prev, state_next, lam)
    was_alive = (xp.asarray(state_prev["agent_alive"]) > 0).astype(xp.float32)
    if mode == "observation_only":
        return xp.zeros_like(was_alive)
    if mode == "viability":
        return xp.asarray(state_next["agent_last_denergy"]).astype(xp.float32) / 16.0 * was_alive
    if mode == "intake":
        return intake_energy(xp, cfg, state_prev, state_next).astype(xp.float32) / 16.0
    if mode == "team_intake":
        return team_intake(xp, cfg, state_prev, state_next) * was_alive
    return (xp.asarray(state_next["agent_alive"]) > 0).astype(xp.float32) * was_alive


def team_onehot(cfg: WorldConfig):
    """numpy f32 [A, T] (static, from the configuration; teams are never observed)."""
    import numpy as np
    m3 = getattr(cfg, "m3", None)
    if m3 is None:
        raise ValueError("team_intake is a v3 signal (cfg.m3 set; contract v3 6, D6-25)")
    teams = [0] * cfg.n_agents if m3.teams is None else [int(t) for t in m3.teams]
    T = max(teams) + 1
    return (np.asarray(teams)[:, None] == np.arange(T)[None, :]).astype(np.float32)


def team_intake(xp, cfg: WorldConfig, state_prev, state_next):
    """f32 [..., A]: the mean intake (/ 16) over the agent's team (contract v3 6, ruling M4: a declared COOPERATIVE
    objective). Reading: the mean is over every slot of the team (team size from the configuration; dead members and
    members that did not react contribute 0)."""
    oh = xp.asarray(team_onehot(cfg))                                          # [A, T]
    x = intake_energy(xp, cfg, state_prev, state_next).astype(xp.float32) / 16.0
    mean = (x @ oh) / xp.sum(oh, axis=0)                                       # [..., T]
    return mean @ oh.T


def intake_energy(xp, cfg: WorldConfig, state_prev, state_next):
    """int32 [..., A]: net chemical energy credited this tick to each agent by its own successful REACT (0 otherwise)."""
    if cfg.react_cost < 1:
        raise ValueError("intake attribution from states needs react_cost >= 1 (see module docstring)")
    from ..schema import a_react
    was_alive = xp.asarray(state_prev["agent_alive"]) > 0
    ok = (was_alive & (xp.asarray(state_next["agent_last_action"]) == a_react(cfg))
          & (xp.asarray(state_next["agent_last_ok"]) > 0))
    den = xp.asarray(state_next["agent_last_denergy"]).astype(xp.int32)
    credited = den + (cfg.basal_cost + cfg.react_cost)
    m3 = getattr(cfg, "m3", None)
    if m3 is not None:
        # v3: in the same tick the agent may also pay for its own utterance (3.5, right after its action) and receive
        # energy by another agent's TRANSFER_E (3.7, net of cap excess = agent_recv_energy); neither is chemistry
        credited = credited - xp.asarray(state_next["agent_recv_energy"]).astype(xp.int32)
        if m3.channel == "parallel":
            n = xp.sum((xp.asarray(state_next["agent_utter"]) > 0).astype(xp.int32), axis=-1)
            credited = credited + int(m3.utter_cost) * n
    return xp.where(ok, credited, 0).astype(xp.int32)


def priced_intake(xp, cfg: WorldConfig, state_prev, state_next, lam):
    """f32 [..., A]: [dE + basal_paid + (1 - lam) * spent] / 16 for agents alive at the start of the tick, else 0
    (see the module docstring; reads only PRICED_INTAKE_KEYS)."""
    if getattr(cfg, "m3", None) is not None or getattr(cfg, "m2", None) is not None:
        raise ValueError("priced_intake is defined for v1 worlds (D6-68)")
    from ..schema import a_heat, action_cost_table
    i32, f32 = xp.int32, xp.float32
    was_alive = xp.asarray(state_prev["agent_alive"]) > 0
    e_prev = xp.asarray(state_prev["agent_energy"]).astype(i32)
    den = xp.asarray(state_next["agent_last_denergy"]).astype(i32)
    table = xp.asarray(action_cost_table(cfg), dtype=i32)
    a = xp.clip(xp.asarray(state_next["agent_last_action"]).astype(i32), 0, table.shape[0] - 1)
    c = table[a]
    basal_paid = xp.minimum(e_prev, int(cfg.basal_cost)).astype(i32)
    cost_paid = xp.where(e_prev - basal_paid >= c, c, 0).astype(i32)
    ok = xp.asarray(state_next["agent_last_ok"]) > 0
    heat_moved = xp.where((a == a_heat(cfg)) & ok,
                          xp.minimum(int(cfg.heat_units), e_prev - basal_paid - int(cfg.heat_cost)), 0).astype(i32)
    spent = cost_paid + heat_moved
    lam = xp.asarray(lam, dtype=f32)
    r = ((den + basal_paid).astype(f32) + (f32(1.0) - lam) * spent.astype(f32)) / f32(16.0)
    return xp.where(was_alive, r, f32(0.0)).astype(f32)
