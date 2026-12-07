"""priced_intake (D6-68, L1-V): r_t = [dE_t + basal_paid_t + (1 - lambda_t) * spent_t] / 16.

* The signal recomputed from the agent's OWN observation stream (energy, last action, last_ok) and the declared costs
  equals the environment's signal, on the reference and the jax backends.
* Endpoints: lambda = 0 is exactly `intake` (D6-22); lambda = 1 is the net balance B = (dE + basal_paid) / 16
  (WAIT scores 0).
* It reads only agent_alive, agent_energy, agent_last_denergy and agent_last_action, which are observation-visible
  state keys: no world params, pool records or simulator internals.
* The schedule is environment-side and fixed at construction: lambda = min(1, steps / ramp_steps).
"""
import inspect

import numpy as np
import pytest

from crucible6 import gen, ref, schema
from crucible6.config import WorldConfig
from crucible6.env import VecEnv
from crucible6.env import signals as SIG
from crucible6.env.pool import WorldPool

CFG = WorldConfig(height=12, width=12, n_agents=4, deposit_fraction=0.35, deposit_max=24)   # level-0 density
SEEDS = [11, 12, 13]
R = 60                                                     # ramp steps: lambda passes through (0, 1) then stays 1
T = 220


def _pool():
    ps = [gen.generate(CFG, s) for s in SEEDS]
    return WorldPool(CFG, SEEDS, ps, [gen.initial_state(CFG, p, s) for p, s in zip(ps, SEEDS)],
                     [{"seed_requested": s, "seed_used": s, "tries": 1, "rejections": []} for s in SEEDS])


def _actions(t, B, A, n):
    rng = np.random.default_rng(1000 + t)
    a = rng.integers(0, n, (B, A)).astype(np.int32)
    u = rng.random((B, A))
    g = rng.integers(0, CFG.chemistry.n_species, (B, A))
    a = np.where(u < 0.35, schema.a_grasp(CFG, 0) + g, a)                  # grasp often and react often, so that
    a = np.where((u >= 0.35) & (u < 0.6), schema.a_react(CFG), a)        # successful REACTs occur
    a = np.where((u >= 0.6) & (u < 0.75), schema.A_TURN_L, a).astype(np.int32)
    return a


def _from_obs(v_prev, v_next, lam):
    """The agent's own recomputation from two consecutive observation vectors."""
    names = schema.obs_vec_fields(CFG)
    e_prev = np.rint(v_prev[..., names.index("energy")] * 1000.0).astype(np.int32)
    e_next = np.rint(v_next[..., names.index("energy")] * 1000.0).astype(np.int32)
    la = v_next[..., names.index("last_action_0"):names.index("last_action_0") + schema.n_actions(CFG)]
    a = np.argmax(la, axis=-1)
    table = np.asarray(schema.action_cost_table(CFG), np.int32)
    c = table[a]
    ok = v_next[..., names.index("last_ok")] > 0
    basal_paid = np.minimum(e_prev, CFG.basal_cost)
    cost_paid = np.where(e_prev - basal_paid >= c, c, 0)
    heat_moved = np.where((a == schema.a_heat(CFG)) & ok,
                          np.minimum(CFG.heat_units, e_prev - basal_paid - CFG.heat_cost), 0)
    spent = cost_paid + heat_moved
    r = ((e_next - e_prev + basal_paid).astype(np.float32) + (np.float32(1.0) - np.float32(lam)) *
         spent.astype(np.float32)) / np.float32(16.0)
    return np.where(e_prev > 0, r, np.float32(0.0)).astype(np.float32)   # alive at the start <=> energy > 0


@pytest.mark.parametrize("backend", ["ref", "jax"])
def test_recomputed_from_the_observation_stream_equals_the_environment_signal(backend):
    E = VecEnv(CFG, backend, n_worlds=len(SEEDS), mode="priced_intake", pool=_pool(), horizon=400,
               order="sequential", signal_schedule={"ramp_steps": R})
    obs = E.reset(np.uint32(0) if backend == "ref" else __import__("jax").random.PRNGKey(0))
    obs = {k: np.asarray(v) for k, v in obs.items()}
    n_checked = n_react_ok = 0
    for t in range(T):
        a = _actions(t, len(SEEDS), CFG.n_agents, schema.n_actions(CFG))
        nobs, r, done, info = E.step(a)
        nobs = {k: np.asarray(v) for k, v in nobs.items()}
        r = np.asarray(r)
        wd = np.asarray(info["world_done"])
        lam = min(1.0, t / R)
        mine = _from_obs(obs["vec"], nobs["vec"], lam)
        keep = ~wd                                         # a world reset replaces the next observation
        assert np.allclose(mine[keep], r[keep], rtol=0, atol=1e-6), (t, np.abs(mine - r)[keep].max())
        if lam in (0.0, 1.0):
            assert np.array_equal(mine[keep], r[keep]), t
        n_checked += int(keep.sum()) * CFG.n_agents
        names = schema.obs_vec_fields(CFG)
        n_react_ok += int(((np.argmax(nobs["vec"][..., names.index("last_action_0"):], -1) == schema.a_react(CFG))
                           & (nobs["vec"][..., names.index("last_ok")] > 0) & keep[:, None]).sum())
        obs = nobs
    assert n_checked > 1000 and n_react_ok > 0


def _transitions():
    p = _pool()
    out = []
    for b in range(len(SEEDS)):
        s = p.states[b]
        for t in range(T):
            a = _actions(t, 1, CFG.n_agents, schema.n_actions(CFG))[0]
            s1, _ = ref.step(CFG, p.params[b], s, a)
            out.append((s, s1))
            s = s1
            if not (s["agent_alive"] > 0).any():
                break
    return out


def test_endpoints_intake_and_net_balance():
    tr = _transitions()
    n_ok = n_heat = 0
    for s, s1 in tr:
        r0 = SIG.signal(np, CFG, "priced_intake", s, s1, lam=0.0)
        r1 = SIG.signal(np, CFG, "priced_intake", s, s1, lam=1.0)
        assert np.array_equal(r0, SIG.signal(np, CFG, "intake", s, s1)), "lambda = 0 must equal intake"
        alive = s["agent_alive"] > 0
        basal_paid = np.minimum(s["agent_energy"], CFG.basal_cost)
        B = np.where(alive, (s1["agent_last_denergy"] + basal_paid).astype(np.float32) / 16.0, 0.0)
        assert np.array_equal(r1, B.astype(np.float32)), "lambda = 1 must equal B"
        wait = alive & (s1["agent_last_action"] == schema.A_WAIT)
        assert np.all(r1[wait] == 0.0)                                       # WAIT scores 0 under B
        n_ok += int((alive & (s1["agent_last_action"] == schema.a_react(CFG)) & (s1["agent_last_ok"] > 0)).sum())
        n_heat += int((alive & (s1["agent_last_action"] == schema.a_heat(CFG)) & (s1["agent_last_ok"] > 0)).sum())
    assert n_ok > 0
    assert n_heat > 0                     # the heat_moved term is exercised (D6-69 review: 18 successful APPLY_HEATs)


def test_reads_only_observation_visible_state():
    import importlib
    OBS = importlib.import_module("crucible6.env.observe")
    keys = set(SIG.PRICED_INTAKE_KEYS["prev"]) | set(SIG.PRICED_INTAKE_KEYS["next"])
    assert keys <= set(OBS.STATE_KEYS_READ)
    s, s1 = _transitions()[5]
    prev = {k: s[k] for k in SIG.PRICED_INTAKE_KEYS["prev"]}
    nxt = {k: s1[k] for k in SIG.PRICED_INTAKE_KEYS["next"]}
    full = SIG.signal(np, CFG, "priced_intake", s, s1, lam=0.3)
    assert np.array_equal(SIG.signal(np, CFG, "priced_intake", prev, nxt, lam=0.3), full)
    src = inspect.getsource(SIG.priced_intake)
    for banned in ("params", "pool", "rx_", "cell_", "hidden"):
        assert banned not in src.split('"""')[2], banned                   # code after the docstring


def test_schedule_is_declared_and_fixed():
    with pytest.raises(ValueError, match="signal_schedule"):
        VecEnv(CFG, "ref", n_worlds=1, mode="priced_intake", pool=_pool())
    with pytest.raises(ValueError, match="applies to mode"):
        VecEnv(CFG, "ref", n_worlds=1, mode="viability", pool=_pool(), signal_schedule={"ramp_steps": 5})
    with pytest.raises(ValueError, match="lambda"):
        SIG.signal(np, CFG, "priced_intake", _transitions()[0][0], _transitions()[0][1])
    E = VecEnv(CFG, "ref", n_worlds=1, mode="priced_intake", pool=_pool(), signal_schedule={"ramp_steps": 0})
    assert E._impl.ramp == 0                                                # R = 0: lambda = 1 from the start
