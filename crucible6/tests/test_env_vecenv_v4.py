"""VecEnv on v4 worlds (contract v4 3): the reference path steps through ref.step (step4.step_v4: MEASURE, INSCRIBE,
READ, VERIFY), observations carry the v4 layout (env.observe v4), and the jax backend (jaxb v4 + the same reference
observation traced with jnp) equals the reference backend through MEASURE / INSCRIBE / READ-heavy play."""
import numpy as np
import pytest

from crucible6 import gen, schema
from crucible6.config import M2Config, M3Config, M4Config, SensorProfile, WorldConfig
from crucible6.env import VecEnv
from crucible6.env.pool import WorldPool

CFG = WorldConfig(height=12, width=12, n_agents=4, m2=M2Config(),
                  m3=M3Config(profiles=(SensorProfile(), SensorProfile(radius=2, marks=False)), agent_profile=(0, 1, 0, 1)),
                  m4=M4Config(record_len=4))


def _pool(cfg, seeds):
    ps, ss = [], []
    for sd in seeds:
        p = gen.generate(cfg, sd)
        ps.append(p)
        s = gen.initial_state(cfg, p, sd)
        s["agent_carry"][:] = np.minimum(s["agent_carry"] + 1, cfg.carry_cap)
        ss.append(s)
    return WorldPool(cfg, list(seeds), ps, ss, [{"seed_requested": s, "seed_used": s, "tries": 1, "rejections": []}
                                               for s in seeds])


def _actions(cfg, g, B):
    A, Q = cfg.n_agents, schema.n_quantities(cfg)
    a = g.integers(0, schema.n_actions(cfg), (B, A)).astype(np.int32)
    u = g.random((B, A))
    a[u < 0.25] = schema.A_MOVE
    meas = (u >= 0.25) & (u < 0.45)
    a[meas] = schema.a_measure(cfg, 0) + g.integers(0, Q, int(meas.sum()))
    a[(u >= 0.45) & (u < 0.55)] = schema.a_inscribe(cfg)
    a[(u >= 0.55) & (u < 0.65)] = schema.a_read(cfg)
    Bw = schema.utter_bandwidth(cfg)
    utter = (g.integers(1, cfg.n_symbols + 1, (B, A, Bw)) * (g.random((B, A, Bw)) < .6)).astype(np.int32)
    return a, utter


def test_ref_vecenv_steps_v4_worlds_with_v4_observations():
    pool = _pool(CFG, [21, 22])
    E = VecEnv(CFG, "ref", n_worlds=2, mode="team_intake", pool=pool, order="sequential", horizon=30)
    obs = E.reset(None)
    sh = schema.obs_shapes(CFG)
    assert obs["grid"].shape == (2, 4) + tuple(sh["grid"]) and obs["vec"].shape == (2, 4) + tuple(sh["vec"])
    g = np.random.default_rng(0)
    Vf = {n: i for i, n in enumerate(schema.obs_vec_fields(CFG))}
    n_read = 0
    for t in range(25):
        a, u = _actions(CFG, g, 2)
        obs, r, done, info = E.step(a, u)
        n_read += int((obs["vec"][..., Vf["reading_q_0"]] == 0).sum())       # a reading is shown
    assert n_read > 0


def test_jax_backend_equals_reference_on_v4():
    pytest.importorskip("jax")
    pool = _pool(CFG, [31, 32, 33])
    Er = VecEnv(CFG, "ref", n_worlds=2, mode="team_intake", pool=pool, order="sequential", horizon=12)
    Ej = VecEnv(CFG, "jax", n_worlds=2, mode="team_intake", pool=pool, order="sequential", horizon=12)

    def same(a, b):
        for k in ("grid", "vec"):
            assert a[k].shape == b[k].shape
            assert np.array_equal(a[k] != 0, b[k] != 0) and np.abs(a[k] - b[k]).max() <= 1e-6, k

    same(Er.reset(None), Ej.reset(None))
    g = np.random.default_rng(1)
    G = {n: i for i, n in enumerate(schema.obs_grid_channels(CFG))}
    n_rec = 0
    for t in range(30):
        a, u = _actions(CFG, g, 2)
        orr, rr, dr, ir = Er.step(a, u)
        oj, rj, dj, ij = Ej.step(a, u)
        same(orr, oj)
        np.testing.assert_allclose(rj, rr, rtol=0, atol=1e-6)
        assert np.array_equal(dj, dr)
        for k in ir:
            np.testing.assert_allclose(np.asarray(ij[k], np.float64), np.asarray(ir[k], np.float64), rtol=0, atol=1e-5,
                                       err_msg=f"{k} at step {t}")
        n_rec += int(orr["grid"][..., G["record"]].sum())
    assert n_rec > 0
