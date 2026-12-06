"""Reference env.observe v4 (INTERFACE_CONTRACTS_v4 3.6; readings R15-R18 in docs/status/EL.json), written from the
contract text independently of jaxb's observe_v4:

* layout = schema.obs_shapes / obs_grid_channels / obs_vec_fields; the v3 grid part is unchanged;
* grid `record`: 1 where the window cell is in bounds, inside the profile's sensed radius, holds a non-blank record,
  and the body's profile has `marks` (else 0);
* vec `reading_q_{0..Q+1}`: one-hot of the stored agent_reading[:, 0] (q + 1; 0 = none, so reading_q_0 = 1 when no
  reading); `reading_neg` = value < 0; `reading_bit_b` = bit b (weight 2^b) of min(|value|, 2^24 - 1);
  `read_{l}_{s}` = 1 iff agent_read[:, l] == s + 1 (0 = blank: all zero);
* numpy == jax (jit).
"""
import dataclasses

import numpy as np
import pytest

from crucible6 import gen, schema
from crucible6.config import M2Config, M3Config, M4Config, SensorProfile, WorldConfig
from crucible6.env.observe import observe, window_coords
from crucible6.env.public import public_params, sensing_v3

PROFILES = (SensorProfile(), SensorProfile(radius=1, marks=False), SensorProfile(radius=2))


def _cfg(**m4):
    return WorldConfig(height=12, width=12, n_agents=6, m2=M2Config(),
                       m3=M3Config(profiles=PROFILES, agent_profile=(0, 1, 2, 0, 1, 2)), m4=M4Config(**m4))


def _world(cfg, seed, g):
    p = gen.generate(cfg, seed)
    s = {k: np.array(v, copy=True) for k, v in gen.initial_state(cfg, p, seed).items()}
    A, L, S, Q = cfg.n_agents, schema.record_len(cfg), cfg.n_symbols, schema.n_quantities(cfg)
    s["agent_dir"][:] = g.integers(0, 4, A)
    has = s["cell_matter"].sum(-1) > 0
    rec = g.integers(0, S + 1, s["cell_record"].shape) * (g.random(s["cell_record"].shape) < 0.5)
    rec[g.random(has.shape) < 0.4] = 0                                     # some blank records on matter cells
    s["cell_record"][:] = np.where(has[..., None], rec, 0)
    q1 = g.integers(0, Q + 2, A)
    val = np.array([0, 5, -7, 2 ** 24 + 99, -(2 ** 30), 123456][:A], np.int64)
    s["agent_reading"][:] = np.stack([q1, val], 1)
    s["agent_read"][:] = g.integers(0, S + 1, (A, L)) * (g.random((A, L)) < 0.6)
    return p, s


def _obs(xp, cfg, p, s):
    return observe(xp, cfg, public_params(p), s, sensing=sensing_v3(cfg, p, s))


def test_layout_and_v3_part_unchanged():
    cfg = _cfg()
    g = np.random.default_rng(0)
    p, s = _world(cfg, 3, g)
    o = _obs(np, cfg, p, s)
    sh = schema.obs_shapes(cfg)
    assert o["grid"].shape == (cfg.n_agents,) + tuple(sh["grid"]) and o["vec"].shape == (cfg.n_agents,) + tuple(sh["vec"])
    assert schema.obs_grid_channels(cfg)[-1] == "record"
    cfg3 = dataclasses.replace(cfg, m4=None)                                # same world without the v4 layer
    s3 = {k: v for k, v in s.items() if k in {n for n, _, _ in schema.state_fields(cfg3)}}
    s3["agent_last_action"] = np.minimum(s3["agent_last_action"], schema.n_actions(cfg3) - 1)
    o3 = observe(np, cfg3, public_params(p), s3, sensing=sensing_v3(cfg3, p, s3))
    assert np.array_equal(o["grid"][..., :-1], o3["grid"])


def test_record_channel():
    cfg = _cfg()
    g = np.random.default_rng(1)
    G = {n: i for i, n in enumerate(schema.obs_grid_channels(cfg))}
    V, c = cfg.view, cfg.view // 2
    seen = {"on": 0, "off_radius": 0, "off_marks": 0}
    for seed in (5, 6, 7):
        p, s = _world(cfg, seed, g)
        o = _obs(np, cfg, p, s)
        y, x = window_coords(np, cfg, s["agent_pos"], s["agent_dir"])
        prof = np.asarray(p["agent_profile"])
        for a in range(cfg.n_agents):
            pr = PROFILES[prof[a]]
            r = c if pr.radius is None else min(pr.radius, c)
            for i in range(V):
                for j in range(V):
                    yy, xx = int(y[a, i, j]), int(x[a, i, j])
                    inb = 0 <= yy < cfg.height and 0 <= xx < cfg.width
                    nb = inb and bool((s["cell_record"][yy, xx] > 0).any())
                    sensed = max(abs(i - c), abs(j - c)) <= r
                    want = float(nb and sensed and pr.marks)
                    assert o["grid"][a, i, j, G["record"]] == want, (seed, a, i, j)
                    if nb:
                        seen["on" if want else ("off_marks" if sensed else "off_radius")] += 1
    assert all(v > 0 for v in seen.values()), seen


def test_reading_and_read_fields():
    cfg = _cfg()
    g = np.random.default_rng(2)
    Vf = {n: i for i, n in enumerate(schema.obs_vec_fields(cfg))}
    Q, L, S = schema.n_quantities(cfg), schema.record_len(cfg), cfg.n_symbols
    p, s = _world(cfg, 9, g)
    o = _obs(np, cfg, p, s)["vec"]
    for a in range(cfg.n_agents):
        q1, val = (int(v) for v in s["agent_reading"][a])
        oh = [o[a, Vf[f"reading_q_{q}"]] for q in range(Q + 2)]
        assert oh == [float(q == q1) for q in range(Q + 2)]
        assert o[a, Vf["reading_neg"]] == float(val < 0)
        mag = sum(int(o[a, Vf[f"reading_bit_{b}"]]) << b for b in range(schema.READING_BITS))
        assert mag == min(abs(val), 2 ** 24 - 1)
        for l_ in range(L):
            got = [o[a, Vf[f"read_{l_}_{s_}"]] for s_ in range(S)]
            want = int(s["agent_read"][a, l_])
            assert got == [float(want == s_ + 1) for s_ in range(S)]
    assert s["agent_reading"][:, 0].min() == 0 or True


def test_numpy_and_jax_agree_on_v4():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    cfg = _cfg()
    g = np.random.default_rng(3)
    p, s = _world(cfg, 11, g)
    sens = sensing_v3(cfg, p, s)
    pp = public_params(p)
    on = observe(np, cfg, pp, s, sensing=sens)
    f = jax.jit(lambda st, se: observe(jnp, cfg, {k: jnp.asarray(v) for k, v in pp.items()}, st, sensing=se))
    oj = f({k: jnp.asarray(v) for k, v in s.items()}, {k: (None if v is None else jnp.asarray(v)) for k, v in sens.items()})
    for k in ("grid", "vec"):
        np.testing.assert_allclose(np.asarray(oj[k]), on[k], rtol=0, atol=1e-6)
