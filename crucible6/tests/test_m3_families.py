"""M3 pilot world configurations (scripts/m3_families.py, ruling D6-30) and the receiver-side delivery options of the
v3 VecEnv used by the pilots (deliver="ablated", per-step frames).

* the v2-off base generates the IDENTICAL world as the v1-base contract family for the same seed (every v1 param and
  state field), for F1 and F2 at every ladder level;
* the declared spaces: 14 extra v2 action ids and the extra observation entries are kept (no masking);
* seed streams are disjoint;
* jax VecEnv: deliver="ablated" equals the reference backend with a silencing deliver_filter, and per-step frames
  equal the reference deliver_filter with the same per-receiver frames (observations, rewards, info); the world
  state and the sent frames are untouched by either.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import m3_families as MF  # noqa: E402

from crucible6 import gen, schema  # noqa: E402
from crucible6.env import VecEnv  # noqa: E402
from crucible6.env.pool import WorldPool  # noqa: E402


@pytest.mark.parametrize("family", MF.FAMILIES)
@pytest.mark.parametrize("level", MF.LEVELS)
def test_v2off_base_generates_the_same_world_as_the_v1_family(family, level):
    c1, c2 = MF.pilot_cfg(family, level, base="v1"), MF.pilot_cfg(family, level)
    assert c1.m2 is None and c2.m2 == MF.V2_OFF and c1.m3 == c2.m3
    v1_params = {n for n, _, _ in schema.param_fields(c1, 1, 1)}
    v1_state = {n for n, _, _ in schema.state_fields(c1)}
    for seed in MF.train_seeds(family, level, 3):
        p1, p2 = gen.generate(c1, seed), gen.generate(c2, seed)
        s1, s2 = gen.initial_state(c1, p1, seed), gen.initial_state(c2, p2, seed)
        for k in v1_params & set(p1):
            assert np.array_equal(np.asarray(p1[k]), np.asarray(p2[k])), k
        for k in v1_state:
            assert np.array_equal(np.asarray(s1[k]), np.asarray(s2[k])), k


def test_declared_spaces_and_records():
    for f in MF.FAMILIES:
        c1, c2 = MF.pilot_cfg(f, 0, base="v1"), MF.pilot_cfg(f, 0)
        assert schema.n_actions(c2) == schema.n_actions(c1) + 10 + c2.m2.n_marks == schema.n_actions(c1) + 14
        rec = MF.cfg_record(f, 0)
        assert rec["n_actions"] == schema.n_actions(c2)
        assert rec["obs_shapes"]["grid"] == list(schema.obs_shapes(c2)["grid"])
        assert len(rec["config_sha256"]) == 64 and rec["config_json"]["m2"]["bonds"] is False
    assert MF.pilot_cfg("F1_scout_forager", 0).deposit_fraction == 0.35


def test_seed_streams_are_disjoint():
    seen = set()
    for f in MF.FAMILIES:
        for L in MF.LEVELS:
            tr = MF.train_seeds(f, L, 5000)
            va = MF.validation_seeds(f, L, 2000)
            assert all(s < 2 ** 31 for s in tr) and all(s >= 2 ** 31 for s in va)
            for s in tr + va:
                assert s not in seen
                seen.add(s)
    sealed = MF.sealed_seeds("L3-test", "salt", 3000)
    assert not seen & set(sealed)


def _small_pool(cfg, seeds):
    ps, ss = [], []
    for sd in seeds:
        p = gen.generate(cfg, sd)
        ps.append(p)
        ss.append(gen.initial_state(cfg, p, sd))
    return WorldPool(cfg, list(seeds), ps, ss, [{"seed_requested": s, "seed_used": s, "tries": 1, "rejections": []}
                                               for s in seeds])


def test_jax_receiver_side_delivery_equals_reference_filters():
    import dataclasses
    cfg = MF.pilot_cfg("F2_assay_novice", 1)
    cfg = dataclasses.replace(cfg, height=12, width=12, view=7, n_agents=3,
                              m3=dataclasses.replace(cfg.m3, agent_profile=(0, 1, 1)))
    pool = _small_pool(cfg, [11, 12])
    g = np.random.default_rng(0)
    B, A, Bw = 2, cfg.n_agents, schema.utter_bandwidth(cfg)
    perm_frames = g.integers(0, cfg.n_symbols + 1, (40, B, A, A, Bw)).astype(np.int32)   # per tick, per receiver
    ref_ab = VecEnv(cfg, "ref", n_worlds=B, mode="team_intake", pool=pool, order="sequential", horizon=40,
                    deliver="ablated")
    jax_ab = VecEnv(cfg, "jax", n_worlds=B, mode="team_intake", pool=pool, order="sequential", horizon=40,
                    deliver="ablated")
    ref_in = VecEnv(cfg, "ref", n_worlds=B, mode="team_intake", pool=pool, order="sequential", horizon=40)
    tick = {"t": 0}
    ref_fr = VecEnv(cfg, "ref", n_worlds=B, mode="team_intake", pool=pool, order="sequential", horizon=40,
                    deliver_filter=lambda b, sent: perm_frames[tick["t"], b])
    fe = VecEnv(cfg, "jax", n_worlds=B, mode="team_intake", pool=pool, order="sequential", horizon=40).functional()
    import jax
    import jax.numpy as jnp
    step = jax.jit(fe.step)
    es, _ = jax.jit(fe.reset)(jax.random.PRNGKey(0))
    for E in (ref_ab, jax_ab, ref_in, ref_fr):
        E.reset(None)
    n_heard = 0
    for t in range(30):
        acts = g.integers(0, schema.n_actions(cfg), (B, A)).astype(np.int32)
        acts[g.random((B, A)) < 0.4] = schema.A_MOVE
        utt = (g.integers(1, cfg.n_symbols + 1, (B, A, Bw)) * (g.random((B, A, Bw)) < 0.7)).astype(np.int32)
        o_ra, r_ra, d_ra, i_ra = ref_ab.step(acts, utt)
        o_ja, r_ja, d_ja, i_ja = jax_ab.step(acts, utt)
        o_ri, r_ri, d_ri, i_ri = ref_in.step(acts, utt)
        tick["t"] = t
        o_rf, *_ = ref_fr.step(acts, utt)
        es, o_jf, r_jf, d_jf, i_jf = step(es, jnp.asarray(acts), jnp.asarray(utt), jnp.asarray(perm_frames[t]))
        for k in ("grid", "vec"):
            np.testing.assert_allclose(o_ja[k], o_ra[k], rtol=0, atol=1e-6)
            np.testing.assert_allclose(np.asarray(o_jf[k]), o_rf[k], rtol=0, atol=1e-6)
        np.testing.assert_allclose(r_ja, r_ri, rtol=0, atol=1e-6)            # delivery never changes the world
        np.testing.assert_allclose(np.asarray(r_jf), r_ri, rtol=0, atol=1e-6)
        assert np.array_equal(np.asarray(i_jf["sent"]), i_ri["sent"]) and np.array_equal(i_ja["reach"], i_ri["reach"])
        n_heard += int(i_ri["heard_count"].sum())
    assert n_heard > 0


def test_l1i_is_gen_m3levels_and_its_streams_are_disjoint():
    from crucible6.gen import m3levels
    assert MF.norm_level("l1i") == "L1i" and MF.norm_level(2) == 2
    assert MF.pilot_cfg("F2_assay_novice", "L1i").to_json() == m3levels.l1i_cfg().to_json()
    assert MF.cfg_record("F2_assay_novice", "L1i")["config_sha256"] == m3levels.config_record()["config_sha256"]
    tr, va = MF.train_seeds("F2_assay_novice", "L1i", 5000), MF.validation_seeds("F2_assay_novice", "L1i", 500)
    assert tr == m3levels.train_seeds(5000) and va == m3levels.validation_seeds(500)
    others = set()
    for f in MF.FAMILIES:
        for L in MF.LEVELS:
            others |= set(MF.train_seeds(f, L, 5000)) | set(MF.validation_seeds(f, L, 500))
    assert not (set(tr) | set(va)) & others
    with pytest.raises(ValueError):
        MF.pilot_cfg("F1_scout_forager", "L1i")
