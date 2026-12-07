"""Batched observations for v4 worlds (jaxb.observe_v3.observe_batch; INTERFACE_CONTRACTS_v4 3.6), owned by
workstream M.

The numpy reference observation v4 is EL's (env.observe, not yet v4); until it exists these tests pin jaxb's reading
of 3.6 against a direct numpy transcription of the contract text, and check that the v3 part of a v4 observation
is the v3 observation of the same state (only the last-action one-hot is longer). A C9-style comparison against
env.observe v4 follows when EL lands it (V4-11).
"""
from __future__ import annotations

import dataclasses
import importlib
import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from crucible6 import jaxb, schema  # noqa: E402
from crucible6.config import M2Config, M3Config, M4Config, SensorProfile  # noqa: E402
from crucible6.jaxb import m4spec, observe_v3, worlds  # noqa: E402

_obs = importlib.import_module("crucible6.env.observe")

PROFILES = (SensorProfile(), SensorProfile(marks=False), SensorProfile(radius=1), SensorProfile(instruments=False))
CFGS = {
    "parallel": m4spec.make_cfg(m2=M2Config(), m3=M3Config(profiles=PROFILES), m4=M4Config(), height=14, width=14,
                                n_agents=8),
    "emit_noise": m4spec.make_cfg(m2=M2Config(), m3=M3Config(channel="emit", bandwidth=1, profiles=PROFILES),
                                  m4=M4Config(measure_noise=5, record_len=6), height=14, width=14, n_agents=8),
}


def _states(cfg, n_worlds=3, n_ticks=12):
    """End-of-tick states after random v4 actions (MEASURE / INSCRIBE / READ heavy), plus a state with negative
    and large readings written in directly (exercises reading_neg and the bit clamp)."""
    out = []
    for b in range(n_worlds):
        p, s = worlds.stress_world_v4(cfg, 30 + b)
        acts, utt = worlds.stress_actions_v4(cfg, np.random.default_rng([3, b]), n_ticks)
        key = 0x3C6EF372 + b if cfg.m4.measure_noise else None          # throwaway run noise key (C6-ISO-15)
        P, S = jaxb.to_jax(cfg, p, noise_key=key), jaxb.to_jax(cfg, s)
        for t in range(n_ticks):
            S, _ = jaxb.step(cfg, P, S, acts[t], None if utt is None else utt[t])
            out.append((P, S))
    P, S = out[-1]
    A = cfg.n_agents
    rd = np.asarray(S["agent_reading"]).copy()
    rd[:, 0] = np.arange(A) % (schema.n_quantities(cfg) + 2)
    rd[:, 1] = np.array([0, -1, 5, -(1 << 26), (1 << 24) - 1, 1 << 24, 123456, -7][:A])
    out.append((P, dict(S, agent_reading=np.asarray(rd, np.int32))))
    return out


def _numpy_v4(cfg, params, state):
    """Contract v4 3.6 transcribed directly (numpy): (record channel [A, V, V], v4 vec fields [A, D4])."""
    A, V, S, H, W = cfg.n_agents, cfg.view, cfg.n_symbols, cfg.height, cfg.width
    Q, L = schema.n_quantities(cfg), schema.record_len(cfg)
    pos, dirs = np.asarray(state["agent_pos"]), np.asarray(state["agent_dir"])
    y, x = _obs.window_coords(np, cfg, pos, dirs)
    prof = np.asarray(params["agent_profile"])
    rec = np.asarray(state["cell_record"]).any(-1)
    c = V // 2
    grid = np.zeros((A, V, V), np.float32)
    for i in range(A):
        pr = cfg.m3.profiles[int(prof[i])]
        r = c if pr.radius is None else min(int(pr.radius), c)
        for u in range(V):
            for v in range(V):
                yy, xx = int(y[i, u, v]), int(x[i, u, v])
                if pr.marks and max(abs(u - c), abs(v - c)) <= r and 0 <= yy < H and 0 <= xx < W and rec[yy, xx]:
                    grid[i, u, v] = 1.0
    vec = []
    for i in range(A):
        qv, val = (int(z) for z in np.asarray(state["agent_reading"])[i])
        row = [1.0 if qv == j else 0.0 for j in range(Q + 2)] + [1.0 if val < 0 else 0.0]
        mag = min(abs(val), (1 << 24) - 1)
        row += [float((mag >> bit) & 1) for bit in range(24)]
        rd = np.asarray(state["agent_read"])[i]
        row += [1.0 if int(rd[l_]) == s_ + 1 else 0.0 for l_ in range(L) for s_ in range(S)]
        vec.append(row)
    return grid, np.asarray(vec, np.float32)


@pytest.mark.parametrize("name", list(CFGS))
def test_v4_layout_is_schema_and_v4_part_matches_the_contract_text(name):
    cfg = CFGS[name]
    lay = observe_v3.obs_layout(cfg)
    assert lay == {"grid": schema.obs_grid_channels(cfg), "vec": schema.obs_vec_fields(cfg)}
    v4 = observe_v3.obs_layout_v4(cfg)
    Q, L, S = schema.n_quantities(cfg), schema.record_len(cfg), cfg.n_symbols
    assert v4["grid"] == ["record"]
    assert v4["vec"] == ([f"reading_q_{q}" for q in range(Q + 2)] + ["reading_neg"]
                         + [f"reading_bit_{b}" for b in range(24)] + [f"read_{l_}_{s_}" for l_ in range(L)
                                                                     for s_ in range(S)])
    states = _states(cfg)
    P = jaxb.stack([p for p, _ in states])
    S_ = jaxb.stack([jaxb.to_jax(cfg, {k: np.asarray(v) for k, v in s.items()}) for _, s in states])
    out = observe_v3.observe_batch(cfg, P, S_)
    g, v = np.asarray(out["grid"]), np.asarray(out["vec"])
    assert g.shape[-1] == len(lay["grid"]) and v.shape[-1] == len(lay["vec"])
    n4 = len(v4["vec"])
    seen = {"record": 0, "neg": 0, "read": 0, "big": 0}
    for b, (p, s) in enumerate(states):
        pn = jaxb.to_numpy(cfg, p)
        sn = {k: np.asarray(val) for k, val in s.items()}
        grid4, vec4 = _numpy_v4(cfg, pn, sn)
        assert np.array_equal(g[b, ..., -1], grid4), b
        assert np.array_equal(v[b, :, -n4:], vec4), b
        seen["record"] += int(grid4.sum())
        seen["neg"] += int(vec4[:, Q + 2].sum())
        seen["read"] += int(vec4[:, -L * S:].sum())
        seen["big"] += int((np.abs(sn["agent_reading"][:, 1]) >= (1 << 24) - 1).sum())
    assert all(seen.values()), seen


@pytest.mark.parametrize("name", list(CFGS))
def test_v3_part_of_a_v4_observation_is_the_v3_observation(name):
    """Everything before the v4 suffix equals the v3 observation of the same state (the last-action one-hot spans
    the v4 ids, so its v4 columns are compared separately)."""
    cfg = CFGS[name]
    c3 = dataclasses.replace(cfg, m4=None)
    states = _states(cfg, n_worlds=2, n_ticks=6)
    P = jaxb.stack([p for p, _ in states])
    S4 = jaxb.stack([jaxb.to_jax(cfg, {k: np.asarray(v) for k, v in s.items()}) for _, s in states])
    S3 = {k: S4[k] for k, _, _ in schema.state_fields(c3)}
    # v3 observation of the same state: last actions that are v4 ids have no v3 column
    la = np.asarray(S3["agent_last_action"])
    S3 = dict(S3, agent_last_action=np.where(la >= schema.n_actions(c3), -1, la).astype(np.int32))
    o4 = observe_v3.observe_batch(cfg, P, S4)
    o3 = observe_v3.observe_batch(c3, P, S3)
    g4, g3 = np.asarray(o4["grid"]), np.asarray(o3["grid"])
    assert np.array_equal(g4[..., :-1], g3)
    v4, v3 = np.asarray(o4["vec"]), np.asarray(o3["vec"])
    K = cfg.chemistry.n_species
    a0, d3, d4 = 5 + K, schema.n_actions(c3), schema.n_actions(cfg)
    n4 = len(observe_v3.obs_layout_v4(cfg)["vec"])
    assert np.array_equal(v4[..., :a0 + d3], v3[..., :a0 + d3])
    assert np.array_equal(v4[..., a0 + d4:v4.shape[-1] - n4], v3[..., a0 + d3:])
    onehot_v4 = v4[..., a0 + d3:a0 + d4]
    assert np.array_equal(onehot_v4.argmax(-1) + d3, np.where(onehot_v4.any(-1), np.asarray(S4["agent_last_action"]),
                                                               d3))
