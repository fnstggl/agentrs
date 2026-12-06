"""jaxb.observe_v3 under ruling M15 (D6-28) and the schema layout (EL-V3-1), owned by workstream M.

* the layout is schema.obs_grid_channels / obs_vec_fields (single source); shapes == schema.obs_shapes;
* emit mode: delivery (range, line of sight, receiver profile) applies to agent_signal frames; signal_{s} shows only
  delivered frames at the sender's sensed cell (never the observer's own), unsensed delivered senders go to
  heard_{q}_0_{s} (hear_far on), the own frame to own_utter_0_{s}; no msg_* channels (checked against
  ref.step3.delivery on played states);
* hear_far is schema.obs_hear_far ("auto", "on", "off", True, False);
* parallel mode: signal_{s} is all zero whatever agent_signal holds.
(Kept apart from test_jaxb_obs_v3.py, which workstream EL edits for the env.observe v3 integration.)
"""
from __future__ import annotations

import dataclasses
import importlib
import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from crucible6 import jaxb, schema  # noqa: E402
from crucible6.config import M2Config  # noqa: E402
from crucible6.jaxb import m3spec, observe_v3, worlds  # noqa: E402
from crucible6.schema import DIRS  # noqa: E402

env_observe = importlib.import_module("crucible6.env.observe")  # noqa: E402
SP = m3spec.SensorProfile


def _cfg(**m3kw):
    return m3spec.make_cfg(m2=M2Config(), m3=m3spec.M3Config(**m3kw), height=16, width=16, n_agents=8)


def _played(cfg, n_worlds, ticks, seed, emit_frac=0.0):
    """Worlds after random v3 play; with emit_frac > 0 that fraction of actions are EMIT(s)."""
    out = []
    e0 = schema.a_emit(cfg, 0)
    for w in range(n_worlds):
        p, s = worlds.stress_world_v3(cfg, seed + w)
        pj, sj = jaxb.to_jax(cfg, p), jaxb.to_jax(cfg, s)
        g = np.random.default_rng([seed, w])
        acts, utt = worlds.stress_actions_v3(cfg, g, ticks)
        if emit_frac:
            emit = g.random(acts.shape) < emit_frac
            acts = np.where(emit, e0 + g.integers(0, cfg.n_symbols, acts.shape), acts).astype(np.int32)
        for t in range(ticks):
            sj, _ = jaxb.step(cfg, pj, sj, acts[t], None if utt is None else utt[t])
        out.append((p, jaxb.to_numpy(cfg, sj)))
    return out


def _obs(cfg, played):
    P = jaxb.stack([jaxb.to_jax(cfg, p) for p, _ in played])
    S = jaxb.stack([jaxb.to_jax(cfg, s) for _, s in played])
    return observe_v3.observe_batch(cfg, P, S)


def test_layout_is_schema():
    for cfg in (_cfg(comm_range=-1, profiles=(SP(), SP(radius=1))), _cfg(channel="emit", bandwidth=1, comm_range=-1)):
        out = _obs(cfg, _played(cfg, 1, 3, 40))
        shp = schema.obs_shapes(cfg)
        assert out["grid"].shape[2:] == shp["grid"] and out["vec"].shape[2:] == shp["vec"]
        lay = observe_v3.obs_layout(cfg)
        assert lay == {"grid": schema.obs_grid_channels(cfg), "vec": schema.obs_vec_fields(cfg)}


@pytest.mark.parametrize("rng_, setting, want", [(3, "on", True), (-1, "off", False), (3, "auto", False),
                                                 (-1, "auto", True), (3, True, True), (-1, False, False)])
def test_hear_far_setting_is_schema(rng_, setting, want):
    """M14 erratum / M3Config.hear_far: "auto", "on", "off", True, False exactly as schema.obs_hear_far."""
    cfg = _cfg(comm_range=rng_, hear_far=setting)
    assert observe_v3.hear_far(cfg) is want and schema.obs_hear_far(cfg) is want
    out = _obs(cfg, _played(cfg, 1, 2, 41))
    n_heard = sum(n.startswith("heard_") for n in schema.obs_vec_fields(cfg))
    assert (n_heard > 0) is want
    assert out["vec"].shape[-1] == len(schema.obs_vec_fields(cfg))


def test_hear_far_on_with_short_range_counts_unsensed_senders():
    """hear_far="on" with comm_range 3 and radius-1 bodies: a delivered sender at Chebyshev distance 2..3 is not
    sensed (beyond r_p, M14) and must be counted in heard_far."""
    ref3 = pytest.importorskip("crucible6.ref.step3")
    m3kw = dict(comm_range=3, hear_far="on", profiles=(SP(radius=1),))
    cfg = _cfg(**m3kw)
    played = _played(cfg, 4, 10, 42)
    out = _obs(cfg, played)
    vi = {n: k for k, n in enumerate(schema.obs_vec_fields(cfg))}
    Bo, Sy = schema.obs_bandwidth(cfg), cfg.n_symbols
    n_far = 0
    for b, (p, s) in enumerate(played):
        vec = np.asarray(out["vec"])[b]
        dmat = ref3.delivery(cfg, p, s)
        for j in range(8):
            d = int(s["agent_dir"][j])
            fwd, rgt = np.array(DIRS[d]), np.array(DIRS[(d + 1) % 4])
            want = np.zeros((4, Bo * Sy))
            for i in np.flatnonzero(dmat[:, j]):
                disp = s["agent_pos"][i].astype(int) - s["agent_pos"][j].astype(int)
                if np.abs(disp).max() <= 1:
                    continue
                oh = np.zeros(Bo * Sy)
                for bb in range(Bo):
                    if s["agent_utter"][i, bb] > 0:
                        oh[bb * Sy + s["agent_utter"][i, bb] - 1] = 1
                ah, rt = int(disp @ fwd), int(disp @ rgt)
                want[(0 if ah > 0 else 2) if abs(ah) >= abs(rt) else (1 if rt > 0 else 3)] += oh
                n_far += 1
            got = np.asarray([[vec[j, vi[f"heard_{q}_{bb}_{sy}"]] for bb in range(Bo) for sy in range(Sy)]
                              for q in schema.OBS_QUADRANTS])
            assert np.allclose(got, np.minimum(want / 3.0, 1.0)), (b, j)
    assert n_far > 0


def test_parallel_mode_signal_channels_are_zero():
    """M15: in parallel mode signal_{s} is all zero, even for a (contract-impossible) state with agent_signal > 0."""
    cfg = _cfg(comm_range=-1)
    played = _played(cfg, 2, 4, 43)
    forced = [(p, dict(s, agent_signal=np.full_like(s["agent_signal"], 2))) for p, s in played]
    out = _obs(cfg, forced)
    gi = {n: k for k, n in enumerate(schema.obs_grid_channels(cfg))}
    sig = np.asarray(out["grid"])[..., [gi[f"signal_{q}"] for q in range(cfg.n_symbols)]]
    assert not sig.any()


def test_emit_mode_signals_follow_delivery_m15():
    """Ruling M15: in emit mode delivery (range, line of sight, receiver profile) applies to agent_signal frames:
    signal_{s} shows only delivered frames at the sender's sensed cell (never the observer's own), unsensed delivered
    senders go to heard_{q}_0_{s} (hear_far on), the own last frame is own_utter_0_{s}; no msg_* channels."""
    ref3 = pytest.importorskip("crucible6.ref.step3")
    from crucible6 import schema as sch
    m3 = m3spec.M3Config(channel="emit", bandwidth=1, comm_range=-1,
                         profiles=(SP(), SP(radius=1), SP(radius=2, messages=False)))
    cfg = m3spec.make_cfg(m2=M2Config(), m3=m3, height=16, width=16, n_agents=8)
    assert sch.obs_bandwidth(cfg) == 1 and sch.obs_hear_far(cfg)
    assert not any(n.startswith("msg_") for n in sch.obs_grid_channels(cfg))
    e0 = sch.a_emit(cfg, 0)
    played = []
    for w in range(4):                                       # emit-heavy play: ~40% of actions are EMIT(s)
        p, s = worlds.stress_world_v3(cfg, 60 + w)
        pj, sj = jaxb.to_jax(cfg, p), jaxb.to_jax(cfg, s)
        g = np.random.default_rng([60, w])
        acts, _ = worlds.stress_actions_v3(cfg, g, 12)
        emit = g.random(acts.shape) < 0.4
        acts = np.where(emit, e0 + g.integers(0, cfg.n_symbols, acts.shape), acts).astype(np.int32)
        for t in range(12):
            sj, _ = jaxb.step(cfg, pj, sj, acts[t])
        played.append((p, jaxb.to_numpy(cfg, sj)))
    P = jaxb.stack([jaxb.to_jax(cfg, p) for p, _ in played])
    S_ = jaxb.stack([jaxb.to_jax(cfg, s) for _, s in played])
    out = observe_v3.observe_batch(cfg, P, S_)
    lay = observe_v3.obs_layout(cfg)
    gi = {n: k for k, n in enumerate(lay["grid"])}
    vi = {n: k for k, n in enumerate(lay["vec"])}
    Sy, V = cfg.n_symbols, cfg.view
    sig_idx = [gi[f"signal_{q}"] for q in range(Sy)]
    own_idx = [vi[f"own_utter_0_{q}"] for q in range(Sy)]
    far_idx = [[vi[f"heard_{qq}_0_{q}"] for q in range(Sy)] for qq in ("ahead", "right", "behind", "left")]
    n_grid, n_far, n_own = 0, 0, 0
    for b, (p, s) in enumerate(played):
        grid, vec = np.asarray(out["grid"])[b], np.asarray(out["vec"])[b]
        dmat = ref3.delivery(cfg, p, s)                                   # [sender, receiver], emit frames
        y, x = env_observe.window_coords(np, cfg, s["agent_pos"], s["agent_dir"])
        for j in range(8):
            prof = int(p["agent_profile"][j])
            r = cfg.view // 2 if m3.profiles[prof].radius is None else m3.profiles[prof].radius
            ii = np.abs(np.arange(V) - V // 2)
            unseen = np.maximum(ii[:, None], ii[None, :]) > r
            want_sig, want_far = np.zeros((V, V, Sy)), np.zeros((4, Sy))
            d = int(s["agent_dir"][j])
            fwd, rgt = np.array(DIRS[d]), np.array(DIRS[(d + 1) % 4])
            for i in np.flatnonzero(dmat[:, j]):
                oh = np.zeros(Sy)
                oh[int(s["agent_signal"][i]) - 1] = 1
                disp = s["agent_pos"][i].astype(int) - s["agent_pos"][j].astype(int)
                if np.abs(disp).max() <= r:
                    hit = (y[j] == s["agent_pos"][i, 0]) & (x[j] == s["agent_pos"][i, 1]) & ~unseen
                    assert hit.sum() == 1
                    want_sig[hit] = np.maximum(want_sig[hit], oh)
                    n_grid += 1
                else:
                    ah, rt = int(disp @ fwd), int(disp @ rgt)
                    want_far[(0 if ah > 0 else 2) if abs(ah) >= abs(rt) else (1 if rt > 0 else 3)] += oh
                    n_far += 1
            assert np.array_equal(grid[j][..., sig_idx], want_sig), (b, j)             # never the own frame
            assert np.allclose(vec[j][np.asarray(far_idx)], np.minimum(want_far / 3.0, 1.0)), (b, j)
            own = np.zeros(Sy)
            if s["agent_signal"][j] > 0:
                own[int(s["agent_signal"][j]) - 1] = 1
                n_own += 1
            assert np.array_equal(vec[j][own_idx], own), (b, j)
    assert n_grid > 0 and n_far > 0 and n_own > 0, (n_grid, n_far, n_own)
