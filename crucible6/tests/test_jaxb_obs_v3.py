"""jaxb.observe_v3: batched multi-agent v3 observations (contract v3 4.1-4.2), owned by workstream M.

* layout = env.observe's base layout + obs_layout_v3; with the default profile and nobody speaking, the base part is
  exactly env.observe's (numpy) observation;
* profiles: cells beyond the radius are unseen (all channels 0, unseen = 1); switched-off groups and invisible
  species are 0;
* messages: the msg_* channels and heard_far counts equal what ref.step3.delivery (numpy, workstream CD: range,
  line of sight, receiver profile, sender spoke) delivers, on states reached by random v3 play; ruling M14: a heard
  sender in a sensed cell (inside V, within the radius) is in the grid, otherwise in the heard_far summary;
* agent_major is the [A, B, ...] transpose (independent-learner layout).
"""
from __future__ import annotations

import dataclasses
import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from crucible6 import jaxb  # noqa: E402
from crucible6.config import M2Config  # noqa: E402
import importlib  # noqa: E402

env_observe = importlib.import_module("crucible6.env.observe")  # noqa: E402
from crucible6.env.public import cell_solid, public_params  # noqa: E402
from crucible6.jaxb import m3spec, observe_v3, worlds  # noqa: E402
from crucible6.schema import DIRS  # noqa: E402

SP = m3spec.SensorProfile
M3 = m3spec.M3Config(comm_range=-1, profiles=(SP(), SP(radius=1, heat=False, agents=False, messages=False),
                                             SP(compass=True, assay=True)))
CFG = m3spec.make_cfg(m2=M2Config(), m3=M3, height=16, width=16, n_agents=8)


def _played(cfg, n_worlds=3, ticks=12, seed=0):
    """Worlds after a few ticks of random v3 play (utterances, transfers, pushes)."""
    out = []
    for w in range(n_worlds):
        p, s = worlds.stress_world_v3(cfg, seed + w)
        pj, sj = jaxb.to_jax(cfg, p), jaxb.to_jax(cfg, s)
        acts, utt = worlds.stress_actions_v3(cfg, np.random.default_rng([seed, w]), ticks)
        for t in range(ticks):
            sj, _ = jaxb.step(cfg, pj, sj, acts[t], None if utt is None else utt[t])
        out.append((p, jaxb.to_numpy(cfg, sj)))
    return out


def test_layout_and_base_part_equal_env_observe():
    cfg = m3spec.make_cfg(m2=M2Config(), m3=m3spec.M3Config(), height=16, width=16, n_agents=8)
    (p, s), = _played(cfg, n_worlds=1)
    s = dict(s, agent_utter=np.zeros_like(s["agent_utter"]))           # nobody spoke
    P, S = jaxb.stack([jaxb.to_jax(cfg, p)]), jaxb.stack([jaxb.to_jax(cfg, s)])
    out = observe_v3.observe_batch(cfg, P, S)
    base = env_observe.observe(np, cfg, public_params(p), s, solid=cell_solid(np, cfg, p, s))
    lay = observe_v3.obs_layout_v3(cfg)
    C0, D0 = base["grid"].shape[-1], base["vec"].shape[-1]
    assert out["grid"].shape == (1, 8, cfg.view, cfg.view, C0 + len(lay["grid"]))
    assert out["vec"].shape == (1, 8, D0 + len(lay["vec"]))
    # float observations: jax and numpy log2 may differ in the last ulp (observations are not part of world state)
    assert np.allclose(np.asarray(out["grid"])[0, ..., :C0], base["grid"], rtol=0, atol=1e-6)
    assert np.allclose(np.asarray(out["vec"])[0, :, :D0], base["vec"], rtol=0, atol=1e-6)
    assert not np.asarray(out["grid"])[0, ..., C0:C0 + 1].any()                    # default profile: nothing unseen


def test_profiles_mask_and_messages_match_ref_delivery():
    ref3 = pytest.importorskip("crucible6.ref.step3")
    cfg = CFG
    played = _played(cfg, n_worlds=4, ticks=15, seed=10)
    P = jaxb.stack([jaxb.to_jax(cfg, p) for p, _ in played])
    S = jaxb.stack([jaxb.to_jax(cfg, s) for _, s in played])
    out = observe_v3.observe_batch(cfg, P, S)
    am = observe_v3.observe_batch(cfg, P, S, agent_major=True)
    assert np.array_equal(np.swapaxes(np.asarray(am["grid"]), 0, 1), np.asarray(out["grid"]))
    lay = observe_v3.obs_layout_v3(cfg)
    Bw, Sy, V = m3spec.bandwidth(cfg), cfg.n_symbols, cfg.view
    n_delivered = 0
    for b, (p, s) in enumerate(played):
        grid, vec = np.asarray(out["grid"])[b], np.asarray(out["vec"])[b]
        C = grid.shape[-1]
        c_unseen = C - len(lay["grid"])
        msg = grid[..., c_unseen + 1:c_unseen + 1 + Bw * Sy]
        D = vec.shape[-1]
        d_heard = D - len(lay["vec"]) + lay["vec"].index("heard_ahead_0_0")
        heard_far = vec[:, d_heard:d_heard + 4 * Bw * Sy].reshape(8, 4, Bw * Sy)
        dmat = ref3.delivery(cfg, p, s)                                 # [sender, receiver]
        y, x = env_observe.window_coords(np, cfg, s["agent_pos"], s["agent_dir"])
        for j in range(8):
            prof = int(p["agent_profile"][j])
            r = cfg.view // 2 if M3.profiles[prof].radius is None else M3.profiles[prof].radius
            ii = np.abs(np.arange(V) - V // 2)
            unseen = np.maximum(ii[:, None], ii[None, :]) > r
            assert np.array_equal(grid[j, ..., c_unseen] > 0, unseen)
            only_unseen = np.zeros(C)
            only_unseen[c_unseen] = 1.0
            assert (grid[j][unseen] == only_unseen).all(), (b, j)      # every channel 0, unseen = 1
            want_cells, want_far = np.zeros((V, V, Bw * Sy)), np.zeros((4, Bw * Sy))
            d = int(s["agent_dir"][j])
            fwd, rgt = np.array(DIRS[d]), np.array(DIRS[(d + 1) % 4])
            for i in np.flatnonzero(dmat[:, j]):
                n_delivered += 1
                oh = np.zeros(Bw * Sy)
                for bb in range(Bw):
                    if s["agent_utter"][i, bb] > 0:
                        oh[bb * Sy + s["agent_utter"][i, bb] - 1] = 1
                disp = s["agent_pos"][i].astype(int) - s["agent_pos"][j].astype(int)
                if np.abs(disp).max() <= r:                           # a SENSED cell (ruling M14): grid
                    hit = (y[j] == s["agent_pos"][i, 0]) & (x[j] == s["agent_pos"][i, 1]) & ~unseen
                    assert hit.sum() == 1
                    want_cells[hit] = np.maximum(want_cells[hit], oh)
                else:                                                  # not sensed (outside V or unseen): summary
                    ah, rt = int(disp @ fwd), int(disp @ rgt)
                    q = (0 if ah > 0 else 2) if abs(ah) >= abs(rt) else (1 if rt > 0 else 3)
                    want_far[q] += oh
            assert np.array_equal(msg[j], want_cells), (b, j)
            assert np.allclose(heard_far[j], np.minimum(want_far / 3.0, 1.0)), (b, j)
    assert n_delivered > 0


def test_layout_is_schema():
    """EL-V3-1: the observation layout is schema.obs_grid_channels / obs_vec_fields (single source)."""
    for cfg in (CFG, m3spec.make_cfg(m2=M2Config(), m3=m3spec.M3Config(channel="emit", bandwidth=1, comm_range=-1),
                                     height=16, width=16, n_agents=8)):
        (p, s), = _played(cfg, n_worlds=1, ticks=3, seed=40)
        out = observe_v3.observe_batch(cfg, jaxb.stack([jaxb.to_jax(cfg, p)]), jaxb.stack([jaxb.to_jax(cfg, s)]))
        shp = __import__("crucible6.schema", fromlist=["obs_shapes"]).obs_shapes(cfg)
        assert out["grid"].shape[2:] == shp["grid"] and out["vec"].shape[2:] == shp["vec"]
        lay = observe_v3.obs_layout(cfg)
        assert len(lay["grid"]) == shp["grid"][-1] and len(lay["vec"]) == shp["vec"][-1]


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
