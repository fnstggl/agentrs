"""C9 (contract v3): the reference observation env.observe v3 (numpy, workstream EL) equals jaxb.observe_v3
(workstream M) on the same states: same support (the same entries are non-zero) and |diff| <= 1e-6 everywhere.

States: worlds from gen (drawn chemistry, drawn profile masks), played with ref.step3.step_v3 under random actions and
utterances, snapshots at several ticks, plus a perturbed copy of each final state (directions, utterances, deaths,
received gifts, heat). Configurations: sensor profiles (radius, switched-off groups, species tuples), the v2 base with
bonds / excitation / marks switched off, M14 with hear_far on and off, unlimited range with and without line of sight,
assay + compass bodies, drawn species masks, no profile id, bandwidth 1 and 4.

Known disagreements, marked xfail(strict=True) so they flip when the fix merges:
* emit mode: ruling M15 (D6-28) adopts env.observe's reading (the emit observation applies delivery; the own frame
  only in own_utter_0_s; B_obs = 1); jaxb still shows every emitted signal in view and has no own_utter field.
* hear_far given as the strings "on" / "off": schema.obs_hear_far is the single rule ("auto" / "on" / "off" / True /
  False; lead ruling 2026-12-06) and env.observe follows it; jaxb's observe_v3.hear_far still tests only True / False,
  so the strings fall through to "auto" until WS-M switches it to schema.obs_hear_far.
"""
import os

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from crucible6 import gen, jaxb, schema  # noqa: E402
from crucible6.config import M2Config, M3Config, SensorProfile as SP, WorldConfig  # noqa: E402
from crucible6.env.observe import grid_channels, observe, vec_fields  # noqa: E402
from crucible6.env.public import public_params, sensing_v3  # noqa: E402
from crucible6.jaxb import observe_v3  # noqa: E402
from crucible6.ref import step3  # noqa: E402

TOL = 1e-6
SNAP = (6, 14, 22)

_P4 = (SP(), SP(radius=1, heat=False, agents=False, messages=False), SP(radius=2, species_visible=(0, 2), compass=True),
       SP(assay=True, compass=True))


def _cfg(n_agents=8, m2=None, **m3):
    return WorldConfig(height=14, width=14, n_agents=n_agents, m2=m2, m3=M3Config(**m3))


CASES = {
    "profiles": _cfg(profiles=_P4, agent_profile=(0, 1, 2, 3, 0, 1, 2, 3)),
    "profiles_v2_groups_off": _cfg(m2=M2Config(), bandwidth=3,
                                   profiles=(SP(), SP(radius=2, bonds=False, excitation=False, marks=False),
                                             SP(heat=False, agents=False, assay=True)),
                                   agent_profile=(0, 1, 2, 0, 1, 2, 0, 1)),
    "m14_hear_far_on": _cfg(comm_range=5, hear_far=True, profiles=(SP(), SP(radius=1)),
                            agent_profile=(0, 1) * 4),
    "m14_hear_far_off": _cfg(comm_range=5, hear_far=False, profiles=(SP(), SP(radius=1)),
                             agent_profile=(0, 1) * 4),
    "m14_auto_radius": _cfg(comm_range=4, profiles=(SP(radius=1), SP(radius=2)), agent_profile=(0, 1) * 4),
    "unlimited_los": _cfg(comm_range=-1, profiles=(SP(), SP(radius=2)), agent_profile=(1, 0) * 4),
    "unlimited_no_los_b1": _cfg(comm_range=-1, line_of_sight=False, bandwidth=1),
    "assay_compass_b4": _cfg(bandwidth=4, profiles=(SP(assay=True, compass=True), SP(radius=1, assay=True)),
                             agent_profile=(0, 0, 1, 1, 0, 0, 1, 1)),
    "drawn_masks": _cfg(profile_species_frac=0.5, profiles=(SP(species_visible="draw"),
                                                            SP(radius=2, species_visible="draw", assay=True)),
                        agent_profile=(0, 1) * 4),
    "no_profile_id": _cfg(obs_profile_id=False, profiles=(SP(), SP(radius=1, compass=True)), agent_profile=(1, 0) * 4),
}
XFAIL = {
    "emit_control": (WorldConfig(height=14, width=14, n_agents=8, m3=M3Config.emit_control()),
                     "M15 pending in jaxb"),
    "emit_range3": (WorldConfig(height=14, width=14, n_agents=8, m3=M3Config.emit_control(comm_range=3)),
                    "M15 pending in jaxb"),
    "hear_far_string_on": (_cfg(comm_range=3, hear_far="on", profiles=(SP(), SP(radius=1)), agent_profile=(0, 1) * 4),
                           "jaxb hear_far strings pending (M)"),
    "hear_far_string_off": (_cfg(comm_range=-1, hear_far="off"),
                            "jaxb hear_far strings pending (M)"),
}


def _perturb(cfg, s, g):
    """Same world, other agent-side state: directions, utterances / signals, a few deaths, received gifts, heat."""
    s = {k: np.array(v, copy=True) for k, v in s.items()}
    A = cfg.n_agents
    s["agent_dir"][:] = g.integers(0, 4, A)
    if s["agent_utter"].shape[1]:
        s["agent_utter"][:] = g.integers(1, cfg.n_symbols + 1, s["agent_utter"].shape) * (g.random(s["agent_utter"].shape) < .6)
    if cfg.m3.channel == "emit":           # parallel mode: EMIT ids fail (L12), agent_signal stays 0 in reachable states
        s["agent_signal"][:] = g.integers(0, cfg.n_symbols + 1, A)
    s["agent_alive"][:] = s["agent_alive"] * (g.random(A) < 0.85)
    s["agent_recv_energy"][:] = g.integers(0, 60, A)
    s["agent_recv_units"][:] = g.integers(0, 7, A)
    s["agent_last_action"][:] = g.integers(0, schema.n_actions(cfg), A)
    s["cell_heat"][:] = g.integers(0, 3000, s["cell_heat"].shape)
    return s


def _states(cfg, seeds=(21, 22)):
    """[(params, state)]: played snapshots plus a perturbed copy of each world's last state."""
    m3 = cfg.m3
    g = np.random.default_rng(7)
    Bp = schema.utter_bandwidth(cfg)
    out = []
    for seed in seeds:
        p = gen.generate(cfg, seed)
        s = gen.initial_state(cfg, p, seed)
        s["agent_carry"][:] = np.minimum(s["agent_carry"] + 1, cfg.carry_cap)
        free = np.argwhere(s["cell_terrain"] != schema.TERRAIN_ROCK)
        for r in range(p["rx_reactants"].shape[0]):          # reactant sets (and catalyst) on a few cells: assay > 0
            for y, x in free[g.choice(len(free), 6, replace=False)]:
                s["cell_matter"][y, x] = np.maximum(s["cell_matter"][y, x], p["rx_reactants"][r])
                if p["rx_catalyst"][r] >= 0:
                    s["cell_matter"][y, x, p["rx_catalyst"][r]] = max(1, s["cell_matter"][y, x, p["rx_catalyst"][r]])
        for t in range(1, max(SNAP) + 1):
            acts = g.integers(0, schema.n_actions(cfg), cfg.n_agents).astype(np.int32)
            acts[g.random(cfg.n_agents) < 0.35] = schema.A_MOVE
            if m3.channel == "emit":
                acts[g.random(cfg.n_agents) < 0.5] = schema.a_emit(cfg, 0) + g.integers(0, cfg.n_symbols)
                utter = None
            else:
                acts[g.random(cfg.n_agents) < 0.1] = schema.a_transfer_e(cfg)
                utter = (g.integers(1, cfg.n_symbols + 1, (cfg.n_agents, Bp)) * (g.random((cfg.n_agents, Bp)) < .5)).astype(np.int32)
            s, _ = step3.step_v3(cfg, p, s, acts, utter)
            if t in SNAP:
                out.append((p, s))
        out.append((p, _perturb(cfg, s, g)))
    return out


def _compare(cfg):
    pairs = _states(cfg)
    rmax = max(p["rx_reactants"].shape[0] for p, _ in pairs)
    smax = max(p["src_y"].shape[0] for p, _ in pairs)
    P = jaxb.stack([jaxb.to_jax(cfg, p, rmax, smax) for p, _ in pairs])
    S = jaxb.stack([jaxb.to_jax(cfg, s) for _, s in pairs])
    jx = observe_v3.observe_batch(cfg, P, S)
    jg, jv = np.asarray(jx["grid"]), np.asarray(jx["vec"])
    names = {"grid": grid_channels(cfg), "vec": vec_fields(cfg)}
    seen = {"msg": 0, "heard": 0, "unseen": 0, "assay": 0}
    for b, (p, s) in enumerate(pairs):
        ref = observe(np, cfg, public_params(p), s, sensing=sensing_v3(cfg, p, s))
        for key, j in (("grid", jg[b]), ("vec", jv[b])):
            r = ref[key]
            assert r.shape == j.shape, f"{key} shape: env.observe {r.shape} vs jaxb {j.shape}"
            diff = np.abs(r.astype(np.float64) - j.astype(np.float64))
            supp = (r != 0) != (j != 0)
            bad = (diff > TOL) | supp
            if bad.any():
                idx = tuple(int(i) for i in np.argwhere(bad)[0])
                raise AssertionError(
                    f"world {b} tick {int(s['tick'])} {key}{idx} ({names[key][idx[-1]]}): env.observe {r[idx]!r} "
                    f"vs jaxb {j[idx]!r}; {int(bad.sum())} entries differ")
        G = names["grid"]
        seen["unseen"] += int(ref["grid"][..., G.index("unseen")].sum())
        seen["assay"] += int((ref["grid"][..., G.index("assay")] > 0).sum())
        seen["msg"] += int(sum((ref["grid"][..., i] > 0).sum() for i, n in enumerate(G) if n.startswith("msg_")))
        seen["heard"] += int(sum((ref["vec"][..., i] > 0).sum() for i, n in enumerate(names["vec"])
                                 if n.startswith("heard_")))
    return seen


@pytest.mark.parametrize("name", list(CASES))
def test_c9_env_observe_v3_equals_jaxb_observe_v3(name):
    cfg = CASES[name]
    seen = _compare(cfg)
    assert seen["msg"] > 0                                   # messages are placed in the grid in every case
    if any(pr.radius is not None for pr in cfg.m3.profiles):
        assert seen["unseen"] > 0
    if any(pr.assay for pr in cfg.m3.profiles):
        assert seen["assay"] > 0
    if schema.obs_hear_far(cfg) and name != "unlimited_no_los_b1":
        assert seen["heard"] > 0                             # M14 / far senders exercised


@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.xfail(strict=True, reason=r)) for n, (_, r) in
                                  XFAIL.items()])
def test_c9_known_disagreements(name):
    _compare(XFAIL[name][0])
