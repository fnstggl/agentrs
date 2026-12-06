"""Independent review (workstream R, M1): adversarial ref-vs-jaxb equivalence and conservation.

Two parts:

1. In-domain fuzz (hypothesis): states the M/CD suites do not generate -- agents packed into a 3x3 block with every
   agent doing the same thing in the same tick (all MOVE / GRASP / RELEASE / REACT / EMIT / APPLY_HEAT), carries above
   carry_cap, energies at 0/1/2/cap, hot cells up to 2**29, heavy (solid) cells under and around agents, sources
   every 1-3 ticks on random cells (agent cells and ROCK included), R and S truncated to any prefix (R = 0 and S = 0
   included), activation 0 and very large, start ticks up to 2**40. Every tick: bit-equal state and events, and the
   exact energy/atom balance of contract 3.4.

2. Boundary cases (strict xfail = documented findings of docs/reviews/M1_REVIEW.md): schema-valid states near the
   int32 limits, and non-boolean `agent_alive`, where the backends disagree although contract 3.3 says "for any
   params/state/actions of the schema". If a backend is fixed, the xfail turns into XPASS and fails the run, so the
   marker must be removed together with the fix.
"""
from __future__ import annotations

import dataclasses
import os

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from crucible6 import gen, jaxb, ref, schema  # noqa: E402
from crucible6.config import ChemistryBudget, WorldConfig  # noqa: E402
from crucible6.gen import handmade as hm  # noqa: E402
from crucible6.schema import TERRAIN_ROCK  # noqa: E402

CFG = WorldConfig(height=6, width=7, n_agents=8, n_symbols=3, solid_mass=60, n_sources=3,
                  source_period_range=(1, 3), agent_energy_cap=500, agent_energy_init=200,
                  chemistry=dataclasses.replace(ChemistryBudget(), n_atoms=3, n_species=4, n_reactions=6,
                                                p_catalysed=0.6))
TICKS = 4


def _params(seed: int, r: np.random.Generator) -> dict:
    p = {k: np.array(v, copy=True) for k, v in gen.generate(CFG, seed).items()}
    R, S = p["rx_reactants"].shape[0], p["src_species"].shape[0]
    p["rx_activation"] = np.where(r.random(R) < 0.3, 0, np.where(r.random(R) < 0.2, 2 ** 30,
                                                                 r.integers(0, 200, R))).astype(np.int32)
    p["species_mobility"] = r.choice([0, 1, 2], CFG.chemistry.n_species).astype(np.int32)
    p["sun"] = r.integers(0, 4, (CFG.height, CFG.width)).astype(np.int32)
    p["src_y"] = r.integers(0, CFG.height, S).astype(np.int32)
    p["src_x"] = r.integers(0, CFG.width, S).astype(np.int32)
    p["src_period"] = r.integers(1, 4, S).astype(np.int32)
    p["src_phase"] = r.integers(0, 3, S).astype(np.int32)
    # truncate reactions / sources to a random prefix (R = 0, S = 0 included); padding is then exercised in jaxb
    r_keep, s_keep = int(r.integers(0, R + 1)), int(r.integers(0, S + 1))
    for k in ("rx_reactants", "rx_products", "rx_activation", "rx_catalyst", "rx_delta_e"):
        p[k] = np.ascontiguousarray(p[k][:r_keep])
    for k in ("src_species", "src_y", "src_x", "src_period", "src_phase"):
        p[k] = np.ascontiguousarray(p[k][:s_keep])
    return p


def _state(p: dict, r: np.random.Generator) -> dict:
    s = gen.initial_state(CFG, p, int(r.integers(0, 2 ** 31)))
    H, W, K, A = CFG.height, CFG.width, CFG.chemistry.n_species, CFG.n_agents
    rock = s["cell_terrain"] == TERRAIN_ROCK
    matter = (r.integers(0, 5, (H, W, K)) * (r.random((H, W, K)) < 0.5)).astype(np.int64)
    heavy = r.random((H, W)) < 0.2                                   # solid cells (mass >= solid_mass)
    matter[heavy, int(r.integers(K))] += 60
    matter[r.random((H, W, K)) < 0.02] += 2 ** 14
    matter[rock] = 0
    heat = np.where(r.random((H, W)) < 0.1, r.integers(0, 2 ** 29, (H, W)), r.integers(0, 300, (H, W)))
    # pack agents into a 3x3 block (plus spill-over) on non-rock cells
    y0, x0 = int(r.integers(0, H - 2)), int(r.integers(0, W - 2))
    block = [(y, x) for y in range(y0, y0 + 3) for x in range(x0, x0 + 3) if not rock[y, x]]
    rest = [(y, x) for y in range(H) for x in range(W) if not rock[y, x] and (y, x) not in block]
    r.shuffle(rest)
    cells = (block + rest)[:A]
    if len(cells) < A:
        cells = cells + [cells[0]] * (A - len(cells))
    alive = (r.random(A) < 0.85).astype(np.int32)
    if len(set(cells)) < A:                                          # never two alive agents in one cell
        seen = set()
        for i, c in enumerate(cells):
            if c in seen:
                alive[i] = 0
            seen.add(c)
    cap = CFG.agent_energy_cap
    energy = r.choice([0, 1, 2, 3, cap - 1, cap], A) * (r.random(A) < 0.5) + r.integers(0, cap + 1, A) * (r.random(A) >= 0.5)
    carry = r.integers(0, 6, (A, K)) + (r.random((A, K)) < 0.1) * 30          # above carry_cap sometimes
    s.update(tick=np.int64(r.integers(0, 2 ** 40)), cell_matter=matter.astype(np.int32),
             cell_heat=heat.astype(np.int32), agent_alive=alive,
             agent_pos=np.asarray(cells, np.int32).reshape(A, 2), agent_dir=r.integers(0, 4, A).astype(np.int32),
             agent_energy=np.where(alive == 1, energy, 0).astype(np.int32),
             agent_carry=np.where(alive[:, None] == 1, carry, 0).astype(np.int32),
             agent_signal=r.integers(0, CFG.n_symbols + 1, A).astype(np.int32),
             agent_last_action=r.integers(0, CFG.n_actions, A).astype(np.int32))
    return s


def _actions(r: np.random.Generator, mode: int) -> np.ndarray:
    A, K, n = CFG.n_agents, CFG.chemistry.n_species, CFG.n_actions
    k = int(r.integers(K))
    same = {1: schema.A_MOVE, 2: schema.a_grasp(CFG, k), 3: schema.a_release(CFG, k), 4: schema.a_react(CFG),
            5: schema.a_emit(CFG, int(r.integers(CFG.n_symbols))), 6: schema.a_heat(CFG)}
    if mode in same:
        return np.full(A, same[mode], np.int32)
    return r.integers(0, n, A).astype(np.int32)


def _assert_equal(want_s, want_e, got_s, got_e, R, ctx):
    for name, _, _ in schema.state_fields(CFG):
        w, g = np.asarray(want_s[name]), np.asarray(got_s[name])
        assert w.dtype == g.dtype and np.array_equal(w, g), f"{ctx}: field {name} differs: ref {w} jaxb {g}"
    for k in ("actions", "ok", "died", "energy_in", "energy_out", "atoms_in"):
        assert np.array_equal(np.asarray(want_e[k]), np.asarray(got_e[k])), f"{ctx}: event {k}"
    for k in ("rx_cell_count", "rx_agent_count"):
        g = np.asarray(got_e[k])
        assert np.array_equal(g[:R], np.asarray(want_e[k])) and not g[R:].any(), f"{ctx}: event {k}"


@settings(max_examples=250, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.integers(0, 255), st.integers(0, 2 ** 32 - 1), st.lists(st.integers(0, 6), min_size=TICKS, max_size=TICKS))
def test_adversarial_states_bit_equal_and_conserving(world_seed, state_seed, modes):
    r = np.random.default_rng(state_seed)
    p = _params(world_seed, r)
    s0 = _state(p, r)
    R = p["rx_reactants"].shape[0]
    jp = jaxb.to_jax(CFG, p)
    s_ref, s_jx = s0, jaxb.to_jax(CFG, s0)
    for t, mode in enumerate(modes):
        a = _actions(r, mode)
        s1, e1 = ref.step(CFG, p, s_ref, a)
        s_jx, e_jx = jaxb.step(CFG, jp, s_jx, a)
        _assert_equal(s1, e1, jaxb.to_numpy(CFG, s_jx), jaxb.to_numpy(CFG, e_jx), R,
                      f"world {world_seed} state {state_seed} tick {t} mode {mode} R={R}")
        inv = ref.invariants(CFG, p, s0, s1)
        assert inv["energy_ok"] and inv["atoms_ok"] and inv["nonnegative_ok"] and inv["one_agent_per_cell_ok"], inv
        s_ref = s1


# ------------------------------------------------------------------------------------------------ boundary findings
def _one(cfg, p, s, a):
    rs, _ = ref.step(cfg, p, s, np.asarray(a, np.int32))
    js, _ = jaxb.step(cfg, jaxb.to_jax(cfg, p), jaxb.to_jax(cfg, s), np.asarray(a, np.int32))
    js = jaxb.to_numpy(cfg, js)
    return [k for k in rs if not np.array_equal(np.asarray(rs[k]), np.asarray(js[k]))]


def _rx_cfg(**kw):
    cfg = hm.tiny_config(H=5, W=5, n_agents=1, **kw)
    p = hm.tiny_params(cfg, comp=[[1, 0], [0, 1], [1, 1]], mu=[10, 10, 60],
                       reactions=[{"reactants": {2: 1}, "products": {0: 1, 1: 1}}])
    return cfg, p


@pytest.mark.xfail(strict=True, reason="M1_REVIEW R-EQ-1: jaxb computes agent energy in int32 (e1 + de wraps)")
def test_boundary_exothermic_react_near_int32_max_energy():
    cfg, p = _rx_cfg(agent_energy_cap=2 ** 31 - 1)
    s = hm.tiny_state(cfg, agents=[{"pos": (2, 2), "energy": 2 ** 31 - 20, "carry": {2: 1}}])
    assert _one(cfg, p, s, [schema.a_react(cfg)]) == []


@pytest.mark.xfail(strict=True, reason="M1_REVIEW R-EQ-1: energy above the cap (schema-valid) + REACT wraps in jaxb")
def test_boundary_react_with_energy_above_cap():
    cfg, p = _rx_cfg()
    s = hm.tiny_state(cfg, agents=[{"pos": (2, 2), "energy": 2 ** 31 - 20, "carry": {2: 1}}])
    assert _one(cfg, p, s, [schema.a_react(cfg)]) == []


@pytest.mark.xfail(strict=True, reason="M1_REVIEW R-EQ-1: heat + sun + upkeep wraps in jaxb int32, ref int64 is fine")
def test_boundary_heat_transient_overflow():
    cfg = hm.tiny_config(H=5, W=5, n_agents=1, rad_shift=6)
    p = hm.tiny_params(cfg, comp=[[1, 0], [0, 1], [1, 1]], sun=np.full((5, 5), 3))
    heat = np.zeros((5, 5), np.int32)
    heat[2, 2] = 2 ** 31 - 2
    s = hm.tiny_state(cfg, heat=heat, agents=[{"pos": (2, 2), "energy": 100}])
    assert _one(cfg, p, s, [0]) == []


@pytest.mark.xfail(strict=True, reason="M1_REVIEW R-EQ-1: spontaneous `heat + de >= 0` wraps in jaxb near int32 max")
def test_boundary_spontaneous_reaction_near_int32_max_heat():
    cfg = hm.tiny_config(H=5, W=5, n_agents=1, rad_shift=6)
    p = hm.tiny_params(cfg, comp=[[1, 0], [0, 1], [1, 1]], mu=[10, 10, 60],
                       reactions=[{"reactants": {2: 1}, "products": {0: 1, 1: 1}}], terrain_cond=(8, 1, 12))
    m = np.zeros((5, 5, 3), np.int32)
    m[1, 1, 2] = 1
    h = np.zeros((5, 5), np.int32)
    h[1, 1] = 2 ** 31 - 10
    s = hm.tiny_state(cfg, matter=m, heat=h, agents=[{"pos": (3, 3), "energy": 50}])
    assert _one(cfg, p, s, [0]) == []


@pytest.mark.xfail(strict=True, reason="M1_REVIEW R-EQ-2: ref tests alive == 1, jaxb alive != 0; domain unspecified")
def test_boundary_non_boolean_alive():
    cfg, p = _rx_cfg()
    s = hm.tiny_state(cfg, agents=[{"pos": (2, 2), "energy": 50, "alive": 2}])
    assert _one(cfg, p, s, [schema.A_MOVE]) == []


def test_boundary_invalid_dir_and_position_are_not_rejected_by_jaxb():
    """Documented, not a contract violation (domain undefined): ref raises, jaxb silently clamps/wraps."""
    cfg, p = _rx_cfg()
    for agent in ({"pos": (2, 2), "energy": 50, "dir": 4}, {"pos": (7, 7), "energy": 50}):
        s = hm.tiny_state(cfg, agents=[agent])
        with pytest.raises(IndexError):
            ref.step(cfg, p, s, np.zeros(1, np.int32))
        js, _ = jaxb.step(cfg, jaxb.to_jax(cfg, p), jaxb.to_jax(cfg, s), np.zeros(1, np.int32))
        assert int(np.asarray(js["tick"])) == 1                     # no error


# ------------------------------------------------------------------------------------------------ large budgets
BIG = WorldConfig(height=10, width=11, n_agents=6, n_sources=4, source_period_range=(1, 4), solid_mass=2 ** 16,
                  agent_energy_init=2 ** 19, agent_energy_cap=2 ** 20, heat_units=2 ** 12,
                  chemistry=ChemistryBudget(n_atoms=2, n_species=12, max_atoms_per_species=4, n_reactions=40,
                                            p_catalysed=0.5, activation_max=2 ** 16, bond_energy_max=2 ** 16,
                                            atom_energy_max=2 ** 16))


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_scan_path_rmax_above_unroll_limit_and_large_coefficients(seed):
    """R_max = 40 > jaxb.core.RX_UNROLL_MAX (32) takes the lax.scan branch of the spontaneous-reaction loop, which no
    other suite exercises; energies/potentials ~2**16-2**20 stress the int32 paths without leaving int32."""
    from crucible6.jaxb import core
    assert BIG.chemistry.n_reactions > core.RX_UNROLL_MAX
    p = gen.generate(BIG, seed)
    s = gen.initial_state(BIG, p, seed)
    R = p["rx_reactants"].shape[0]
    assert R == 40                                     # all real (the scan path runs whenever R_max > 32)
    r = np.random.default_rng(seed)
    s = dict(s, cell_heat=r.integers(0, 2 ** 18, (BIG.height, BIG.width)).astype(np.int32),
             agent_carry=r.integers(0, 3, (BIG.n_agents, BIG.chemistry.n_species)).astype(np.int32))
    jp, sj, sr = jaxb.to_jax(BIG, p), jaxb.to_jax(BIG, s), s
    fired = np.zeros(R, np.int64)
    for t in range(40):
        a = np.where(r.random(BIG.n_agents) < 0.4, schema.a_react(BIG),
                     r.integers(0, BIG.n_actions, BIG.n_agents)).astype(np.int32)
        s1, e1 = ref.step(BIG, p, sr, a)
        sj, ej = jaxb.step(BIG, jp, sj, a)
        got = jaxb.to_numpy(BIG, sj)
        for name, _, _ in schema.state_fields(BIG):
            assert np.array_equal(np.asarray(s1[name]), np.asarray(got[name])), f"seed {seed} tick {t} {name}"
        assert np.array_equal(np.asarray(ej["rx_cell_count"])[:R], e1["rx_cell_count"])
        assert np.array_equal(np.asarray(ej["rx_agent_count"])[:R], e1["rx_agent_count"])
        assert ref.invariants(BIG, p, s, s1)["energy_ok"]
        fired += e1["rx_cell_count"] + e1["rx_agent_count"]
        sr = s1
    assert fired.sum() > 0
