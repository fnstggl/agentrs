"""Admission (INTERFACE_CONTRACTS section 2): admits most default worlds; each check rejects a world constructed to
fail it; generate_admitted walks seeds deterministically and records rejections."""
import numpy as np
import pytest

from crucible6 import gen
from crucible6.config import WorldConfig
from crucible6.gen.handmade import tiny_config, tiny_params, tiny_state

COMP = [[1, 0], [0, 1], [1, 1]]                       # a, b, ab
SYNTH = {"reactants": {0: 1, 1: 1}, "products": {2: 1}}
SPLIT = {"reactants": {2: 1}, "products": {0: 1, 1: 1}, "activation": 30}
TICKS = 300


def tiny_world(mu=(30, 30, 20), reactions=(SYNTH, SPLIT), sun_rows=(0,), deposits=None, sources=(), **cfg_kw):
    cfg = tiny_config(H=6, W=6, rad_shift=6, **cfg_kw)
    sun = np.zeros((6, 6), np.int32)
    for r in sun_rows:
        sun[r, :] = 3
    p = tiny_params(cfg, COMP, mu=mu, reactions=reactions, sun=sun, sources=sources, terrain_cond=(8, 1, 12))
    matter = np.zeros((6, 6, 3), np.int32)
    for (y, x), units in (deposits if deposits is not None else {(2, 2): (5, 5, 0)}).items():
        matter[y, x] = units
    s0 = tiny_state(cfg, matter=matter, agents=[{"pos": (0, 0), "energy": 100}, {"pos": (5, 5), "energy": 100}])
    return cfg, p, s0


def test_tiny_reference_world_is_admitted():
    rep = gen.admit(*tiny_world(), ticks=TICKS)
    assert rep["admitted"], rep
    assert rep["details"]["intervention"]["observable_reactions"] == [0]


def test_rejects_world_without_reactions():
    rep = gen.admit(*tiny_world(reactions=()), ticks=TICKS)
    assert not rep["admitted"] and not rep["checks"]["well_formed"] and "no reactions" in rep["reasons"]


def test_rejects_non_conserving_reaction():
    cfg, p, s0 = tiny_world()
    p = dict(p, rx_products=p["rx_products"].copy())
    p["rx_products"][0] = [0, 0, 2]                                    # a + b -> 2 ab creates atoms
    rep = gen.admit(cfg, p, s0, ticks=TICKS)
    assert not rep["admitted"] and not rep["details"]["well_formed"]["all_conserve_atoms"]


def test_rejects_schema_violation():
    cfg, p, s0 = tiny_world()
    s0 = dict(s0, cell_heat=s0["cell_heat"].astype(np.int64))
    rep = gen.admit(cfg, p, s0, ticks=TICKS)
    assert not rep["checks"]["well_formed"] and rep["details"]["well_formed"]["schema_errors"]


def test_rejects_numerically_unstable_world():
    # cond_shift = 2 lets an edge move 2x the difference: diffusion overshoots and the heat field goes negative
    rep = gen.admit(*tiny_world(cond_shift=2), ticks=TICKS)
    assert not rep["admitted"] and not rep["checks"]["stable"], rep["details"]["stable"]
    cfg, p, s0 = tiny_world()
    s0 = dict(s0, cell_matter=s0["cell_matter"].copy())
    s0["cell_matter"][4, 4, 2] = 2 ** 30 + 7                           # a cell field beyond 2**30
    rep = gen.admit(cfg, p, s0, ticks=TICKS)
    assert not rep["checks"]["stable"] and rep["details"]["stable"]["max_cell_field"] > 2 ** 30


def test_rejects_dead_world():
    # no sunlight and the reactants never meet: no reaction fires and heat stays uniformly zero
    rep = gen.admit(*tiny_world(sun_rows=(), deposits={(1, 1): (5, 0, 0), (4, 4): (0, 5, 0)}), ticks=TICKS)
    assert not rep["admitted"] and rep["reasons"] == ["nondegenerate"], rep["reasons"]


def test_rejects_world_without_exothermic_opportunity():
    # only a + b -> ab with delta_e = -40; it fires spontaneously in the sunlit row, but nothing releases energy
    rep = gen.admit(*tiny_world(mu=(10, 10, 60), reactions=(SYNTH,), deposits={(0, 2): (5, 5, 0)}), ticks=TICKS)
    assert rep["checks"]["nondegenerate"] and rep["reasons"] == ["intervention_opportunity", "observable_consequence"]


def test_rejects_unobtainable_reactants():
    # b exists only at a source sitting on ROCK (which never emits): a + b -> ab is unreachable
    cfg, p, s0 = tiny_world(deposits={(2, 2): (5, 0, 0)}, sources=[{"species": 1, "y": 3, "x": 3, "period": 2,
                                                                     "phase": 0}])
    s0 = dict(s0, cell_terrain=s0["cell_terrain"].copy())
    s0["cell_terrain"][3, 3] = 1
    rep = gen.admit(cfg, p, s0, ticks=TICKS)
    assert not rep["checks"]["intervention_opportunity"]
    assert rep["details"]["intervention"]["obtainable_species"] == [0]


def test_rejects_imperceptible_gain():
    # delta_e = 2 = react_cost + basal_cost: an opportunity (2 > react_cost) but not perceptible through denergy
    rep = gen.admit(*tiny_world(mu=(11, 11, 20)), ticks=TICKS)
    assert rep["checks"]["intervention_opportunity"] and rep["reasons"] == ["observable_consequence"]


def test_obtainable_closure_is_two_steps():
    cfg = tiny_config(H=4, W=4, n_species=4)
    comp = [[1, 0], [0, 1], [1, 1], [2, 1]]                             # a, b, ab, aab
    rx = [{"reactants": {2: 1, 0: 1}, "products": {3: 1}},             # ab + a -> aab   (needs step 1's a)
          {"reactants": {2: 1}, "products": {0: 1, 1: 1}}]             # ab -> a + b
    p = tiny_params(cfg, comp, reactions=rx)
    m = np.zeros((4, 4, 4), np.int32)
    m[1, 1, 2] = 3
    s0 = tiny_state(cfg, matter=m)
    assert gen.obtainable_species(cfg, p, s0, steps=1).tolist() == [True, True, True, False]
    assert gen.obtainable_species(cfg, p, s0, steps=2).tolist() == [True, True, True, True]


def test_admits_most_default_worlds():
    cfg = WorldConfig()
    results = []
    for seed in range(8):
        p = gen.generate(cfg, seed)
        rep = gen.admit(cfg, p, gen.initial_state(cfg, p, seed))
        results.append((seed, rep["admitted"], rep["reasons"]))
    print("admission:", results)
    assert sum(r[1] for r in results) >= 6, results


def test_generate_admitted_walks_seeds_and_records_rejections():
    cfg = WorldConfig()
    # seed 5 draws a chemistry with no atom-conserving candidate: rejected without the stability run
    params, state0, rep, used = gen.generate_admitted(cfg, 5, max_tries=8)
    assert rep["admitted"] and rep["rejections"][0]["seed"] == 5 and "well_formed" in rep["rejections"][0]["reasons"]
    assert used == gen.seed_walk(5, rep["tries"] - 1) and int(params["seed"]) == used
    again = gen.generate(cfg, used)
    assert all(np.array_equal(params[k], again[k]) for k in params)
    with pytest.raises(RuntimeError):
        gen.generate_admitted(cfg, 5, max_tries=1)
    walk = [gen.seed_walk(5, i) for i in range(5)]
    assert walk == [gen.seed_walk(5, i) for i in range(5)] and len(set(walk)) == 5 and walk[0] == 5
