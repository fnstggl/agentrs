"""G1 excitation-gated activation and G3 admission (proposed ruling L17 for D6-19 / E5g).

G1 is an ADDITIVE v2 activation offset for excitation-sensitive reactions, drawn in the v2 reaction phase after the
excitation-drop draws; the stored v1 activation draw is untouched. Until the lead adds the rx_act_offset param and the
M2Config fields, generate() cannot store the offset (G1 inactive) and measurements use g1_effective_view.
"""
import numpy as np
import pytest

from crucible6 import gen, ref, schema
from crucible6.config import M2Config, WorldConfig
from crucible6.gen.admission import admit, g3_report, gated_window
from crucible6.gen.handmade import tiny_config, tiny_params, tiny_state
from crucible6.gen.m2gen import G1_STAGED, draw_gate, effective_activation, g1_effective_view, g1_storable

CFG = WorldConfig(height=16, width=16, n_agents=2, m2=M2Config())


def test_g1_offsets_only_sensitive_reactions_into_the_gated_ranges():
    glo, ghi = G1_STAGED["gated_activation_range"]
    elo, ehi = G1_STAGED["excited_activation_range"]
    seen = 0
    for seed in range(30):
        p = gen.generate(CFG, seed)
        v = g1_effective_view(CFG, p)
        sens = p["rx_ex_drop"] > 0
        assert np.array_equal(v["rx_activation"][~sens], p["rx_activation"][~sens])
        assert np.array_equal(v["rx_ex_drop"][~sens], p["rx_ex_drop"][~sens])
        eff, exc = v["rx_activation"][sens], v["rx_activation"][sens] - v["rx_ex_drop"][sens]
        assert ((eff >= glo) & (eff <= ghi)).all() and ((exc >= elo) & (exc <= ehi)).all()
        for k in p:                                      # nothing else changes
            if k not in ("rx_activation", "rx_ex_drop"):
                assert np.array_equal(p[k], v[k]), k
        seen += int(sens.sum())
    assert seen > 30


def test_g1_draws_follow_the_drop_draws_and_are_deterministic():
    p = gen.generate(CFG, 7)
    drop = [int(x) for x in p["rx_ex_drop"]]
    a = draw_gate(7, p["rx_activation"], drop, (200, 260), (40, 100))
    b = draw_gate(7, p["rx_activation"], drop, (200, 260), (40, 100))
    assert a == b
    off, new_drop = a
    for r, d in enumerate(drop):
        assert (off[r] != 0) == (d > 0) and (new_drop[r] == d) == (d == 0)


def test_generate_unchanged_until_the_schema_can_store_the_offset():
    assert not g1_storable(CFG)                          # schema / config patch (L17) not applied yet
    p = gen.generate(CFG, 3)
    assert "rx_act_offset" not in p
    assert list(p) == [n for n, _, _ in schema.param_fields(CFG, p["rx_reactants"].shape[0],
                                                           p["src_species"].shape[0])]


def _gate_world(offset):
    cfg = tiny_config(H=3, W=6, n_agents=1, m2=M2Config(contact_conduction=False))
    rx = [{"reactants": {0: 1, 1: 1}, "products": {2: 1}, "activation": 20, "ex_drop": 120}]
    laws = {"species_bond_aff": [3, 1, 0], "species_excit": [3, 0, 0], "species_inhib": [0, 0, 0]}
    p = tiny_params(cfg, [[1, 0], [0, 1], [1, 1]], mu=(30, 30, 20), reactions=rx, v2=laws)
    if offset is not None:
        p = dict(p, rx_act_offset=np.array([offset], np.int32))
    m = np.zeros((3, 6, 3), np.int32)
    m[1, 1] = (1, 0, 0)                                  # excitable wire cell (excited at start)
    m[1, 2] = (2, 1, 0)                                  # chamber, bonded to the wire cell
    m[1, 4] = (2, 1, 0)                                  # idle cell with the same content
    s = tiny_state(cfg, matter=m, heat=np.full((3, 6), 150, np.int32),
                   excite=np.pad(np.array([[1]]), ((1, 1), (1, 4))).astype(np.int32),
                   agents=[{"pos": (0, 0), "alive": 0, "energy": 0}])
    s["cell_bond"][1, 1, 0] = 2
    return cfg, p, s


def test_ref_applies_the_activation_offset_idle_blocked_excited_unblocked():
    cfg, p, s = _gate_world(180)                         # effective activation 200, excited 80
    s1, ev = ref.step(cfg, p, s, [0])
    assert s1["cell_excite"][1, 2] == 1
    assert s1["cell_matter"][1, 2, 2] == 1 and s1["cell_matter"][1, 4, 2] == 0   # only the excited cell reacts
    assert ref.invariants(cfg, p, s, s1)["ok"]
    cfg, p, s = _gate_world(None)                        # no offset: activation 20 < heat, both react
    s1, _ = ref.step(cfg, p, s, [0])
    assert s1["cell_matter"][1, 2, 2] == 1 and s1["cell_matter"][1, 4, 2] == 1


def _g3_params(extra_rx=(), drop=120, act=20, offset=180):
    cfg = tiny_config(H=4, W=4, n_species=4, n_agents=1, m2=M2Config())
    rx = [{"reactants": {0: 1, 1: 1}, "products": {2: 1}, "activation": act, "ex_drop": drop}] + list(extra_rx)
    comp = [[1, 0], [0, 1], [1, 1], [2, 0]]
    p = tiny_params(cfg, comp, mu=(30, 30, 20, 40), reactions=rx, check_conservation=False,
                    v2={"species_excit": [3, 0, 0, 0], "ex_energy": 2})
    p = dict(p, rx_act_offset=np.array([offset] + [0] * len(extra_rx), np.int32))
    return cfg, p


def test_g3_window_reachability_and_ambient_consumers():
    have = np.ones(4, bool)
    terrain = np.zeros((4, 4), np.int32)
    heat = np.full((4, 4), 20, np.int32)
    heat[1, 1:3] = 150                                   # two adjacent warm cells inside [80, 199]
    cfg, p = _g3_params()
    assert gated_window(p, 0) == (80, 199) and int(effective_activation(p)[0]) == 200
    rep = g3_report(cfg, p, have, heat, terrain)
    assert rep["ok"] and rep["no_ambient_consumer"] == [0]
    cold = np.full((4, 4), 20, np.int32)
    assert not g3_report(cfg, p, have, cold, terrain)["ok"]                      # window not reached
    one = cold.copy()
    one[1, 1] = 150
    assert not g3_report(cfg, p, have, one, terrain)["ok"]                       # a single warm cell
    consumer = {"reactants": {0: 2}, "products": {3: 1}, "activation": 10}       # 2a -> a2 eats the charge
    cfg, p = _g3_params([consumer])
    rep = g3_report(cfg, p, have, heat, terrain)
    assert not rep["ok"] and rep["window_reachable"] == [0]
    other = {"reactants": {0: 1, 3: 1}, "products": {2: 1}, "activation": 10}    # needs species 3: not in charge
    cfg, p = _g3_params([other])
    assert g3_report(cfg, p, have, heat, terrain)["ok"]
    assert not g3_report(cfg, p, np.array([True, False, True, True]), heat, terrain)["ok"]   # b unobtainable


def test_admit_gates_g3_only_when_asked():
    cfg = WorldConfig(height=12, width=12, n_agents=2, m2=M2Config())
    p = gen.generate(cfg, 2)
    s0 = gen.initial_state(cfg, p, 2)
    rep = admit(cfg, p, s0, ticks=200)
    assert "g3" in rep["details"]["m2"] and "g3_gated_reaction" not in rep["checks"]
    rep = admit(cfg, p, s0, ticks=200, gate_g3=True)
    assert rep["checks"]["g3_gated_reaction"] == rep["details"]["m2"]["g3"]["ok"]
    # (the automatic gating once params store rx_act_offset is exercised after the L17 schema patch: today a params
    # dict with that extra key is not well-formed against schema.param_fields and is rejected before G3)
    rep = admit(cfg, dict(p, rx_act_offset=np.zeros_like(p["rx_ex_drop"])), s0, ticks=200)
    assert not rep["checks"]["well_formed"]


def test_g1_worlds_conserve_energy_and_atoms_under_construction():
    cfg = WorldConfig(height=12, width=12, n_agents=4, m2=M2Config())
    for seed in (5, 6):
        p = g1_effective_view(cfg, gen.generate(cfg, seed))
        s0 = gen.initial_state(cfg, p, seed)
        s0 = dict(s0, agent_carry=np.full_like(s0["agent_carry"], 3))
        r = np.random.default_rng(seed)
        acts = ([schema.a_release(cfg, k) for k in range(6)] + [schema.a_attach(cfg, k) for k in range(3)] * 2 +
                [schema.a_activate(cfg)] * 3 + [schema.a_react(cfg), 1, 2, 3])
        s = s0
        for _ in range(200):
            s, _ = ref.step(cfg, p, s, r.choice(acts, cfg.n_agents).astype(np.int32))
            rep = ref.invariants(cfg, p, s0, s)
            assert rep["ok"], rep


# ------------------------------------------------------------------ G5 correlated properties and N3 capability
from crucible6.config import ChemistryBudget                                       # noqa: E402
from crucible6.gen.admission import capability_report                             # noqa: E402
from crucible6.gen.m2gen import G5_STAGED, draw_g5, l17_view                       # noqa: E402


def test_g5_correlates_bondability_with_immobility_and_only_redraws_two_params():
    cfg = WorldConfig(height=12, width=12, n_agents=2, m2=M2Config(), chemistry=ChemistryBudget(n_species=10))
    imm = [0, 0]
    mob = [0, 0]
    for seed in range(60):
        p = gen.generate(cfg, seed)
        v = l17_view(cfg, p, g1b=False)
        g1 = g1_effective_view(cfg, p)
        for k in p:
            if k not in ("species_bond_aff", "species_excit"):
                assert np.array_equal(v[k], g1[k]), k
        vb = l17_view(cfg, p)                                  # G1b: thermal firing above the gated range
        hi = G1_STAGED["gated_activation_range"][1]
        assert hi < int(vb["ex_fire_heat"]) <= hi + 128
        assert all(np.array_equal(vb[k], v[k]) for k in p if k != "ex_fire_heat")
        a, e = draw_g5(cfg, seed, p)
        assert np.array_equal(a, v["species_bond_aff"]) and np.array_equal(e, v["species_excit"])
        m = p["species_mobility"] > 0
        imm[0] += int((a[~m] > 0).sum()); imm[1] += int((~m).sum())
        mob[0] += int((a[m] > 0).sum()); mob[1] += int(m.sum())
    assert abs(imm[0] / imm[1] - G5_STAGED["p_bondable_immobile"]) < 0.08
    assert abs(mob[0] / mob[1] - G5_STAGED["p_bondable_mobile"]) < 0.08


def _cap_world(**over):
    cfg = tiny_config(H=4, W=4, n_species=4, n_agents=1, m2=M2Config())
    comp = [[1, 0], [0, 1], [1, 1], [0, 2]]          # 0 wire/glue, 1 + ... reactants, 3 inert glue
    rx = [{"reactants": {0: 1, 1: 1}, "products": {2: 1}, "ex_drop": 100, "activation": 20}]
    laws = {"species_bond_aff": [3, 0, 0, 3], "species_excit": [3, 0, 0, 0], "species_inhib": [0, 0, 0, 0]}
    laws.update({k: v for k, v in over.items() if k.startswith("species_") and k != "species_mobility"})
    p = tiny_params(cfg, comp, mu=(30, 30, 20, 20), reactions=rx, v2=laws,
                    mobility=over.get("species_mobility", [0, 0, 0, 0]))
    return cfg, p


def test_capability_wire_chamber_inert():
    cfg, p = _cap_world()
    c = capability_report(cfg, p)
    assert c["W"] and c["C"] and c["I"] and c["inert_species"] == [3] and c["chamber_reactions"] == [0]
    cfg, p = _cap_world(species_mobility=[1, 0, 0, 0])        # the only wire species is mobile
    c = capability_report(cfg, p)
    assert not c["W"] and not c["C"]
    cfg, p = _cap_world(species_mobility=[0, 2, 0, 0])        # a reactant is mobile: no gated chamber
    assert capability_report(cfg, p)["W"] and not capability_report(cfg, p)["C"]
    cfg, p = _cap_world(species_bond_aff=[3, 0, 0, 0])        # no inert glue
    assert not capability_report(cfg, p)["I"]
    cfg, p = _cap_world(species_excit=[3, 0, 0, 3])           # the glue is excitable: not inert structure
    assert not capability_report(cfg, p)["I"]
