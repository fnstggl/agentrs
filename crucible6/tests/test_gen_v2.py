"""Generation and admission of v2 worlds (INTERFACE_CONTRACTS_v2 sections 0, 2, 3.2, 4; rulings L1, L6, L11)."""
import dataclasses

import numpy as np
import pytest

from crucible6 import gen, schema
from crucible6.config import M2Config, WorldConfig
from crucible6.gen.admission import admit_m2
from crucible6.gen.handmade import tiny_config, tiny_params
from crucible6.gen.m2gen import cell_compositions, composition_props


def v2_config(m2=None, **kw):
    return WorldConfig(m2=m2 if m2 is not None else M2Config(), **kw)


def test_v2_world_keeps_every_v1_param_and_state_field_of_the_same_seed():
    for seed in (0, 1, 2, 9):
        c1, c2 = WorldConfig(), v2_config()
        p1, p2 = gen.generate(c1, seed), gen.generate(c2, seed)
        assert list(p2)[:len(p1)] == list(p1)
        for k in p1:
            assert np.array_equal(p1[k], p2[k]) and p1[k].dtype == p2[k].dtype, k
        s1, s2 = gen.initial_state(c1, p1, seed), gen.initial_state(c2, p2, seed)
        assert list(s2)[:len(s1)] == list(s1)
        for k in s1:
            assert np.array_equal(s1[k], s2[k]), k
        assert not s2["cell_bond"].any() and not s2["cell_excite"].any() and not s2["cell_mark"].any()


@pytest.mark.parametrize("m2", [M2Config(), M2Config(contact_conduction=False), M2Config.all_off(),
                                M2Config(vm=True, vm_bootstrap="material")], ids=["default", "nocontact", "off", "vm"])
def test_v2_params_follow_schema_and_draw_ranges(m2):
    cfg = v2_config(m2)
    for seed in range(12):
        p = gen.generate(cfg, seed)
        R, S = p["rx_reactants"].shape[0], p["src_species"].shape[0]
        fields = schema.param_fields(cfg, R, S)
        assert list(p) == [f[0] for f in fields]
        for name, dt, shape in fields:
            assert p[name].dtype == np.dtype(dt) and p[name].shape == tuple(shape), name
        aff, ex, ih, ec, xab = (p[k] for k in schema.V2_SPECIES_PARAMS)
        assert ((aff >= 0) & (aff <= m2.bond_aff_max)).all() and ((ex >= 0) & (ex <= 3)).all()
        assert ((ih >= 0) & (ih <= 3)).all() and ((ec >= 0) & (ec <= 3)).all()
        assert ((xab >= m2.excitability_range[0]) & (xab <= m2.excitability_range[1])).all()
        if not m2.contact_conduction:
            assert not ec.any()
        drop = p["rx_ex_drop"]
        assert ((drop >= 0) & (drop <= cfg.chemistry.activation_max)).all()
        for name, rng_ in (("bond_threshold", m2.bond_threshold_range), ("bond_melt_heat", m2.bond_melt_range),
                           ("ex_min", m2.ex_min_range), ("ih_min", m2.ih_min_range),
                           ("ex_threshold_base", m2.ex_threshold_base_range),
                           ("ex_refractory", m2.ex_refractory_range), ("ex_energy", m2.ex_energy_range),
                           ("ex_fire_heat", m2.ex_fire_heat_range), ("econd_min", m2.econd_min_range)):
            assert rng_[0] <= int(p[name]) <= rng_[1], name
        vm = int(p["vm_material"])
        if m2.vm and m2.vm_bootstrap == "material":
            assert 0 <= vm < cfg.chemistry.n_species
            if R:
                assert p["rx_products"][:, vm].any()
        else:
            assert vm == -1


def test_v2_generation_deterministic_and_toggle_stable():
    a, b = gen.generate(v2_config(), 5), gen.generate(v2_config(), 5)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    c = gen.generate(v2_config(M2Config(contact_conduction=False)), 5)
    for k in a:                                   # toggling contact conduction only zeroes species_econd
        if k != "species_econd":
            assert np.array_equal(a[k], c[k]), k


def test_v2_config_identity_and_json_roundtrip():
    v1 = WorldConfig(m2=None)
    assert v1.spec_hash(3) == WorldConfig().spec_hash(3) and '"m2"' not in v1.to_json()
    v2 = v2_config()
    assert v2.spec_hash(3) != v1.spec_hash(3) and '"m2"' in v2.to_json()
    assert WorldConfig.from_json(v2.to_json()) == v2 and WorldConfig.from_json(v1.to_json()) == v1
    assert v1.schema_version == 1 and v2.schema_version == 2
    assert v2_config(M2Config(bond_max=3)).spec_hash(3) != v2.spec_hash(3)
    assert v2.n_actions == schema.n_actions(v2) == schema.v1_n_actions(v2) + 10 + v2.m2.n_marks


def test_public_params_drop_v2_hidden_params():
    p = gen.generate(v2_config(), 0)
    pub = gen.public_params(p)
    assert not set(pub) & set(schema.HIDDEN_PARAMS)
    assert set(pub) | (set(schema.HIDDEN_PARAMS) & set(p)) == set(p)
    assert set(schema.V2_PARAMS) <= set(p) and not set(schema.LAYOUT_PARAMS) & set(p)


def _laws(**over):
    cfg = tiny_config(H=4, W=4, m2=M2Config())
    base = {"species_bond_aff": [3, 0, 0], "species_excit": [3, 0, 0], "species_inhib": [0, 0, 0]}
    base.update(over)
    rx = [{"reactants": {0: 1, 1: 1}, "products": {2: 1}, "ex_drop": over.pop("ex_drop", 10)}]
    base.pop("ex_drop", None)
    return cfg, tiny_params(cfg, [[1, 0], [0, 1], [1, 1]], reactions=rx, v2=base)


def test_admission_m_checks_accept_and_reject_constructed_laws():
    have = np.array([True, True, False])
    cfg, p = _laws()
    checks, det = admit_m2(cfg, p, have)
    assert checks == {"m1_bondable": True, "m2_wire_constructible": True, "m3_ex_chem_reaction": True}
    cfg, p = _laws(species_bond_aff=[0, 0, 0])                   # nothing glues: no bonds, no bonded wire
    checks, _ = admit_m2(cfg, p, have)
    assert not checks["m1_bondable"] and not checks["m2_wire_constructible"]
    cfg, p = _laws(species_excit=[0, 0, 3])                      # the only excitable species is unobtainable
    assert not admit_m2(cfg, p, have)[0]["m2_wire_constructible"]
    cfg, p = _laws(species_inhib=[3, 0, 0])                      # excitable but inhibitory: no wire
    checks, det = admit_m2(cfg, p, have)
    assert not checks["m2_wire_constructible"] and det["inhibitory_excitable_exists"]
    cfg, p = _laws(species_excitability=[-3, 0, 0])              # threshold 2 + 9 > bond_max: no wire
    assert not admit_m2(cfg, p, have)[0]["m2_wire_constructible"]
    cfg, p = _laws(ex_drop=0)                                    # no excitation-sensitive reaction
    assert not admit_m2(cfg, p, have)[0]["m3_ex_chem_reaction"]
    cfg2 = tiny_config(H=4, W=4, m2=M2Config(bonds=False, ex_chem=False))
    p2 = dict(p)
    checks, _ = admit_m2(cfg2, p2, have)                         # only enabled toggles are checked
    assert set(checks) == {"m2_wire_constructible"}


def test_composition_enumeration_and_props():
    comps = cell_compositions([0, 2])
    assert len(comps) == 3 + 3 + 9 and {0: 3} in comps and {0: 1, 2: 3} in comps
    _, p = _laws(species_excitability=[1, 0, 0])
    pr = composition_props(p, {0: 3})
    assert pr["aff"] == 9 and pr["exv"] == 9 and pr["th"] == 1 and pr["excitable"]


def test_default_v2_world_admitted_with_m_checks():
    cfg = v2_config()
    p = gen.generate(cfg, 3)
    rep = gen.admit(cfg, p, gen.initial_state(cfg, p, 3))
    assert rep["admitted"], rep["reasons"]
    for k in ("m1_bondable", "m2_wire_constructible", "m3_ex_chem_reaction"):
        assert rep["checks"][k]
    assert 0.0 <= rep["details"]["m2"]["fraction_ticks_with_firing"] <= 1.0


def test_deprecated_schema2_shim_reexports_the_contract_code():
    from crucible6.gen import schema2
    assert schema2.M2Config is M2Config and schema2.WorldConfigV2 is WorldConfig
    cfg = schema2.v2_config()
    assert schema2.n_actions(cfg) == schema.n_actions(cfg) and schema2.decode is schema.decode_action
    assert schema2.state_fields(cfg) == schema.state_fields(cfg) and schema2.HIDDEN_PARAMS_V2 == schema.HIDDEN_PARAMS
    assert schema2.m2_of(cfg) is cfg.m2 and schema2.EX_FIRE_COST == schema.EX_FIRE_COST
