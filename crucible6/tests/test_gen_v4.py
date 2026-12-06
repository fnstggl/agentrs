"""Generation of v4 worlds (INTERFACE_CONTRACTS_v4 sections 0, 2, 3.1-3.2, 3.6, 4.2): staged config identity and
JSON, schema order and action ids, base identity, and the registered structural mechanism splits."""
import dataclasses

import numpy as np
import pytest

from crucible6 import gen, law, schema
from crucible6.config import ChemistryBudget, M2Config, M3Config, SensorProfile, WorldConfig
from crucible6.gen import mechsplit, schema3, schema4
from crucible6.gen.chemistry import generate_chemistry
from crucible6.gen.schema4 import M4Config, MechSplit, SensorProfile4, WorldConfigV4


def v4(**kw):
    base = dict(height=12, width=12, n_agents=3, m2=M2Config(), m3=M3Config(), m4=M4Config())
    base.update(kw)
    return WorldConfigV4(**base)


# ------------------------------------------------------------------ config (sections 0, 2)
def test_config_identity_and_json():
    v3 = WorldConfig(m2=M2Config(), m3=M3Config(profiles=(SensorProfile(), SensorProfile(radius=1))))
    same = WorldConfigV4(m2=v3.m2, m3=M3Config(profiles=(SensorProfile4(), SensorProfile4(radius=1))))
    assert same.to_json() == v3.to_json() and same.spec_hash(7) == v3.spec_hash(7)   # m4 None, instruments True
    assert "instruments" not in same.to_json()
    c = v4(m3=M3Config(profiles=(SensorProfile4(), SensorProfile4(instruments=False))),
           m4=M4Config(measure_noise=2, mech_split=(MechSplit("public:x", "B", "shape"),), ident_k=4))
    assert c.schema_version == 4 and c.spec_hash(7) != v4(m4=None).spec_hash(7)
    back = WorldConfigV4.from_json(c.to_json())
    assert back == c and back.m3.profiles[1].instruments is False and back.m4.mech_split[0].level == "shape"
    assert M4Config.all_off() == M4Config(instruments=False, records=False, formal_bridge=False)
    with pytest.raises(ValueError):
        M4Config(claim_schema="free text")
    with pytest.raises(ValueError):
        MechSplit("public:x", "C")


@pytest.mark.parametrize("bad", ["no_m2", "no_m3", "records_without_marks", "bridge"])
def test_v4_worlds_need_their_bases(bad):
    kw = {"no_m2": dict(m2=None), "no_m3": dict(m3=None),
          "records_without_marks": dict(m2=M2Config(marks=False)),
          "bridge": dict(m4=M4Config(formal_bridge=True))}[bad]
    with pytest.raises(NotImplementedError if bad == "bridge" else ValueError):
        gen.generate(v4(**kw), 0)
    if bad == "records_without_marks":                      # the D6-30 v2-off base with marks on is allowed
        gen.generate(v4(m2=M2Config.all_off(marks=True)), 0)


# ------------------------------------------------------------------ schema (3.1, 3.2, 3.6, 3.9)
def test_schema_appends_after_v3():
    c = v4()
    b = dataclasses.replace(c, m4=None)                    # its v3 world (staged or patched config alike)
    K, Q = c.chemistry.n_species, c.chemistry.n_species + 4
    d = schema3.n_actions(b)
    assert schema4.v3_n_actions(c) == d and schema4.n_actions(c) == d + Q + 3
    assert schema4.action_factors(c)[:d] == schema3.action_factors(b)
    assert schema4.action_factors(c)[d:] == ([("MEASURE", q) for q in range(Q)] +
                                             [("INSCRIBE", 0), ("READ", 0), ("VERIFY", 0)])
    assert schema4.a_measure(c, K + 3) == d + K + 3 and schema4.a_verify(c) == d + Q + 2
    assert schema4.action_cost_table(c)[d:] == [1] * Q + [1, 1, 1]
    sf = schema4.state_fields(c)
    assert sf[:len(schema3.state_fields(b))] == schema3.state_fields(b)
    assert [n for n, _, _ in sf[-4:]] == ["agent_reading", "agent_speech", "agent_read", "cell_record"]
    assert sf[-1][2] == (12, 12, 16)
    ev = [n for n, _, _ in schema4.event_fields(c, 5)]
    assert ev[-5:] == ["measure_q", "inscribed", "read_ok", "verify_status", "verify_steps"]
    assert schema4.obs_grid_channels(c)[-1] == "record"
    vec = schema4.obs_vec_fields(c)
    assert f"last_action_{schema4.n_actions(c) - 1}" in vec and vec[-1] == f"read_15_{c.n_symbols - 1}"
    assert sum(n.startswith("reading_q_") for n in vec) == Q + 2 and sum(n.startswith("reading_bit_") for n in vec) == 24
    with pytest.raises(ValueError):
        schema4.decode(c, schema4.n_actions(c))
    assert schema4.speech_frames(v4(m3=M3Config(bandwidth=3))) == 5


@pytest.mark.parametrize("m4", [M4Config(), M4Config.all_off()], ids=["on", "off"])
def test_v4_world_is_its_v3_world_plus_fields(m4):
    c = v4(m4=m4)
    b = dataclasses.replace(c, m4=None)                    # its v3 world (staged or patched config alike)
    for seed in (0, 3):
        pb, p4 = gen.generate(b, seed), gen.generate(c, seed)
        assert list(pb) == list(p4) and all(np.array_equal(pb[k], p4[k]) for k in pb)   # v4 adds no params
        sb, s4 = gen.initial_state(b, pb, seed), gen.initial_state(c, p4, seed)
        assert all(np.array_equal(sb[k], s4[k]) for k in sb)
        assert list(s4) == [n for n, _, _ in schema4.state_fields(c)]
        assert not any(s4[k].any() for k in ("agent_reading", "agent_speech", "agent_read", "cell_record"))
        assert set(gen.public_params(p4)) == set(gen.public_params(pb)) and "rx_cond" not in gen.public_params(p4)


# ------------------------------------------------------------------ registered structural splits (4.2)
CHEM = ChemistryBudget(n_reactions=6)


def _rx(cfg, seed):
    return generate_chemistry(cfg, seed)


def test_no_split_is_exactly_the_law_generator():
    c = v4(chemistry=CHEM)
    for seed in range(6):
        chem = _rx(c, seed)
        a, info = mechsplit.generate_conditions(c, seed, chem)
        assert np.array_equal(a, law.generate(c, seed, chem["rx_reactants"].shape[0]))
        assert info["split_violations"] == 0


def test_salts_public_sealed_and_parts():
    assert mechsplit.salt_of("public:a") == mechsplit.salt_of("public:a") != mechsplit.salt_of("public:b")
    with pytest.raises(KeyError):
        mechsplit.salt_of("sealed:never-registered")
    mechsplit.register_salt("sealed:test", b"\x01" * 32)
    assert mechsplit.salt_of("sealed:test") == b"\x01" * 32
    parts = {mechsplit.part_of(b"salt", f"s{i}") for i in range(64)}
    assert parts == {"A", "B"}


def _forms(cfg, params, level):
    K = cfg.chemistry.n_species
    bc = np.asarray(params["rx_cond"])
    return {law.canonical(bc[r], K, level, law.roles_of(params, r, K) if level in ("shape", "exact") else None)
            for r in range(bc.shape[0]) if bc[r].any()}


@pytest.mark.parametrize("split_type", mechsplit.SPLIT_TYPES)
def test_split_pairs_meet_their_parts(split_type):
    base = v4(chemistry=CHEM)
    train, test = mechsplit.split_pair(base, split_type, ("public:s1", "public:s2"))
    seen = {"train": {}, "test": {}}
    for name, c in (("train", train), ("test", test)):
        for seed in range(6):
            p = gen.generate(c, seed if name == "train" else 1000 + seed)
            bad = mechsplit.violations(c, p)
            if p["rx_reactants"].shape[0] == 0:
                continue
            assert not bad, (name, seed, bad)
            for lv in law.LEVELS:
                seen[name].setdefault(lv, set()).update(_forms(c, p, lv))
    if split_type == "NOVEL-SKELETON":
        assert not seen["train"]["skeleton"] & seen["test"]["skeleton"]
    if split_type == "NOVEL-PARAM":
        assert not seen["train"]["exact"] & seen["test"]["exact"]
        assert all(mechsplit.part_of(mechsplit.salt_of("public:s1"), f) == "A" for f in seen["test"]["shape"])
    if split_type == "OOD-SIZE":
        assert law.budget_of(test).size_max == 16 and law.budget_of(train).size_max == 8
    if split_type == "SAME":
        assert train == test


def test_split_rejections_are_recorded_and_deterministic():
    c = mechsplit.split_pair(v4(chemistry=CHEM), "NOVEL-SKELETON")[1]
    chem = _rx(c, 4)
    a, info = mechsplit.generate_conditions(c, 4, chem)
    b, _ = mechsplit.generate_conditions(c, 4, chem)
    assert np.array_equal(a, b) and info["rejections"].get("split_skeleton", 0) > 0
    assert np.array_equal(gen.generate(c, 4)["rx_cond"], a)


def test_admission_rejects_split_violations():
    c = dataclasses.replace(v4(chemistry=CHEM), m4=M4Config(mech_split=(MechSplit("public:s1", "A", "skeleton"),)))
    p = gen.generate(c, 2)
    s0 = gen.initial_state(c, p, 2)
    other = mechsplit.split_pair(v4(chemistry=CHEM), "NOVEL-SKELETON")[1]       # part B conditions
    p_bad = dict(p, rx_cond=gen.generate(other, 2)["rx_cond"]) if p["rx_cond"].shape == \
        gen.generate(other, 2)["rx_cond"].shape else p
    if p_bad is not p and mechsplit.violations(c, p_bad):
        rep = gen.admit(c, p_bad, s0, ticks=50)
        assert not rep["checks"]["mech_split"] and "mech_split" in rep["reasons"]
    rep = gen.admit(c, p, s0, ticks=50)
    assert rep["checks"]["mech_split"]
