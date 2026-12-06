"""v2 worlds: exact conservation (INTERFACE_CONTRACTS_v2 3.9, E2) over generated worlds under a construction-biased
random action mix, and the section 0 reduction property (v2 with layers off, or with inert species, reproduces v1).

The reduction holds up to ruling L14 (REACT picks the most specific reaction in v2 worlds, the first in v1 worlds):
the exact comparison either excludes REACT or compares against the v1 transition with the L14 choice substituted.
"""
import dataclasses
import importlib

import numpy as np

from crucible6 import gen, ref, schema
from crucible6.config import ChemistryBudget, M2Config, WorldConfig

TICKS = 500
v1mod = importlib.import_module("crucible6.ref.step")

DEFAULT2 = WorldConfig(m2=M2Config())
DENSE2 = WorldConfig(height=12, width=12, n_agents=6, solid_mass=200, deposit_fraction=0.3,
                       chemistry=dataclasses.replace(ChemistryBudget(), p_catalysed=0.5), m2=M2Config())
WORLDS = [(DEFAULT2, s) for s in (31, 32, 33, 34, 35)] + [(DENSE2, s) for s in (41, 42, 43, 44, 45, 46)]


def construction_actions(cfg, r):
    """Mix: RELEASE 22%, ATTACH 18%, DETACH 4%, PUSH 8%, ACTIVATE 10%, MARK 5%, MOVE 12%, TURN 8%, rest uniform."""
    K, A = cfg.chemistry.n_species, cfg.n_agents
    out = np.empty(A, np.int64)
    for i in range(A):
        u = r.random()
        if u < 0.22:
            out[i] = schema.a_release(cfg, int(r.integers(K)))
        elif u < 0.40:
            out[i] = schema.a_attach(cfg, int(r.integers(3)))
        elif u < 0.44:
            out[i] = schema.a_detach(cfg, int(r.integers(3)))
        elif u < 0.52:
            out[i] = schema.a_push(cfg)
        elif u < 0.62:
            out[i] = schema.a_activate(cfg)
        elif u < 0.67:
            out[i] = schema.a_mark(cfg, int(r.integers(cfg.m2.n_marks + 1)))
        elif u < 0.79:
            out[i] = schema.A_MOVE
        elif u < 0.87:
            out[i] = int(r.integers(2, 4))
        else:
            out[i] = int(r.integers(schema.n_actions(cfg)))
    return out.astype(np.int32)


def test_exact_v2_conservation_over_generated_worlds():
    cov = {k: 0 for k in ("ATTACH", "DETACH", "PUSH", "ACTIVATE", "MARK", "REACT", "fired", "bond_units_broken",
                          "deaths", "push_multi_cell", "ex_sensitive_rx", "ticks")}
    for wi, (cfg, seed) in enumerate(WORLDS):
        p = gen.generate(cfg, seed)
        s0 = gen.initial_state(cfg, p, seed)
        s0 = dict(s0, agent_carry=np.full_like(s0["agent_carry"], 3),
                  agent_energy=np.full_like(s0["agent_energy"], 220))
        r = np.random.default_rng(500 + wi)
        sens = p["rx_ex_drop"] > 0
        s = s0
        for _ in range(TICKS):
            a = construction_actions(cfg, r)
            s1, ev = ref.step(cfg, p, s, a)
            rep = ref.invariants(cfg, p, s0, s1)
            assert rep["ok"], (cfg.height, seed, int(s1["tick"]), rep)
            for i in range(cfg.n_agents):
                kind = schema.decode_action(cfg, int(a[i]))[0]
                if ev["ok"][i] and kind in cov:
                    cov[kind] += 1
                if kind == "PUSH" and ev["ok"][i] and int(ev["push_mass"][i]) > 0:
                    moved = int((ev["origin"] >= 0).sum() - (ev["origin"] == np.arange(ev["origin"].size).reshape(
                        ev["origin"].shape)).sum())
                    cov["push_multi_cell"] += int(moved > 1)
            cov["fired"] += int(ev["ex_fired"])
            cov["bond_units_broken"] += int(ev["bond_units_broken"])
            cov["deaths"] += int(ev["died"].sum())
            cov["ex_sensitive_rx"] += int(ev["rx_cell_count"][sens].sum())
            cov["ticks"] += 1
            s = s1
    print("v2 coverage:", cov)
    assert cov["ticks"] >= 10 * TICKS
    for k in ("ATTACH", "DETACH", "PUSH", "ACTIVATE", "MARK", "REACT", "fired", "bond_units_broken", "deaths",
              "push_multi_cell", "ex_sensitive_rx"):
        assert cov[k] > 0, (k, cov)


# ------------------------------------------------------------------ reduction property (section 0)

def _specific_v1_action(w, params, i, a, signal_next, rx_agent_count):
    kind, arg = v1mod.decode_action(w.cfg, a)
    if not v1mod.charge(w, i, schema.action_cost(w.cfg, a)):
        return 0
    return v1mod.v1_effect(w, params, i, kind, arg, signal_next, rx_agent_count, "specific")


def _reduction_run(cfg1, cfg2, seed, monkeypatch, with_react, inert=False, ticks=300):
    p1, p2 = gen.generate(cfg1, seed), gen.generate(cfg2, seed)
    for k in p1:
        assert np.array_equal(p1[k], p2[k]), k
    if inert:
        for k in schema.V2_SPECIES_PARAMS:
            p2[k] = np.zeros_like(p2[k])
    assert not np.asarray(p2["rx_cond"]).any()                         # reduction configs carry no conditions
    s1, s2 = gen.initial_state(cfg1, p1, seed), gen.initial_state(cfg2, p2, seed)
    for k in s1:
        assert np.array_equal(s1[k], s2[k]), k
    stock = np.full_like(s1["agent_carry"], 2)
    s1, s2 = dict(s1, agent_carry=stock), dict(s2, agent_carry=stock.copy())
    if with_react:
        monkeypatch.setattr(v1mod, "_agent_action", _specific_v1_action)
    r = np.random.default_rng(seed)
    n_v1 = schema.n_actions(cfg1)
    for _ in range(ticks):
        a = r.integers(0, n_v1, cfg1.n_agents).astype(np.int32)
        if not with_react:
            a = np.where(a == schema.a_react(cfg1), schema.A_WAIT, a).astype(np.int32)
        s1, e1 = v1mod.step_v1(cfg1, p1, s1, a)
        s2, e2 = ref.step(cfg2, p2, s2, a)
        for k in s1:
            assert np.array_equal(s1[k], s2[k]) and s1[k].dtype == s2[k].dtype, (k, int(s1["tick"]))
        for k in e1:
            assert np.array_equal(e1[k], e2[k]), k
        assert not s2["cell_bond"].any() and not s2["cell_excite"].any() and not s2["cell_mark"].any()


def test_reduction_layers_off_equals_v1_without_react(monkeypatch):
    cfg1 = WorldConfig()
    cfg2 = WorldConfig(m2=M2Config.all_off())
    for seed in (1, 2, 3):
        _reduction_run(cfg1, cfg2, seed, monkeypatch, with_react=False)


def test_reduction_layers_off_equals_v1_with_l14_react(monkeypatch):
    cfg1 = WorldConfig(height=12, width=12, n_agents=6)
    cfg2 = WorldConfig(height=12, width=12, n_agents=6, m2=M2Config.all_off())
    for seed in (4, 5, 6):
        _reduction_run(cfg1, cfg2, seed, monkeypatch, with_react=True)


def test_reduction_layers_on_with_inert_species_equals_v1(monkeypatch):
    cfg1 = WorldConfig(height=12, width=12, n_agents=6)
    cfg2 = WorldConfig(height=12, width=12, n_agents=6, m2=M2Config(law_conditions=False))   # v2.1 1.1
    for seed in (7, 8):
        _reduction_run(cfg1, cfg2, seed, monkeypatch, with_react=True, inert=True)


def test_v1_config_with_m2_none_is_still_v1():
    cfg = WorldConfig(m2=None)
    assert cfg.to_json() == WorldConfig().to_json() and cfg.spec_hash(5) == WorldConfig().spec_hash(5)
    assert schema.state_fields(cfg) == schema.state_fields(cfg)
    p = gen.generate(cfg, 3)
    s0 = gen.initial_state(cfg, p, 3)
    a = np.zeros(cfg.n_agents, np.int32)
    s1, e1 = ref.step(cfg, p, s0, a)
    s2, e2 = ref.step(WorldConfig(), gen.generate(WorldConfig(), 3), gen.initial_state(WorldConfig(), p, 3), a)
    assert all(np.array_equal(s1[k], s2[k]) for k in s1) and set(e1) == set(e2)
