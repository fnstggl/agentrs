"""The identifiability gate (INTERFACE_CONTRACTS_v4 4.3, N13) and the Track D science relay on the reference v4
transition: MEASURE separates the true mechanism from k = 4 skeleton-matched alternatives, and INSCRIBE / READ carry
that information to an agent that never measured. Track D shows what the world affords; it is never evidence that
a learner does it."""
import numpy as np
import pytest

from crucible6 import gen, law
from crucible6.gen import identify
from crucible6.gen.families4 import FAMILIES4, family_config
from crucible6.law.evaluate import eval_tree
from crucible6.law.generator import _bank_args, probe_bank
from crucible6.ref.trackd4 import science_relay

CFG = family_config("M4-thermal")


@pytest.fixture(scope="module")
def gates():
    out = {}
    for seed in range(5):
        p = gen.generate(CFG, seed)
        s0 = gen.initial_state(CFG, p, seed)
        out[seed] = (p, s0, identify.identifiable(CFG, p, s0))
    return out


def test_alternatives_are_skeleton_matched_distinct_and_not_equivalent(gates):
    K = CFG.chemistry.n_species
    bank = probe_bank(K, *_bank_args(CFG)).astype(np.int64)
    n = 0
    for p, _, _ in gates.values():
        for r in identify.targets(CFG, p):
            truth = np.asarray(p["rx_cond"])[r]
            alts = identify.alternatives(CFG, p, r, 4)
            assert all(np.array_equal(a, b) for a, b in zip(alts, identify.alternatives(CFG, p, r, 4)))
            skel = law.canonical(truth, K, "skeleton")
            roles = law.roles_of(p, r, K)
            exact = {law.canonical(truth, K, "exact", roles)}
            vals = {eval_tree(law.decode(truth, K), bank).tobytes()}
            for a in alts:
                assert law.canonical(a, K, "skeleton") == skel
                e, v = law.canonical(a, K, "exact", roles), eval_tree(law.decode(a, K), bank).tobytes()
                assert e not in exact and v not in vals
                exact.add(e)
                vals.add(v)
                n += 1
    assert n >= 12


def test_gate_admits_identifiable_worlds_within_budget(gates):
    admitted = [s for s, (_, _, g) in gates.items() if g["ok"]]
    assert len(admitted) >= 3, {s: g.get("reason") for s, (_, _, g) in gates.items()}
    for s in admitted:
        g = gates[s][2]
        for t in g["targets"]:
            assert t["distinguished"] == 4 and t["ticks"] <= CFG.m4.ident_ticks and t["energy"] <= CFG.m4.ident_energy
            assert "program" not in str(t) and "heat <" not in str(t)          # reports carry no mechanism text
    rejected = [s for s, (_, _, g) in gates.items() if not g["ok"]]
    assert all(gates[s][2]["reason"] in ("not_identifiable", "no_conditioned_reaction") for s in rejected)
    p, s0, g = gates[admitted[0]]
    assert identify.identifiable(CFG, p, s0) == g                               # deterministic


def test_science_relay_carries_measurements_through_records(gates):
    """intact: the reader names the true program alone; without the record, or without MEASURE, it cannot."""
    admitted = [s for s, (_, _, g) in gates.items() if g["ok"]]
    for s in admitted:
        p, s0, g = gates[s]
        res = science_relay(CFG, p, s0, g, "intact")
        assert res["ok"] and res["identified"] and res["record_symbols"] > 0 and res["invariant_failures"] == 0, res
    for cond in ("no_record", "no_measure"):
        p, s0, g = gates[admitted[0]]
        res = science_relay(CFG, p, s0, g, cond)
        assert res["ok"] and not res["identified"] and res["matches"] == [] and res["invariant_failures"] == 0


def test_generate_admitted_applies_the_gate():
    params, state0, rep, seed = gen.generate_admitted(CFG, 1, max_tries=32, ticks=200)
    assert rep["checks"]["identifiable"] and rep["details"]["identifiability"]["ok"]
    assert all(name in FAMILIES4 for name in FAMILIES4) and family_config("M4-mixed").m4.ident_k == 4
