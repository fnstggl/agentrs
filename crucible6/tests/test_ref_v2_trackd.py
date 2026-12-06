"""Track D constructions on the reference backend (contract v2 + rulings), reproducing the M2 prototypes
(docs/research/M2_PROTOTYPES excitation_results.json / machine_results.json): scripted builders use only elementary
actions; every tick passes the v2 invariants. Constructibility evidence only, never learning evidence."""
import numpy as np
import pytest

from crucible6.ref import trackd as td


@pytest.fixture(scope="module")
def circuits():
    return td.build_circuits(ex_refractory=2)


def test_circuits_are_built_from_loose_matter_with_elementary_actions(circuits):
    w, _ = circuits
    assert int(w.st["tick"]) - 5 == 743 and w.n_actions_taken == 743           # prototype: 743 ticks / actions
    assert int(w.st["cell_bond"].sum()) == 138 and int((w.st["cell_matter"].sum(-1) > 0).sum()) == 74
    assert not w.inv_fail


def test_wire_carries_a_unidirectional_pulse_at_one_cell_per_tick(circuits):
    w, spec = circuits
    r = td.wire_test(w, spec["wire"])
    assert r["one_cell_per_tick"] and r["single_pulse"] and r["invariant_failures"] == 0


@pytest.mark.parametrize("gate", ["AND", "OR", "ANDNOT"])
def test_threshold_gate_truth_tables(circuits, gate):
    w, spec = circuits
    r = td.gate_table(w, spec["gates"][gate])
    assert r["table"] == td.GATE_EXPECT[gate] and r["invariant_failures"] == 0


@pytest.mark.parametrize("refractory,works", [(1, True), (2, True), (3, False)])
def test_latch_works_iff_the_ring_outlasts_the_refractory_period(circuits, refractory, works):
    w, spec = circuits
    r = td.latch_test(w, spec["latch"], refractory)
    assert r["latch_works"] == works and r["invariant_failures"] == 0
    if works:                                   # prototype: 7 output pulses after each SET, none after RESET
        assert (r["before_set"], r["after_set"], r["after_reset"], r["after_set2"], r["after_reset2"]) == \
            (0, 7, 0, 7, 0)


def test_activated_machine_converts_matter_and_removing_its_arrangement_stops_it():
    w, info = td.build_machine()
    assert int(w.st["tick"]) == 250 and not w.inv_fail
    assert info["pushes"]["pile_east"]["ok"] == 1 and info["pushes"]["pile_east"]["work_energy"] == 19
    assert info["pushes"]["pile_east"]["pile_cells"] == [(14, 21), (14, 22), (15, 21), (15, 22)]
    assert info["pushes"]["pile_into_obstacle"]["ok"] == 0 and info["pushes"]["machine_too_large"]["ok"] == 0
    seq = td.machine_sequence(w.cfg)
    C1, C2 = info["chamber"]

    def run(world, actions):
        rx = 0
        for a in actions:
            rx += int(world.tick(a)["rx_cell_count"][0])
        assert not world.inv_fail
        return rx, world
    rx, f = run(w.fork(), seq)
    assert rx == 12 and int(f.st["cell_matter"][C1][td.Z] + f.st["cell_matter"][C2][td.Z]) == 6
    assert int(f.st["agent_carry"][1][td.Z]) == 6
    rx_idle, idle = run(w.fork(), [[0, 0]] * len(seq))
    assert rx_idle == 0 and max(int(idle.st["cell_heat"][C1]), int(idle.st["cell_heat"][C2])) == 84
    F = np.zeros((w.cfg.height, w.cfg.width), bool)
    for c in info["wire"] + info["chamber"]:
        F[c] = True
    rx_cf, _ = run(td.World(w.cfg, w.P, td.unbond(w.cfg, w.P, w.st, F)), seq)
    assert rx_cf == 0                                                        # unbonded machine: no conversions
    Fp = np.zeros_like(F)
    for c in [(14, 21), (14, 22), (15, 21), (15, 22)]:
        Fp[c] = True
    rx_pl, _ = run(td.World(w.cfg, w.P, td.unbond(w.cfg, w.P, w.st, Fp)), seq)
    assert rx_pl == 12                                                       # inert placebo: no effect
