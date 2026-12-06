"""Counterfactual removal probe (INTERFACE_CONTRACTS_v2 6.4, ruling L10; acceptance E5) on the reference backend.

Machine states here are made by direct state edits (test fixtures, not construction evidence; construction from
loose matter by elementary actions is tested in test_artifacts_trackd.py).
"""
import json

import numpy as np
import pytest

from crucible6 import ref
from crucible6.artifacts import probe as pr
from crucible6.artifacts import ref_backend
from crucible6.artifacts.probe import loose_matter_placebo, probe_with_controls, removal, run_branches

pytest.importorskip("crucible6.ref.step2")

WIRE = [(5, x) for x in range(3, 8)]
CHAMBER = [(5, 8), (5, 9)]
PILE = [(8, 12), (8, 13), (9, 12), (9, 13)]


def _set_bond(s, a, b, v):
    from crucible6.gen.handmade import set_bond
    set_bond(s, a, b, v)


@pytest.fixture(scope="module")
def machine():
    from crucible6.artifacts.trackd.worlds import E, G, X, Y, designed_world
    cfg, params, state, _ = designed_world("base", H=12, W=16)
    s = {k: np.array(v, copy=True) for k, v in state.items()}
    s["cell_matter"][:] = 0
    for c in WIRE:
        s["cell_matter"][c][E] = 1
    for c in CHAMBER:
        s["cell_matter"][c][[E, X, Y]] = (1, 6, 6)
    for c in PILE:
        s["cell_matter"][c][G] = 2
    s["cell_matter"][1, 14][X] = 3                      # loose matter (placebo material)
    s["cell_matter"][2, 14][Y] = 3
    cells = WIRE + CHAMBER
    for a, b in zip(cells, cells[1:]):
        _set_bond(s, a, b, 2)
    for a, b in ((PILE[0], PILE[1]), (PILE[2], PILE[3]), (PILE[0], PILE[2]), (PILE[1], PILE[3])):
        _set_bond(s, a, b, 1)
    s["cell_mark"][PILE[0]] = 2
    s["agent_pos"][:] = [(5, 2), (4, 9)]
    s["agent_dir"][:] = [1, 2]
    be = ref_backend(cfg, params)
    sp = be.spec
    seq = np.zeros((40, 2), np.int32)
    seq[0:40:4, 0] = sp.a_activate
    seq[30:36, 1] = sp.a_grasp(4)                       # Z (product) from C2
    return be, s, seq


def _mask(cells, H=12, W=16):
    F = np.zeros((H, W), bool)
    for c in cells:
        F[c] = True
    return F


def test_unbond_removal_moves_bond_and_excitation_energy_to_the_probe_sink(machine):
    be, s, _ = machine
    s = {k: np.array(v, copy=True) for k, v in s.items()}
    s["cell_excite"][WIRE[2]] = 1                       # an excited cell in F (stores ex_energy)
    s["cell_heat"][WIRE[2]] += 10
    F = _mask(CHAMBER)
    b, sink = removal(be, s, F, "unbond")
    assert int(b["cell_bond"][5, 7, 0]) == 0            # the edge from F to outside is removed too
    assert int(b["cell_bond"][5, 6, 0]) == 2            # bonds not touching F stay
    assert sink["bond_units"] == 2 + 2 and sink["bond_energy"] == 4 * be.spec.bond_energy
    assert np.array_equal(b["cell_matter"], s["cell_matter"]) and np.array_equal(b["cell_heat"], s["cell_heat"])
    assert int(b["ledger_energy_out"]) == int(s["ledger_energy_out"]) + sink["total_energy"]
    rep = ref.invariants(be.cfg, be.params, s, b)
    assert rep["ok"], rep
    F2 = _mask([WIRE[2], PILE[0]])
    b2, sink2 = removal(be, s, F2, "unbond")
    assert sink2["excited_cells"] == 1 and sink2["excitation_energy"] == be.ex_energy
    assert int(b2["cell_excite"][WIRE[2]]) == 0 and int(b2["cell_mark"][PILE[0]]) == 0
    assert ref.invariants(be.cfg, be.params, s, b2)["ok"]
    assert not np.shares_memory(b2["cell_bond"], s["cell_bond"]) and int(s["cell_bond"][5, 7, 0]) == 2


def test_excise_removal_accounts_atoms_and_chemical_energy(machine):
    be, s, _ = machine
    F = _mask(CHAMBER)
    b, sink = removal(be, s, F, "excise")
    assert int(b["cell_matter"][F].sum()) == 0
    assert sink["matter_units"][2] == 12 and sink["matter_energy"] > 0
    assert np.array_equal(b["ledger_atoms_out"], s["ledger_atoms_out"] + np.asarray(sink["atoms"]))
    rep = ref.invariants(be.cfg, be.params, s, b)
    assert rep["ok"], rep


def test_null_removal_is_the_identity_and_shows_no_divergence(machine):
    be, s, seq = machine
    b, sink = removal(be, s, np.zeros((12, 16), bool), "unbond")
    assert all(np.array_equal(b[k], s[k]) for k in s) and sink["total_energy"] == 0
    rep = run_branches(be, s, np.zeros((12, 16), bool), "unbond", 40, seq)
    assert all(v is None for v in rep["first_divergence"].values()) and not rep["functional"]
    assert rep["invariants"]["factual"] and rep["invariants"]["counterfactual"]


def test_machine_is_functional_inert_pile_and_loose_matter_are_not(machine):
    be, s, seq = machine
    F = _mask(WIRE + CHAMBER)
    rep = probe_with_controls(be, s, F, seq, 40, placebo=_mask(PILE), placebo_kind="inert_artifact")
    assert rep["verdict"] == "functional" and rep["functional"] and rep["invariants_ok"]
    t = rep["test"]
    assert t["first_divergence"]["O2"] is not None and t["first_divergence"]["O2"] <= 10
    assert t["effects"]["reactions_factual"] >= 8 and t["effects"]["reactions_counterfactual"] == 0
    assert t["first_divergence"]["O1"] is not None             # agent 1 harvests product only in A
    assert rep["controls"]["null"]["ok"] and rep["controls"]["placebo"]["ok"]
    assert rep["controls"]["placebo"]["report"]["probe_sink"]["bond_units"] == 4
    lm = run_branches(be, s, loose_matter_placebo(s, F), "excise", 40, seq)
    assert lm["footprint_cells"] == 2 and not lm["functional"]
    json.loads(pr.to_json(rep))                                 # JSON-serialisable
    c = pr.compact(rep)
    assert c["verdict"] == "functional" and c["placebo"]["kind"] == "inert_artifact"


def test_part_footprints_wire_and_chamber_are_each_functional(machine):
    be, s, seq = machine
    for cells in (WIRE, CHAMBER):
        rep = run_branches(be, s, _mask(cells), "unbond", 40, seq)
        assert rep["functional"], cells


def test_a_functional_placebo_invalidates_the_verdict(machine):
    be, s, seq = machine
    rep = probe_with_controls(be, s, _mask(WIRE + CHAMBER), seq, 40, placebo=_mask(CHAMBER))
    assert rep["verdict"] == "invalid_controls" and not rep["functional"]


def test_closed_loop_policy_factory(machine):
    be, s, seq = machine
    sp = be.spec

    def factory():
        def policy(state):
            k = int(state["tick"]) - int(s["tick"])
            return seq[k]
        return policy
    rep = run_branches(be, s, _mask(WIRE + CHAMBER), "unbond", 40, policy_factory=factory)
    assert rep["actions"] == "closed_loop" and rep["functional"]
    with pytest.raises(ValueError):
        run_branches(be, s, _mask(WIRE), "unbond", 40, np.zeros((39, sp.A), np.int32))


def test_loose_matter_placebo_picks_only_loose_cells_far_from_F(machine):
    _, s, _ = machine
    F = _mask(WIRE + CHAMBER)
    P = loose_matter_placebo(s, F)
    assert P.sum() == 2 and P[1, 14] and P[2, 14]            # bonded/marked cells are never picked
    assert not (P & F).any()


# ---------------------------------------------------------------------------------------------- kernel store (v1)
def test_store_probe_open_loop_on_recorded_actions_and_branch_recording(tmp_path):
    from crucible6.gen.handmade import tiny_config, tiny_params, tiny_state
    from crucible6.kernel import RunStore, run
    from crucible6.schema import a_grasp
    cfg = tiny_config(H=5, W=5, n_agents=1)
    params = tiny_params(cfg, [[1, 0], [0, 1], [1, 1]], mu=[10, 10, 30])
    matter = np.zeros((5, 5, 3), np.int32)
    matter[1, 2, 0] = 5
    matter[4, 4, 1] = 2
    state0 = tiny_state(cfg, matter=matter, agents=[{"pos": (2, 2), "dir": 0, "energy": 200}])
    store = RunStore(tmp_path / "store", durable=False)
    run(cfg, 0, lambda st: np.array([a_grasp(cfg, 0)], np.int32), 12, store, checkpoint_every=6, params=params,
        state0=state0, trace_level=1)
    sha0 = store.checkpoints()[0]["state_sha"]
    F = np.zeros((5, 5), bool)
    F[1, 2] = True
    rep = pr.run(store, sha0, F, "excise", horizon=10, record=True, tag="g")
    assert rep["verdict"] == "functional" and rep["test"]["first_divergence"]["O1"] == 1
    assert rep["controls"]["placebo"]["kind"] == "loose_matter" and rep["controls"]["placebo"]["footprint_cells"] == 1
    br = rep["store"]["branches"]
    cf = RunStore(tmp_path / "store", br["run_ids"]["counterfactual"], durable=False)
    meta = cf.manifest["meta"]["probe"]
    assert meta["probe_sink"]["matter_units"][0] == 5 and meta["parent"]["sha"] == sha0
    cf.verify()
    fa = RunStore(tmp_path / "store", br["run_ids"]["factual"], durable=False)
    fa.verify()
    assert int(fa.load(br["factual"]["final_sha"])["agent_carry"][0, 0]) == 5
    assert int(cf.load(br["counterfactual"]["final_sha"])["agent_carry"][0, 0]) == 0
    with pytest.raises(Exception):
        pr.run(store, sha0, F, "excise", horizon=50)          # the log does not reach t0 + 50


def test_relocate_conserves_material_and_scatters_it_onto_isolated_cells(machine):
    be, s, seq = machine
    F = _mask(WIRE + CHAMBER)
    b, sink = removal(be, s, F, "relocate")
    dumps = [tuple(d) for d in sink["dump_cells"]]
    assert len(dumps) == len(WIRE + CHAMBER) and not any(F[d] for d in dumps)
    assert int(b["cell_matter"][F].sum()) == 0 and int(b["cell_bond"].sum()) == int(s["cell_bond"].sum()) - 12
    assert np.array_equal(b["cell_matter"].sum((0, 1)), s["cell_matter"].sum((0, 1)))     # material kept
    for i, d in enumerate(dumps):
        for e in dumps[i + 1:]:
            assert abs(d[0] - e[0]) + abs(d[1] - e[1]) > 2                                 # no two dumps touch
    assert sink["matter_energy"] == 0 and ref.invariants(be.cfg, be.params, s, b)["ok"]
    rep = run_branches(be, s, F, "relocate", 40, seq)
    assert rep["functional"] and rep["invariants"]["counterfactual"]
