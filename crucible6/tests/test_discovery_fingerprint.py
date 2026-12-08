"""WS-DX: mechanism fingerprints and novelty (protocol section 5). The same law rediscovered in another location or
world, or a rearranged / relabelled structure, keeps its law key; different mechanisms get different keys; a
fingerprint can never carry a location or identity field."""
import numpy as np
import pytest

from crucible6 import gen
from crucible6.config import WorldConfig
from crucible6.discovery import mechanism_fingerprint as MF
from crucible6.discovery import novelty as NV
from crucible6.discovery import worlds as WD
from crucible6.discovery.registry import Registry, discovery_id, make_record


@pytest.fixture(scope="module")
def two_worlds():
    cfg = WorldConfig()
    out = []
    for seed in (123457, 987651):
        p = gen.generate(cfg, seed)
        out.append((p, gen.initial_state(cfg, p, seed)))
    return cfg, out


def _exo(p):
    de = np.asarray(p["rx_delta_e"])
    return [int(r) for r in np.flatnonzero(de > 0)]


def test_same_law_in_another_world_has_the_same_law_key(two_worlds):
    cfg, ws = two_worlds
    keys = {MF.agent_reaction_intake(p, r)["law_key"] for p, _ in ws for r in _exo(p)}
    assert len(keys) == 1                         # every exothermic agent REACT in every world: one law


def test_relabelled_species_keep_law_and_instance_keys(two_worlds):
    cfg, ws = two_worlds
    p, s = ws[0]
    perm = np.array([3, 5, 0, 1, 4, 2])
    p2, s2 = WD.relabel_species(cfg, p, s, perm)
    for r in range(np.asarray(p["rx_reactants"]).shape[0]):
        a, b = MF.agent_reaction_intake(p, r), MF.agent_reaction_intake(p2, r)
        assert a["law_key"] == b["law_key"] and a["instance_key"] == b["instance_key"]
        c, d = MF.cell_transformation(cfg, p, r), MF.cell_transformation(cfg, p2, r)
        assert c["instance_key"] == d["instance_key"]
    # relabelling is consistent: the carried species of agent 0 moves to its new index
    assert np.array_equal(np.asarray(s2["cell_matter"])[..., perm], np.asarray(s["cell_matter"]))


def test_location_changes_do_not_change_any_fingerprint(two_worlds):
    cfg, ws = two_worlds
    p, s = ws[0]
    p2, s2 = WD.redraw_agents(cfg, p, s, np.random.default_rng(1))
    assert not np.array_equal(np.asarray(s2["agent_pos"]), np.asarray(s["agent_pos"]))
    for r in range(np.asarray(p["rx_reactants"]).shape[0]):
        assert MF.agent_reaction_intake(p, r) == MF.agent_reaction_intake(p2, r)


def test_different_mechanisms_have_different_keys(two_worlds):
    cfg, ws = two_worlds
    p, _ = ws[0]
    r = _exo(p)[0]
    keys = {MF.agent_reaction_intake(p, r)["law_key"], MF.agent_transformation(p, r)["law_key"],
            MF.cell_transformation(cfg, p, r)["law_key"], MF.action_effect("GRASP", "agent_carry:+")["law_key"],
            MF.action_effect("MOVE", "position")["law_key"],
            MF.functional_structure("matter_cache", "release_then_grasp")["law_key"]}
    assert len(keys) == 6
    comb = MF.combination([MF.action_effect("GRASP", "success"), MF.agent_reaction_intake(p, r)], "agent_energy:+")
    assert comb["law_key"] not in keys and comb["law"]["parts"]


def test_instance_keys_distinguish_reaction_classes_but_not_laws(two_worlds):
    cfg, ws = two_worlds
    fps = [MF.agent_reaction_intake(p, r) for p, _ in ws for r in _exo(p)]
    assert len({f["law_key"] for f in fps}) == 1
    assert len({f["instance_key"] for f in fps}) > 1


def test_fingerprints_refuse_location_and_identity_fields():
    for bad in ({"pos": [3, 4]}, {"world": "w1"}, {"seed": 5}, {"tick": 9}, {"index": 2}, {"inner": {"x": 1}}):
        with pytest.raises(ValueError):
            MF.make("transformation", "cell_reaction", ["heat"], ["cell_matter:rewrite"], structure=bad)


def test_action_classes_cover_every_v1_action():
    cfg = WorldConfig()
    from crucible6 import schema
    cls = [MF.action_class(cfg, a) for a in range(schema.n_actions(cfg))]
    assert cls[0] == "WAIT" and cls[1] == "MOVE" and cls[2] == cls[3] == "TURN"
    assert cls[schema.a_react(cfg)] == "REACT" and cls[schema.a_heat(cfg)] == "APPLY_HEAT"
    assert "OTHER" not in cls


def _verified(fp, learner="L", lvl="D3", parents=()):
    return make_record(discovery_id=discovery_id("disc", learner, fp["law_key"], lvl), learner_id=learner,
                       architecture_commit="x", discovery_level=lvl, fingerprint=fp, checkpoint_hash="h",
                       evaluation_seed_commitment="c", record_type="verified",
                       verification={"verdict": "VERIFIED", "checks": {"reproducibility": "PASS"}},
                       verification_status="verified", parent_discovery_ids=list(parents))


def test_novelty_dedups_by_law(tmp_path, two_worlds):
    cfg, ws = two_worlds
    (p, _), (q, _) = ws
    reg = Registry(tmp_path / "reg")
    a = MF.agent_reaction_intake(p, _exo(p)[0])
    reg.append_verified(_verified(a))
    same_law_elsewhere = MF.agent_reaction_intake(q, _exo(q)[0])
    r = NV.assess(same_law_elsewhere, reg, "L")
    assert r["status"] == "DUPLICATE" and r["duplicate_of"]
    assert NV.assess(MF.action_effect("GRASP", "agent_carry:+"), reg, "L")["status"] == "NEW"
    assert NV.assess(same_law_elsewhere, reg, "another learner")["status"] == "NEW"
    assert NV.unique_discoveries(reg.verified()) == 1
