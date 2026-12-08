"""WS-DX: the untargeted candidate detector (protocol section 6) on synthetic evaluator-side trajectory records and on
a real rollout. Candidates are hypotheses only; the detector reads only trajectory records."""
import dataclasses
import json

import numpy as np
import pytest

from crucible6 import gen, schema
from crucible6.config import WorldConfig
from crucible6.discovery import candidate_detector as CD
from crucible6.discovery import mechanism_fingerprint as MF
from crucible6.discovery import trajectory as TR
from crucible6.discovery.rollout import REC_KEYS, WORLD_KEYS


@pytest.fixture(scope="module")
def worlds():
    cfg = WorldConfig()
    ps = [gen.generate(cfg, s) for s in (55501, 55502, 55503)]
    return cfg, ps


def blank(cfg, ps, T=40, A=2):
    B = len(ps)
    R = max(np.asarray(p["rx_reactants"]).shape[0] for p in ps)
    z = lambda dt=np.int32: np.zeros((T, B, A), dt)          # noqa: E731
    rec = {"actions": z(), "valid": np.ones((T, B, A), bool), "ok": z(np.int8), "credited": z(),
           "r_star": np.full((T, B, A), -1, np.int16), "react_tried": np.zeros((T, B, A), bool), "denergy": z(),
           "energy": z() + 300, "pos": np.zeros((T, B, A, 2), np.int16) + 5, "dir": z(np.int8),
           "carry_units": z(np.int16), "obs_proj": np.zeros((T, B, A, 2))}
    rec["pos"][:, :, 1, 1] = 9
    world = {"rx_cell": np.zeros((T, B, R), np.int32), "rx_agent": np.zeros((T, B, R), np.int32)}
    header = {"schema": TR.TRAJ_SCHEMA, "run_id": "synthetic", "learner_id": "L", "checkpoint": {"id": "c1",
              "transitions": 1000}, "source": "evaluation", "exact_transitions": False,
              "aliases": [f"w{b}" for b in range(B)], "cfg": json.loads(cfg.to_json())}
    return TR.TrajectoryRecord(header, rec, world, ps, cfg)


def _exo(p):
    return int(np.flatnonzero(np.asarray(p["rx_delta_e"]) > 0)[0])


def put_react(tr, t, b, a, credit=10):
    r = _exo(tr.params[b])
    tr.rec["actions"][t, b, a] = schema.a_react(tr.cfg)
    tr.rec["react_tried"][t, b, a] = True
    tr.rec["ok"][t, b, a] = 1
    tr.rec["credited"][t, b, a] = credit
    tr.rec["r_star"][t, b, a] = r
    tr.world["rx_agent"][t, b, r] += 1


def test_records_carry_event_provenance_only():
    assert set(REC_KEYS) == {"actions", "valid", "ok", "credited", "r_star", "react_tried", "denergy", "energy", "pos",
                             "dir", "carry_units", "obs_proj"}
    assert set(WORLD_KEYS) == {"rx_cell", "rx_agent"}
    forbidden = {"hidden", "logits", "logp", "value", "loss", "params", "reward"}
    assert not forbidden & set(REC_KEYS)


def test_single_positive_react_is_a_D0_candidate_only(worlds):
    cfg, ps = worlds
    tr = blank(cfg, ps)
    put_react(tr, 5, 0, 0)
    c = [x for x in CD.CandidateDetector(cfg).observe(tr) if x.kind == "resource_acquisition"]
    assert len(c) == 1 and c[0].proposed_level == "D0" and not c[0].evidence["repeated"]
    assert c[0].first_occurrence["tick"] == 5 and c[0].first_occurrence["exact_transition"] is None
    assert c[0].law_key == MF.agent_reaction_intake(ps[0], _exo(ps[0]))["law_key"]


def test_repeated_acquisition_is_proposed_for_D3_and_transformations_for_D0(worlds):
    cfg, ps = worlds
    tr = blank(cfg, ps)
    for t in (3, 9, 15):
        for b in (0, 1):
            put_react(tr, t, b, t % 2)
    det = CD.CandidateDetector(cfg)
    cands = det.observe(tr)
    ra = [x for x in cands if x.kind == "resource_acquisition"]
    assert len(ra) == 1 and ra[0].proposed_level == "D3" and ra[0].evidence["positive_events"] == 6
    tf = [x for x in cands if x.kind == "transformation"]
    assert tf and all(x.proposed_level == "D0" for x in tf)
    # seen again: no longer new in this learner's history
    again = [x for x in det.observe(tr) if x.kind == "resource_acquisition"]
    assert not again[0].new_in_history


def test_action_effect_relationship_needs_lift_and_repetition(worlds):
    cfg, ps = worlds
    tr = blank(cfg, ps, T=60)
    g = schema.a_grasp(cfg, 0)
    rng = np.random.default_rng(0)
    tr.rec["actions"][:] = rng.choice([0, 1, 2], size=tr.rec["actions"].shape)
    for t in range(0, 58, 4):
        for b in range(3):
            tr.rec["actions"][t, b, 0] = g
            tr.rec["carry_units"][t + 1:, b, 0] += 1
    c = [x for x in CD.CandidateDetector(cfg).observe(tr) if x.kind == "action_effect"]
    labels = {x.fingerprint["law"]["rule"] + "->" + x.fingerprint["law"]["effect"][0] for x in c}
    assert "action:GRASP->agent_carry:+" in labels
    assert not any(lbl.startswith("action:WAIT->agent_carry") for lbl in labels)
    g = next(x for x in c if x.fingerprint["law"]["rule"] == "action:GRASP")
    # C6-SCI-3: the pooled actor-tick p is screening only; the world-level sign test is reported beside it
    assert g.evidence["p_pooled_is"].startswith("screening") and g.evidence["worlds_tested"] == 3
    assert g.evidence["worlds_positive"] == 3 and abs(g.evidence["p_world_sign"] - 0.125) < 1e-12


def test_persistent_cache_structure(worlds):
    cfg, ps = worlds
    tr = blank(cfg, ps, T=80)
    rel, gr = schema.a_release(cfg, 0), schema.a_grasp(cfg, 0)
    for b in range(2):
        for k, t0 in enumerate((2, 30)):
            tr.rec["actions"][t0, b, 0] = rel
            tr.rec["ok"][t0, b, 0] = 1
            tr.rec["pos"][t0, b, 0] = (5, 5 + k)
            tr.rec["actions"][t0 + 20, b, 1] = gr
            tr.rec["ok"][t0 + 20, b, 1] = 1
            tr.rec["pos"][t0 + 20, b, 1] = (5, 5 + k)          # same heading 0: same front cell
            tr.rec["actions"][t0 + 21, b, 0] = gr
            tr.rec["ok"][t0 + 21, b, 0] = 1
            tr.rec["pos"][t0 + 21, b, 0] = (7, 7)
    s = [x for x in CD.CandidateDetector(cfg, CD.DetectorConfig(n_min_events=3)).observe(tr) if x.kind == "structure"]
    assert len(s) == 1 and s[0].evidence["reuse_events"] == 4 and s[0].proposed_level == "D5"


def test_change_point_marks_the_interval_where_a_phenomenon_became_frequent(worlds):
    cfg, ps = worlds
    recs = []
    for i, n in enumerate([0, 1, 0, 1, 8, 9, 10]):
        tr = blank(cfg, ps)
        tr.header = dict(tr.header, checkpoint={"id": f"c{i}", "transitions": 1000 * 3 ** i})
        for j in range(n):
            put_react(tr, 2 + 3 * j, j % 3, j % 2)
        recs.append(tr)
    out = CD.CandidateDetector(cfg).observe_stream(recs)
    law = MF.agent_reaction_intake(ps[0], _exo(ps[0]))["law_key"]
    cp = out["change_points"][law]
    assert cp["first_increase_record"] == 4
    assert cp["interval"]["after"]["id"] == "c3" and cp["interval"]["by"]["id"] == "c4"


def test_detector_on_a_real_rollout_proposes_the_intake_law():
    from crucible6.discovery import reference_policies as RP
    from crucible6.discovery import rollout as RO
    from crucible6.discovery import worlds as WD
    from crucible6.env import ladder
    cfg = WorldConfig()
    P, S = [], []
    for seed in range(4_100_000, 4_100_200):
        p = gen.generate(cfg, seed)
        s = gen.initial_state(cfg, p, seed)
        if ladder.matches(1, cfg, p, s):
            P.append(p)
            S.append(s)
        if len(P) == 3:
            break
    ws = WD.from_worlds(cfg, P, S, "det-test")
    ep = RO.run_episode(cfg, RP.PrivilegedForager(cfg), {}, ws, RO.policy_key("det-test"), T=96)
    assert ep.checks["credit_mismatch"] == 0
    tr = TR.from_episode(ep, ws, "det-test", "trackD", None)
    cands = CD.CandidateDetector(cfg).observe(tr)
    ra = [c for c in cands if c.kind == "resource_acquisition"]
    assert ra and ra[0].law_key == MF.agent_reaction_intake(P[0], 0)["law_key"]
    assert ra[0].proposed_level == "D3"
    moved = WD.variant_set(WD.variant_set(ws, "species_relabel", 1), "agent_redraw", 1)
    ep2 = RO.run_episode(cfg, RP.PrivilegedForager(cfg), {}, moved, RO.policy_key("det-test"), T=96)
    ra2 = [c for c in CD.CandidateDetector(cfg).observe(TR.from_episode(ep2, moved, "m", "trackD", None))
           if c.kind == "resource_acquisition"]
    assert ra2 and ra2[0].law_key == ra[0].law_key                    # rediscovered elsewhere: the same law


def test_trajectory_records_roundtrip(tmp_path, worlds):
    cfg, ps = worlds
    tr = blank(cfg, ps)
    put_react(tr, 1, 1, 1)
    d = TR.save(tr, tmp_path / "rec")
    tr2 = TR.load(d)
    assert tr2.header["run_id"] == "synthetic"
    for k in tr.rec:
        assert np.array_equal(tr.rec[k], tr2.rec[k])
    assert dataclasses.asdict(tr2.cfg) == dataclasses.asdict(cfg)
