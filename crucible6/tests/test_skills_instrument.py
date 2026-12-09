"""WS-SK: the skill-verification instrument (crucible6.skills; docs/SKILLS.md): segments, effect predicates, matched
placebo windows, interventions, the verifier on small calibration cases, records for G10 / G11. Software evidence
only: a verified scripted skill is a calibration reference, never evidence about a learner."""
import json

import numpy as np
import pytest

from crucible6.skills import effects as FX
from crucible6.skills import segments as SG
from crucible6.skills.protocol import PREDICATES, SKILL_PROTOCOL, protocol_sha256

P = {p: i for i, p in enumerate(PREDICATES)}


# ------------------------------------------------------------------------------------------------ pure functions
def test_explicit_segments_boundaries_started_and_switch_end():
    T, B, A = 8, 1, 2
    lab = np.zeros((T, B, A, 1), np.int64)
    lab[:, 0, 0, 0] = [0, 0, 1, 1, 1, 0, 0, 0]
    lab[:, 0, 1, 0] = [2, 2, 2, 2, 2, 2, 2, 2]
    st = np.zeros_like(lab, bool)
    st[4, 0, 1, 0] = True                        # agent 1 re-chooses label 2 at tick 4: a new execution
    valid = np.ones((T, B, A), bool)
    valid[6:, 0, 0] = False                       # agent 0 dies after tick 5
    segs = SG.explicit_segments(lab, st, valid, 0)
    s0 = segs[0]
    assert list(zip(s0["b"], s0["a"], s0["t0"], s0["t1"])) == [(0, 0, 0, 1), (0, 0, 5, 5)]
    assert list(s0["switch_end"]) == [True, False]                 # the second ends at death
    s2 = segs[2]
    assert list(zip(s2["t0"], s2["t1"], s2["switch_end"])) == [(0, 3, True), (4, 7, False)]
    occ = SG.occupancy(segs[1], (T, B, A))
    assert occ[:, 0, 0].tolist() == [False, False, True, True, True, False, False, False] and not occ[:, 0, 1].any()


def test_motif_mining_and_non_overlapping_occurrences():
    ex = np.array([[[1]], [[1]], [[1]], [[2]], [[1]], [[1]], [[3]], [[3]]], np.int64)   # [T, B=1, A=1]
    valid = np.ones(ex.shape, bool)
    m = dict(SG.mine_motifs(ex, valid, (2, 3), min_count=1))
    assert m[(1, 1)] == 3 and m[(1, 1, 1)] == 1 and m[(3, 3)] == 1
    occ = SG.motif_occurrences(ex, valid, (1, 1))
    assert occ["t0"].tolist() == [0, 4] and occ["t1"].tolist() == [1, 5]     # greedy, non-overlapping
    valid[1] = False                              # an invalid tick breaks the n-gram
    assert SG.motif_occurrences(ex, valid, (1, 1))["t0"].tolist() == [4]


def test_placebo_windows_match_extents_and_avoid_the_skill():
    rng = np.random.default_rng(0)
    T, B, A = 60, 2, 2
    valid = np.ones((T, B, A), bool)
    segs = {"b": np.array([0, 1, 1]), "a": np.array([0, 1, 1]), "t0": np.array([5, 10, 30]),
            "t1": np.array([9, 12, 33]), "switch_end": np.ones(3, bool)}
    excl = SG.occupancy(segs, (T, B, A))
    pw = SG.placebo_windows(segs, valid, excl, rng)
    assert pw["b"].size == 3
    np.testing.assert_array_equal(pw["t1"] - pw["t0"], segs["t1"][pw["source"]] - segs["t0"][pw["source"]])
    for b, a, t0, t1 in zip(pw["b"], pw["a"], pw["t0"], pw["t1"]):
        assert not excl[t0:t1 + 1, b, a].any()
    sched = SG.placebo_schedule(segs, valid, excl, A, rng, single_step=True)
    assert sum(len(v) for v in sched.values()) == 3 and all(e == 1 for v in sched.values() for _, e in v)


def _F(T=10, B=1, A=1):
    z = lambda dt=bool: np.zeros((T, B, A), dt)  # noqa: E731
    return {"valid": np.ones((T, B, A), bool), "grasp": z(), "release": z(), "react": z(), "credit": z(np.int32),
            "heat": z(), "front_matter": z(), "face0": z(), "face1": z(), "pos0": np.zeros((T, B, A, 2), np.int16),
            "dir0": z(np.int8), "pos1": np.zeros((T, B, A, 2), np.int16), "dir1": z(np.int8)}


def test_window_predicates_event_lag_and_state_at_own_end():
    F = _F()
    F["grasp"][4, 0, 0] = True                    # an own GRASP two ticks after a segment ending at tick 2
    F["credit"][3, 0, 0] = 5
    F["face1"][2, 0, 0] = True                    # faces matter after tick 2 ...
    F["face1"][4, 0, 0] = False
    F["dir1"][4:, 0, 0] = 2                       # ... and turns at tick 4 (after the segment)
    F["dir0"][5:, 0, 0] = 2
    X = FX.window_predicates(F, [0], [0], [0], [2], lag=2)[0]
    assert X[P["grasp"]] and X[P["credit_pos"]]                      # events: [t0, t1 + lag]
    assert X[P["face_matter"]] and not X[P["turned"]]                # states: at the segment's own end
    X0 = FX.window_predicates(F, [0], [0], [0], [2], lag=0)[0]
    assert not X0[P["grasp"]] and not X0[P["credit_pos"]]
    F["valid"][3:, 0, 0] = False                  # the window never extends past the agent's last valid tick
    assert not FX.window_predicates(F, [0], [0], [0], [2], lag=2)[0][P["grasp"]]
    E = FX.per_tick_events(F)
    assert E.shape == (10, 1, 1, len(PREDICATES)) and E[2, 0, 0, P["face_matter"]] and not E[4, 0, 0, P["grasp"]]


def test_protocol_is_declared_and_hashed():
    assert SKILL_PROTOCOL["effect_lag_ticks"] == 2 and SKILL_PROTOCOL["i_margin"] == 0.05
    assert len(protocol_sha256()) == 64
    from crucible6.skills.protocol import LOCOMOTION_PREDICATES, SKILL_PREDICATES
    assert set(LOCOMOTION_PREDICATES) == {"moved", "turned"} and not set(SKILL_PREDICATES) & {"moved", "turned"}


def test_verifier_statistics_on_synthetic_worlds():
    from crucible6.skills import verifier as VF
    x = np.array([0.2, 0.3, np.nan, 0.25])
    bm = VF.boot_mean(x, "test/stream")
    assert bm["n_worlds"] == 3 and bm["lo"] <= bm["mean"] <= bm["hi"]
    assert np.array_equal(VF.boot_mean(x, "test/stream")["reps"], bm["reps"])      # declared, reproducible stream
    pw = VF.per_world(np.array([[1.0], [0.0], [1.0]]), np.array([0, 0, 2]), 3)
    assert pw[0, 0] == 0.5 and np.isnan(pw[1, 0]) and pw[2, 0] == 1.0
    ok = VF.crit_iv(np.full(8, 4.0), np.full(8, 0.5), np.full(8, 3.5) + np.linspace(0, .1, 8), "t/iv")
    assert ok["status"] == "PASS" and ok["attributable_share"] > 0.8
    survives = VF.crit_iv(np.full(8, 4.0), np.full(8, 4.0), np.full(8, 3.9), "t/iv2")   # nothing drops
    assert survives["status"] == "FAIL"
    seg = VF.crit_iv_segment(np.full(8, 0.9), np.full(8, 0.9), np.full(8, 0.9), "t/seg")
    assert seg["status"] == "FAIL"


# ------------------------------------------------------------------------------------------------ rollouts
@pytest.fixture(scope="module")
def sets():
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery import worlds as WD

    def mixed(split, n):
        parts = [DM.family_set(f, n, split) for f in ("C-fuel", "A-ignition")]
        ws = WD.WorldSet(parts[0][0].cfg, sum((p[0].params for p in parts), []),
                         sum((p[0].states for p in parts), []), sum((p[0].aliases for p in parts), []),
                         sum((p[0].seeds for p in parts), []), {"kind": "test", "split": split})
        ws.provenance["set_id"] = ws.content_sha256()[:16]
        return ws
    return {"D": mixed("val", 4), "V": mixed("test-same", 5)}


def test_rollout_records_labels_and_interventions_execute_wait(sets):
    from crucible6 import schema
    from crucible6.skills import calibration as CB
    from crucible6.skills import rollout as RO
    ws = sets["D"]
    cfg = ws.cfg
    mk, _, _ = CB.make_case_policy("P-forager-heater", cfg, 3)
    base = RO.rollout(cfg, ws, mk(), T=48, episodes=1)
    again = RO.rollout(cfg, ws, mk(), T=48, episodes=1)
    np.testing.assert_array_equal(base.executed, again.executed)                    # deterministic
    assert base.skills.shape == (48, len(ws), cfg.n_agents, 2) and not base.suppressed.any()
    sup = RO.rollout(cfg, ws, mk(), T=48, episodes=1, intervention=RO.SkillSuppress(0, CB.GRASP_REACT))
    m = sup.suppressed
    assert m.any() and np.all(sup.executed[m] == schema.A_WAIT)
    assert np.all(sup.skills[..., 0][m] == CB.GRASP_REACT)                          # only while executing the skill
    assert not sup.F["grasp"][m].any()                                              # a suppressed tick grasps nothing
    empty = RO.rollout(cfg, ws, mk(), T=48, episodes=1, intervention=RO.ScheduledSuppress({}, 48, 0, 2))
    np.testing.assert_array_equal(empty.executed, base.executed)                    # an empty schedule changes nothing
    ms = RO.MotifSuppress((5, 16))
    hist = np.array([[0, 5], [0, 4]])
    assert ms(0, None, np.array([16, 16]), hist, np.array([True, True])).tolist() == [True, False]


def test_learner_policy_is_frozen_and_reads_options(sets):
    from crucible6.learners.hierarchical_adapter import OptionHParams, OptionPPO
    from crucible6.skills import rollout as RO
    ws = sets["D"]
    cfg = ws.cfg
    hp = OptionHParams(n_steps=8, n_minibatches=2, update_epochs=1, hidden=16, conv_channels=4, vec_hidden=8,
                       n_options=3)
    mk = lambda: OptionPPO(cfg, 0, hp=hp)  # noqa: E731
    L = mk()
    blob = L.save_checkpoint()
    pol = RO.LearnerPolicy(mk, blob)
    assert pol.levels == 1 and pol.n_skills == 3 and pol.can_mask
    tr = RO.rollout(cfg, ws, pol, T=24, episodes=1)
    assert tr.meta["knowledge_state_unchanged"] and tr.meta["checkpoint_sha256"] == pol.sha256
    assert tr.skills.shape[-1] == 1 and set(np.unique(tr.skills)) <= {0, 1, 2}
    assert tr.started[0].all()                                                      # options chosen at the start
    tm = RO.rollout(cfg, ws, RO.LearnerPolicy(mk, blob), T=24, episodes=1, mask=np.array([True, False, False]))
    assert np.all(tm.skills[tm.valid] == 0)                                         # selection suppression
    assert L.save_checkpoint() == blob                                              # the source learner untouched


def test_verifier_end_to_end_positive_and_negative(sets, tmp_path):
    from crucible6.skills import calibration as CB
    from crucible6.skills import verifier as VF
    cfg = sets["D"].cfg
    mk, _, _ = CB.make_case_policy("P-forager-heater", cfg, 5)
    res = VF.verify_policy(mk, cfg, sets, episodes=2, T=96, label="test/pos", implicit=False, learner=False)
    v = {cid: c["verdict"] for cid, c in res["candidates"].items()}
    assert v["L0:3"] == "VERIFIED" and v["L0:2"] == "VERIFIED"                     # HEAT_FRONT, GRASP_REACT
    assert res["candidates"]["L0:3"]["predicate"] == "heat_front"
    assert res["metrics"]["n_validated_skills"] >= 2 and res["metrics"]["evaluation_transitions"] > 0
    assert all(c["verdict"] != "VERIFIED" for cid, c in res["candidates"].items() if cid in ("L0:4", "L0:5", "L0:6"))
    mkn, _, _ = CB.make_case_policy("N-random-labels", cfg, 5)
    neg = VF.verify_policy(mkn, cfg, sets, episodes=2, T=96, label="test/neg", implicit=False, learner=False)
    assert neg["metrics"]["n_validated_skills"] == 0
    rows = CB.score_case("N-random-labels", neg)
    assert rows and all(r["outcome"] == "TN" for r in rows)
    # records: registry stores and a G10 / G11 run record the Observatory renders as MEASURED
    from crucible6.skills.records import SkillRegistry, close_skill_run, open_skill_run, write_skill_stats
    reg = SkillRegistry(tmp_path / "reg")
    ids = reg.add(res, {"sha256": "0" * 64, "transitions": 1000})
    assert set(ids) >= {"L0:2", "L0:3"}
    ver = [json.loads(x) for x in reg.ver.read_text().splitlines()]
    assert {r["cid"] for r in ver} == {c for c, x in v.items() if x == "VERIFIED"}
    w = open_skill_run(tmp_path / "rec" / "run_record-skills-test.jsonl", "test-run", "forager", "scripted_reference",
                       0, phase="feasibility_reference")
    write_skill_stats(w, res, 1000, ids, str(reg.root), "0" * 64)
    close_skill_run(w)
    from crucible6.visualization import figures as FG
    from crucible6.visualization.dataset import collect
    D = collect(telemetry_roots=[tmp_path / "rec"], include_historical=False, source_commit="test")
    # WS-OBS round 4 (D6-105): skill-instrument runs form their own group (D.skills) and never enter the main runs
    assert D.runs == [] and D.skills is not None
    assert len(D.skills.runs) == 1 and D.skills.runs[0].by_type("skill_stats")
    g10, g11 = FG.g10(D), FG.g11(D)
    assert g10.status == FG.STATUS_MEASURED and g11.status == FG.STATUS_MEASURED
    assert {r["skill_id"] for r in g11.rows} == {c for c, x in v.items() if x == "VERIFIED"}


def test_in_sample_motif_mining_from_the_evaluator_stream(tmp_path):
    """skills.stream reads WS-LI's evaluator event stream of a training run: the executed actions it reconstructs per
    world episode are exactly the ones the learner emitted (valid slots), and mining yields in-sample candidates."""
    import jax
    from crucible6.benchmarks.evaluator_stream import EvaluatorStream, provenance_observer
    from crucible6.benchmarks.runner import ObjectRunner, RunConfig
    from crucible6.config import WorldConfig
    from crucible6.env import VecEnv
    from crucible6.env.pool import WorldPool
    from crucible6.learners.baselines import RandomLearner
    from crucible6.skills import stream as ST
    cfg = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=10)
    pool = WorldPool.build(cfg, [11, 12, 13], workers=1)
    env = VecEnv(cfg, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10, step_observer=provenance_observer(cfg))
    L = RandomLearner(cfg, 0)
    log = []
    act = L.act

    def spy(o):
        a = act(o)
        log.append(np.asarray(a.physical_action_id).reshape(2, 3).copy())
        return a
    L.act = spy
    stream = EvaluatorStream(tmp_path / "stream", "sk-stream", cfg, pool)
    ObjectRunner(L, env, RunConfig(run_id="sk-stream", out_dir=tmp_path / "run", max_transitions=120, rollout_steps=4,
                                   budgets=(), keep_checkpoints=False, experiment_id="test/sk", world_id="t"),
                 evaluator_stream=stream).run()
    ep = ST.stream_episodes(tmp_path / "stream")
    assert ep["episodes"] and ep["actions"].shape[1] == len(ep["episodes"])
    logged = np.stack(log)                                            # [steps, B, A]
    for j, e in enumerate(ep["episodes"]):
        n, b = e["ticks"], e["slot"]
        v = ep["valid"][:n, j]
        np.testing.assert_array_equal(ep["actions"][:n, j][v], logged[e["step_start"]:e["step_end"], b][v])
    assert int(ep["valid"].sum()) == sum(e["active_transitions"] for e in ep["episodes"])
    res = ST.mine_stream_candidates(tmp_path / "stream", lengths=(2,), min_count=2, top=5)
    assert res["candidates"] and res["note"].startswith("in-sample")
    top = res["candidates"][0]
    occ = SG.motif_occurrences(ep["actions"], ep["valid"], tuple(top["motif"]))
    assert top["occurrences"] == occ["b"].size > 0


def test_acquisition_compares_within_tier_and_level_v1_2():
    """Protocol v1.2 (vi): an explicit option is compared only with the control's explicit options of its level, a motif
    only with the same motif; an untrained 2-step motif ending in the consequence-defining action is not a comparator
    for an option."""
    from crucible6.skills import verifier as VF
    from crucible6.skills.protocol import SKILL_PROTOCOL
    assert SKILL_PROTOCOL["version"].startswith("sk-verify/v1.2")
    W, i = 16, P["heat_front"]

    def pw(x):
        a = np.zeros((W, len(PREDICATES)))
        a[:, i] = x
        return a

    def stats(x):
        return {p: ({"mean": x, "lo": x - 0.05, "hi": x + 0.05} if p == "heat_front" else
                    {"mean": 0.0, "lo": -0.1, "hi": 0.1}) for p in PREDICATES}
    opt = {"tier": "explicit", "level": 0, "label": 2, "motif": None}
    trained = {"predicate": "heat_front", "candidate": opt, "V": {"per_world_diff": pw(0.25)}}
    control = {"_full": {
        "L0:2": {"candidate": opt, "V": {"pred": stats(0.0), "per_world_diff": pw(0.0)}},
        "M:17-9": {"candidate": {"tier": "implicit", "level": None, "label": None, "motif": (17, 9)},
                   "V": {"pred": stats(0.7), "per_world_diff": pw(0.7)}}}}
    out = VF.acquisition(trained, control, True)
    assert out["status"] == "PASS" and out["control_best_excess"]["cid"] == "L0:2"     # the motif is not compared
    control["_full"]["L0:1"] = {"candidate": dict(opt, label=1), "V": {"pred": stats(0.4), "per_world_diff": pw(0.4)}}
    assert VF.acquisition(trained, control, True)["status"] == "FAIL"                  # a same-level option has it
    motif = {"predicate": "heat_front", "candidate": {"tier": "implicit", "level": None, "label": None,
                                                      "motif": (17, 9)}, "V": {"per_world_diff": pw(0.75)}}
    assert VF.acquisition(motif, control, True)["control_best_excess"]["cid"] == "M:17-9"
    assert not VF.same_kind(opt, dict(opt, level=1))
