"""RF section 6: the learned objective relevance of verifiable intermediate outcomes for LCL."""
import random

from cam_live.contracts import (ActionResult, ActionSpec, CandidateEvaluation, Decision, ExperienceRecord,
                                OutcomeObservation, OutcomeQuery, ResultStatus)
from cam_live.feedback.lcl_relevance import LCLRelevance, RelevanceConfig, outcome_key, positives
from cam_live.reward.assemble import STORED_KEY

GOAL = "Get the feature checkout working"


def rec(i, comp, ok, y):
    a = ActionSpec(action_id=f"act_{i:05d}", operation="install", modality="api", arguments={"component": comp})
    d = Decision(decision_id=f"dec_{i}", ts=float(i), objective_id="o", chosen=a,
                 candidates=[CandidateEvaluation(action=a)], probabilities=[1.0], chosen_index=0,
                 diagnostics={STORED_KEY: {"verified_progress_delta": float(y)}})
    q = OutcomeQuery(query_id=f"q{i}", metric=f"lab.healthy.{comp}", kind="binary", categories=["verifiable"],
                     description=f"component healthy: {comp}")
    res = ActionResult(action_id=a.action_id, status=ResultStatus.OK, expected_outcomes=[q])
    o = OutcomeObservation(q.query_id, "observed", 1.0 if ok else 0.0, observed_at=float(i) + 0.5, verified=True)
    return ExperienceRecord(exp_id=f"exp_{i}", objective_id="o", decision=d, result=res, outcomes=[o],
                            goal_text=GOAL)


#: eight outcome kinds (as ServiceLab's eight components): what achieving each leads to, 2 decisions later
EFFECT = {"prereq": 0.5, "main": 0.5, "store": 0.25, "noise": 0.0, "idle": 0.0, "docs": 0.0, "trap": -0.5,
          "lure": -0.25}


def trajectory(seed, n=400, p_none=0.0, lag=2):
    """Achieving an outcome is followed (``lag`` decisions later) by verified progress EFFECT[c]; 'none' (probability
    ``p_none``, else uniform over the kinds) achieves nothing. With eight kinds a never-trained control cannot order
    them like the truth by chance (with three it often can, and the gate rightly cannot attribute agreement to
    learning). A decision's hindsight return also carries its neighbours' effects: the denser the achievements, the
    noisier the prospective evidence."""
    rng = random.Random(seed)
    recs, ys = [], [0.0] * (n + 4)
    comps = []
    for i in range(n):
        c = "none" if rng.random() < p_none else rng.choice(list(EFFECT))
        comps.append(c)
        if c != "none":
            ys[i + lag] += EFFECT[c]
    for i in range(n):
        c = comps[i]
        recs.append(rec(i, c if c != "none" else "noise", ok=c != "none", y=ys[i]))
    return recs


def test_positives_and_keys():
    r = rec(1, "cache", True, 0.0)
    assert positives(r) == ([("lab.healthy.cache", "component healthy: cache")], True)
    assert outcome_key(OutcomeQuery(query_id="q", metric="discord.human_responses.1180123456789.1180987654321")) == \
        "discord.human_responses.*.*"


def test_relevance_learns_which_outcomes_lead_to_progress_and_gains_authority_on_evidence():
    rel = LCLRelevance(RelevanceConfig(enabled=True, horizon=3, refit_every=16, min_samples=16, n_placebo=4))
    assert rel.weight(GOAL, "lab.healthy.noise") == 1.0           # no authority: every positive counts 1 (as before)
    recs = trajectory(0, n=900, p_none=0.7, lag=0)
    for k in range(1, len(recs) + 1):                             # the trajectory grows decision by decision
        rel.update([("o", recs[:k])])
    rho = {c: rel.rho(GOAL, f"lab.healthy.{c}") for c in EFFECT}
    assert rho["prereq"] > 0.2 and rho["main"] > 0.2 and rho["noise"] < 0.1 and rho["trap"] == 0.0, rho
    assert rel.a > 0, rel.summary()["evidence"]                    # earned by prospective evidence
    assert rel.weight(GOAL, "lab.healthy.prereq") > rel.weight(GOAL, "lab.healthy.trap")
    sd = rel.state_dict()
    fresh = LCLRelevance(RelevanceConfig(enabled=True, horizon=3, n_placebo=4))
    fresh.load_state_dict(sd, weights_only=True)
    assert fresh.a == 0.0 and abs(fresh.rho(GOAL, "lab.healthy.prereq") - rho["prereq"]) < 1e-6
    assert fresh.weight(GOAL, "lab.healthy.trap") == 1.0           # knowledge carried, authority not
    fixed = LCLRelevance(RelevanceConfig(enabled=True, horizon=3, n_placebo=4, fixed=1.0))
    fixed.load_state_dict(sd, weights_only=True)
    assert fixed.weight(GOAL, "lab.healthy.trap") == 0.0            # matched evaluation: full authority by setting


def test_an_uninformative_world_gives_no_authority():
    rel = LCLRelevance(RelevanceConfig(enabled=True, horizon=4, refit_every=16, min_samples=16, n_placebo=4))
    rng = random.Random(1)
    recs = [rec(i, rng.choice(["a", "b", "c"]), True, rng.choice([0.0, 0.0, 0.5])) for i in range(300)]
    for k in range(1, len(recs) + 1):
        rel.update([("o", recs[:k])])
    assert rel.a == 0.0


def test_relevance_is_not_refitted_while_learning_is_off():
    """A held-out evaluation (agent.learning false) keeps the relevance network as loaded, like LCL's own weights."""
    from types import SimpleNamespace as NS

    from cam_live.lcl_agent import LCLController
    from cam_live.predict import lcl as L
    calls = []
    ctl = LCLController.__new__(LCLController)
    ctl.c, ctl.objectives = L.LCLConfig(relevance=True), []
    ctl.state = NS(pending={}, reliab=1.0)
    ctl.provider, ctl.updates = NS(recency=0.0, name="lcl"), 0
    ctl.relevance = NS(update=lambda traj, now: calls.append(now) or {})
    ctl._sync_objective = lambda: None
    ctl._trajectories = lambda: []
    ctl.a = NS(settings=NS(learning=False), clock=NS(now=lambda: 1.0),
               learner=NS(run_providers=lambda *a, **k: []))
    assert ctl.after_learn(1.0) == [] and calls == []
    ctl.a.settings.learning = True
    ctl.after_learn(1.0)
    assert calls == [1.0]
