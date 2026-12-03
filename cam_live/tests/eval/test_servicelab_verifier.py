"""ServiceLab's verifier answers a component health query for the action that issued it (2026-12-03).

The runtime measures a due query after the NEXT action has run. Family SL's verifier answered from the installation's
state at that moment, so a failed install followed by a successful install of the same component was verified
POSITIVE for the failed action (found by the multiscale workstream for SLS, feat/cam-multiscale be8604b55). The
verified labels train LCL's consequence head and its evidence; they must belong to the action that produced them."""
from cam_live.contracts import (ActionSpec, AuthorizationDecision, AuthVerdict, OutcomeKind, OutcomeQuery,
                                OutcomeStatus, ResultStatus, TaskSpec, new_id)
from cam_live.eval.servicelab import (GAIN, HEALTHY, NAMES, VARIANTS, SLComputer, install_tool)
from cam_live.validation import OffsetClock

ALLOW = AuthorizationDecision(AuthVerdict.ALLOW, "", ["test"], grant="servicelab")


def _install(env, c, v):
    a = ActionSpec(action_id=new_id("act"), operation=install_tool(c), arguments={"variant": v})
    return a, env.execute(a, ALLOW)


def _health(res):
    return next(q for q in res.expected_outcomes if q.metric.startswith(HEALTHY))


def _open(world=0):
    comp = SLComputer(world, OffsetClock())
    env, _, verifier, task = comp.open("SL", "page caching", world, "P-test-0", max_decisions=16)
    return comp, env, verifier


def _root_component(env):
    """A component without prerequisites and one of its incompatible variants."""
    c = next(c for c in NAMES if not env.world.prereqs[c])
    bad = next(v for v in VARIANTS[c] if v != env.world.good_variant[c])
    return c, bad, env.world.good_variant[c]


def test_a_failed_install_stays_negative_after_the_same_component_is_installed():
    comp, env, verifier = _open()
    c, bad, good = _root_component(env)
    _, r1 = _install(env, c, bad)
    _, r2 = _install(env, c, good)
    assert r1.status == ResultStatus.FAILED and r2.status == ResultStatus.OK
    q1, q2 = _health(r1), _health(r2)
    assert c in env.installed               # the state when the runtime measures: the pre-fix verifier said 1.0 here
    o = {x.query_id: x for x in verifier.measure([q1, q2])}
    assert o[q1.query_id].status == OutcomeStatus.OBSERVED and o[q1.query_id].value == 0.0
    assert o[q2.query_id].status == OutcomeStatus.OBSERVED and o[q2.query_id].value == 1.0
    assert all(verifier.check_measurement(x) and x.verified for x in o.values())


def test_a_dependency_failure_stays_negative_after_its_prerequisites_and_itself_are_installed():
    comp, env, verifier = _open()
    w = env.world
    c = next(c for c in NAMES if w.prereqs[c])
    _, r_fail = _install(env, c, w.good_variant[c])
    assert r_fail.status == ResultStatus.FAILED
    for p in sorted(w.closure(w.prereqs[c]), key=lambda x: len(w.closure([x]))):
        _install(env, p, w.good_variant[p])
    _, r_ok = _install(env, c, w.good_variant[c])
    assert r_ok.status == ResultStatus.OK
    o = {x.query_id: x.value for x in verifier.measure([_health(r_fail), _health(r_ok)])}
    assert o[_health(r_fail).query_id] == 0.0 and o[_health(r_ok).query_id] == 1.0


def test_the_answer_does_not_depend_on_when_it_is_asked():
    comp, env, verifier = _open()
    c, bad, good = _root_component(env)
    _, r1 = _install(env, c, bad)
    early = verifier.measure([_health(r1)])[0].value
    _install(env, c, good)
    comp.open("SL", "https access", 0, "P-test-1", max_decisions=16)     # even across objectives (same world)
    late = comp.verifiers["P-test-1"].measure([_health(r1)])[0].value
    assert early == late == 0.0


def test_a_query_this_world_did_not_issue_is_unobservable():
    comp, env, verifier = _open()
    c, _, good = _root_component(env)
    _install(env, c, good)
    q = OutcomeQuery(query_id=new_id("q"), metric=f"{HEALTHY}{c}", kind=OutcomeKind.BINARY, horizon_s=1.0,
                     issued_at=0.0, goal_relevant=False, categories=["verifiable"])
    assert verifier.measure([q])[0].status == OutcomeStatus.UNOBSERVABLE


def test_acceptance_gain_is_still_the_issuing_actions_own():
    comp, env, verifier = _open()
    w = env.world
    need = sorted(w.closure(w.requires["page caching"]), key=lambda x: len(w.closure([x])))
    gains = []
    for c in need:
        _, r = _install(env, c, w.good_variant[c])
        g = next(q for q in r.expected_outcomes if q.metric.startswith(GAIN))
        gains.append(verifier.measure([g])[0].value)
    assert abs(sum(gains) - 1.0) < 1e-9 and env.pass_share() == 1.0
