"""CB: the decision loop of the operator redirection 2026-11-28b on the integrated agent (tiny CPU configuration).

* rule ``backbone_prior`` runs in the real agent path: every offered candidate carries the backbone's prior read
  from the decision's own proposer prompt, the decision records the prior-only distribution, CAM's weight (0 without
  verified evidence) and the chosen candidate's standardised numbers; with weight 0 the selection probabilities are
  exactly the backbone's preference (with the exploration floor);
* section 3: under ``operator_requests = passive`` the operator-request tool is not offered and a refusal is
  recorded once in the passive operator report (a repeat only counts);
* section 5: an identical action whose re-execution returned nothing new has a lower outcome-novelty factor, learned
  from the agent's own repeats; the novelty state and the calibration survive a checkpoint, and a checkpoint without
  them loads (fresh, counted).
"""
from __future__ import annotations

import math
import tempfile

import torch

from cam_live.agent import CamLiveAgent
from cam_live.contracts import (ActionResult, ActionSpec, Decision, FailureClass, Modality, Observation, ResultStatus,
                                SimClock, ToolDescriptor, Level, Cost)
from cam_live.diagnostics.world import LabVerifier, LabWorld, lab_task
from cam_live.harness.operator_requests import REQUEST_TOOL, PassiveReport
from int_helpers import DriverState, agent_config, drive, lab_config


def _agent(tmp_path, **kw):
    clock = SimClock()
    a = CamLiveAgent(agent_config(seed=0, id_salt="cb", **kw), tempfile.mkdtemp(dir=str(tmp_path)), clock=clock)
    world = LabWorld(lab_config(300, target=30), clock)
    ver = LabVerifier(world)
    a.attach_verifier(ver)
    task = lab_task(world, "cb_0")
    a.set_objective(task)
    return a, world, clock, ver, task


def test_backbone_prior_is_the_selection_in_the_real_agent_path(tmp_path):
    a, world, clock, ver, task = _agent(tmp_path, selection_rule="backbone_prior")
    try:
        drive(a, world, clock, ver, DriverState(), 6)
        recs = [r for r in a.store.trajectory(task.objective_id) if r.decision is not None]
        assert len(recs) == 6
        checked = 0
        for r in recs:
            d = r.decision
            if d.exploration != "backbone_prior":
                continue                                    # a randomised experiment decision
            pr = d.diagnostics["selection"]["prior_residual"]
            assert "fallback" not in pr
            assert all("prior_logp" in c.extras for c in d.candidates)
            assert pr["weight"]["weight"] == 0.0             # no verified evidence for CAM's score yet
            prior = torch.tensor([pr["prior_logp"]], dtype=torch.float64)
            ref = torch.softmax(prior, -1)[0]
            eps = float(d.diagnostics["eps_floor"])
            n = len(d.candidates)
            exp = (1 - eps) * ref + eps / n
            assert max(abs(float(x) - float(y)) for x, y in zip(d.probabilities, exp)) < 1e-9
            assert math.isfinite(pr["z_bb_chosen"]) and math.isfinite(pr["z_cam_chosen"])
            checked += 1
        assert checked >= 3
        assert a.prior_pending or len(a.decider.prior_calibration) > 0
    finally:
        a.close()


def test_thompson_policy_arm_is_unchanged_and_carries_no_prior(tmp_path):
    a, world, clock, ver, task = _agent(tmp_path, selection_rule="thompson_policy")
    try:
        drive(a, world, clock, ver, DriverState(), 3)
        recs = [r for r in a.store.trajectory(task.objective_id) if r.decision is not None]
        assert all("prior_residual" not in (r.decision.diagnostics.get("selection") or {}) for r in recs)
        assert all("prior_logp" not in c.extras for r in recs for c in r.decision.candidates)
        assert a.last.get("prior") == {}
    finally:
        a.close()


def _tool(name, eff="none"):
    return ToolDescriptor(name, Modality.INTERNAL, name, {"type": "object", "properties": {}}, Level.PRIMITIVE, "",
                          eff, Cost())


def test_passive_profile_withholds_the_operator_request_tool(tmp_path):
    a, world, clock, ver, task = _agent(tmp_path, operator_requests="passive")
    b, *_ = _agent(tmp_path, operator_requests="interactive")
    try:
        tools = list(world.discover_tools()) + [_tool(REQUEST_TOOL, "local")]
        assert REQUEST_TOOL not in {c.operation for c in a.propose(tools, 16)}
        assert a.counters["operator_request_tool_withheld"] == 1
        offered = [c.operation for c in b.propose(tools, 64)]
        assert b.counters["operator_request_tool_withheld"] == 0
        assert REQUEST_TOOL in {t.name for t in b._permitted(tools)}
        del offered
    finally:
        a.close()
        b.close()


def _decision(a, act):
    return Decision(decision_id=f"dec_{act.action_id}", ts=float(a.clock.now()), objective_id=a.task.objective_id,
                    chosen=act, candidates=[], probabilities=[], chosen_index=0)


def test_refusals_go_once_to_the_passive_report(tmp_path):
    a, *_ = _agent(tmp_path, operator_requests="passive")
    try:
        act = ActionSpec(action_id="x1", operation="lab.act", modality="api", arguments={"channel": 1})
        for i in range(3):
            res = ActionResult(action_id="x1", status=ResultStatus.DENIED, failure_class=FailureClass.MISSING_PERMISSION,
                               failure_detail=f"data permission 'member_list' is not granted (request {1000000 + i})")
            a._report_limitation(_decision(a, act), res)
        rows = PassiveReport(a.run_dir).rows()
        assert len(rows) == 1 and rows[0]["count"] == 3 and rows[0]["operation"] == "lab.act"
        assert a.counters["operator_report_new"] == 1 and a.counters["operator_report_repeat"] == 2
        ok = ActionResult(action_id="x1", status=ResultStatus.OK)
        a._report_limitation(_decision(a, act), ok)
        assert len(PassiveReport(a.run_dir).rows()) == 1
    finally:
        a.close()


def test_novelty_falls_for_a_repeat_that_returns_nothing_new_and_survives_a_checkpoint(tmp_path):
    a, *_ = _agent(tmp_path, selection_rule="backbone_prior")
    try:
        same = ActionSpec(action_id="s", operation="lab.probe", modality="api", arguments={"channel": 2})
        moving = ActionSpec(action_id="m", operation="lab.probe", modality="api", arguments={"channel": 3})
        assert a._novelty_logp(same) == 0.0                    # never executed: its result was never observed

        def res(text):
            return ActionResult(action_id="r", status=ResultStatus.OK,
                                observations=[Observation(obs_id="o", ts=0.0, kind="tool_result", text=text)])
        for i in range(4):
            a._note_novelty(same, res("reading: 7 (at 2026-11-28T10:00:0%dZ)" % i))    # volatile time only
            a._note_novelty(moving, res(f"reading: {i}"))
        assert a._novelty_logp(same) < a._novelty_logp(moving) < 0.0
        assert a.novelty_pool == [3.0, 6.0]
        queued = ActionSpec(action_id="q", operation="lab.act", modality="api", arguments={"channel": 1})
        for _ in range(3):                                   # queued for an approval that does not come
            a._note_novelty(queued, ActionResult(action_id="q", status=ResultStatus.NEEDS_APPROVAL,
                                                 failure_detail="queued for operator approval: external write"))
        assert a._novelty_logp(queued) < a._novelty_logp(moving)
        variant = ActionSpec(action_id="v", operation="lab.act", modality="api", arguments={"channel": 2})
        fresh_op = ActionSpec(action_id="f", operation="lab.unlock", modality="api", arguments={})
        assert a._novelty_logp(variant) < 0.0 == a._novelty_logp(fresh_op)     # operation level: only "queued"
        a.novelty_pool = [3.0, 6.0]
        p = str(tmp_path / "ck")
        a.save(p)
        b, *_ = _agent(tmp_path, selection_rule="backbone_prior")
        try:
            b.load(p)
            assert b.novelty_pool == a.novelty_pool
            assert abs(b._novelty_logp(same) - a._novelty_logp(same)) < 1e-12
            assert b.decider.prior_calibration.state_dict() == a.decider.prior_calibration.state_dict()
        finally:
            b.close()
    finally:
        a.close()


def test_a_checkpoint_without_cb_state_loads_fresh(tmp_path):
    a, *_ = _agent(tmp_path)
    try:
        st = a._json_state()
        for k in ("novelty_hist", "novelty_pool", "prior_pending", "prior_calibration"):
            st.pop(k)
        a._load_json_state(st)
        assert a.novelty_pool == [0.0, 0.0] and a.prior_pending == []
        assert a.counters["prior_calibration_fresh_on_load"] == 1
    finally:
        a.close()


def test_authorized_resources_are_a_data_line_of_the_digest_only_when_switched_on(tmp_path):
    for on in (False, True):
        a, world, clock, ver, task = _agent(tmp_path, proposer_resources=on)
        try:
            a.task.resources = {"authorized_destinations": ["http://127.0.0.1:18472/", "http://127.0.0.1:18472/*"]}
            d = a._digest()
            assert ("[task] authorized resources: " in d) == on
            if on:
                assert "http://127.0.0.1:18472/" in d
        finally:
            a.close()


def test_outcome_evidence_lines_report_what_the_agent_measured_and_are_off_by_default(tmp_path):
    from cam_live.predict.candidates import content_key
    for chars in (0, 1500):
        a, *_ = _agent(tmp_path, proposer_evidence_chars=chars)
        try:
            same = ActionSpec(action_id="s", operation="lab.probe", modality="api", arguments={"channel": 2})
            refused = ActionSpec(action_id="r", operation="lab.act", modality="api", arguments={"channel": 1})

            def res(text, status=ResultStatus.OK, fc=FailureClass.NONE, detail=""):
                return ActionResult(action_id="x", status=status, failure_class=fc, failure_detail=detail,
                                    observations=[Observation(obs_id="o", ts=0.0, kind="tool_result", text=text)])
            for i in range(3):
                r = res("reading: 7")
                a._note_novelty(same, r)
                a.objective_ops.append({"action_id": f"s{i}", "operation": same.operation, "step": i + 1,
                                        "key": content_key(same), "args": '{"channel": 2}', "status": "ok",
                                        "detail": "", "failure_class": "none"})
            r = res("", ResultStatus.DENIED, FailureClass.RESOURCE_LIMIT, "rate limit reached; retry in 300 s")
            a._note_novelty(refused, r)
            a.objective_ops.append({"action_id": "r0", "operation": refused.operation, "step": 4,
                                    "key": content_key(refused), "args": '{"channel": 1}', "status": "denied",
                                    "detail": "resource_limit: rate limit reached; retry in 300 s",
                                    "failure_class": "resource_limit"})
            d = a._digest()
            if chars == 0:
                assert "[evidence]" not in d
                continue
            ev = [ln for ln in d.splitlines() if ln.startswith("[evidence]")]
            probe = next(ln for ln in ev if ln.startswith("[evidence] lab.probe:"))
            assert "executed 3 (ok 3)" in probe and "identical repeats 2, of which returned something new 0" in probe
            assert "estimated P(new result)" in probe
            act = next(ln for ln in ev if ln.startswith("[evidence] lab.act:"))
            assert "latest refusal step 4" in act and "retry in 300 s" in act
            assert any('{"channel": 2}: executed 3, new results 0 of 2 repeats' in ln for ln in ev)
            assert ev[0].startswith("[evidence] lab.act:")              # most recently used first
            assert sum(len(x) + 1 for x in ev) <= chars
        finally:
            a.close()


def test_execution_residual_is_recorded_fed_and_without_evidence_leaves_the_backbone_preference(tmp_path):
    a, world, clock, ver, task = _agent(tmp_path, selection_rule="backbone_prior", prior_exec_residual=True)
    try:
        drive(a, world, clock, ver, DriverState(), 6)
        recs = [r for r in a.store.trajectory(task.objective_id) if r.decision is not None
                and r.decision.exploration == "backbone_prior"]
        assert recs
        pr = [r.decision.diagnostics["selection"]["prior_residual"] for r in recs]
        assert all("z_exec_chosen" in x and "exec_weight" in x for x in pr)
        assert a.counters["exec_calibration_observations"] >= 1
        first = pr[0]
        assert first["exec_weight"]["weight"] == 0.0                  # no evidence yet: CAM's prediction has no say
        prior = torch.tensor([first["prior_logp"]], dtype=torch.float64)
        eps = float(recs[0].decision.diagnostics["eps_floor"])
        n = len(recs[0].decision.candidates)
        exp = (1 - eps) * torch.softmax(prior, -1)[0] + eps / n
        assert max(abs(float(x) - float(y)) for x, y in zip(recs[0].decision.probabilities, exp)) < 1e-9
        st = a._json_state()["exec_calibration"]
        assert st["feature"] == "z_exec_chosen" and len(st["obs"]) == a.counters["exec_calibration_observations"]
    finally:
        a.close()


def test_execution_residual_moves_the_choice_once_its_evidence_is_strong():
    import random
    from cam_live.predict.policy import PriorResidualCalibration
    cal = PriorResidualCalibration(feature="z_exec_chosen")
    rng = random.Random(0)
    for i in range(200):                       # executions explained by CAM's prediction, not by the prior
        z, c = rng.gauss(0, 1), rng.gauss(0, 1)
        cal.observe(f"d{i}", z, c, 1.0 if c + rng.gauss(0, 0.5) > 0 else 0.0)
    w = cal.residual_weight()
    assert w["beta_cam_lcb"] > 0 and w["weight"] > 0
