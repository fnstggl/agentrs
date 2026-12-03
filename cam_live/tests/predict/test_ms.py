"""Multiscale strategic level (predict.ms, ms_agent; docs/MULTISCALE.md): honest commitment maths, intra-option
targets with cautious credit and censoring, the intra-option focus, generation parsing, and the level inside the
real agent on ServiceLab-Strategic (checkpoints, lifetime carry, journal records, learner updates)."""
import math
from types import SimpleNamespace as NS

import pytest
import torch

from cam_live.predict import lcl as L
from cam_live.predict import ms as M


def _step(r=0.0, new=False, verifiable=False):
    return L.Step("e", r, ["x"] if new else [], new, verifiable)


def _rec(op, text=None, ops=(), alts=(), goal="obj"):
    sel = {"ms": {"text": text, "ops": list(ops), "alts": list(alts), "sid": text}} if text else {}
    return NS(exp_id=op, goal_text=goal, decision=NS(diagnostics={"selection": sel}, chosen=NS(operation=op),
                                                     decision_id="d" + op), result=NS())


C = M.MSConfig(enabled=True, gamma=0.9, n_step=3, delay_max=8, switch_cost=0.03)


# ------------------------------------------------------------------------------------------------ evidence model
def test_lack_of_evidence_is_not_evidence_of_failure():
    """Only the longest *matured* unsuccessful pursuit lowers P(effective); pending decisions are not counted."""
    p_fresh, _ = M.delay_posterior(0, 0.5, 8)
    p_after3, ds = M.delay_posterior(3, 0.5, 8)
    p_tested, ds_t = M.delay_posterior(8, 0.5, 8)
    assert p_fresh == 0.5 and 0 < p_after3 < 0.5 and p_tested == 0.0
    assert ds == [4, 5, 6, 7, 8] and ds_t == []


def test_persist_while_undertested_and_abandon_once_adequately_tested():
    """Optimal stopping with an increasing-hazard delay: continuing a pursued strategy is worth more than starting an
    equally promising one afresh until it has been pursued as long as an effective one could need; then the fresh
    alternative wins. Invested effort enters only through the remaining delay (no sunk cost)."""
    R = 16
    fresh = M.evidence_estimate(0, 0, 0, 0, 0.5, C, R, 0.0)["v"]
    fb = fresh - C.switch_cost
    for k in range(1, 7):
        cont = M.evidence_estimate(k, k, 0, 0, 0.5, C, R, fb)["v"]
        alt = M.evidence_estimate(0, 0, 0, 0, 0.5, C, R, M.evidence_estimate(k, 0, 0, 0, 0.5, C, R, 0.0)["v"])["v"]
        assert cont > alt - C.switch_cost, k
    dead = M.evidence_estimate(8, 8, 0, 0, 0.5, C, R, fb)
    assert dead["p_eff"] == 0.0 and dead["v"] == pytest.approx(fb)
    # the same longest pursuit, abandoned and restarted: a restart needs the whole delay again
    restarted = M.evidence_estimate(5, 0, 0, 0, 0.5, C, R, fb)["v"]
    continuing = M.evidence_estimate(5, 5, 0, 0, 0.5, C, R, fb)["v"]
    assert continuing > restarted


def test_remaining_resources_bound_the_value():
    v_long = M.evidence_estimate(0, 0, 0, 0, 0.5, C, 16, 0.0)["v"]
    v_short = M.evidence_estimate(0, 0, 0, 0, 0.5, C, 2, 0.0)["v"]
    v_none = M.evidence_estimate(0, 0, 0, 0, 0.5, C, 0, 0.0)["v"]
    assert v_long > v_short > v_none == 0.0


def test_a_working_strategy_is_valued_by_its_rate():
    e = M.evidence_estimate(0, 0, 2, 1, 0.5, C, 16, 0.0, pos_after=1)
    assert e["p_eff"] == 1.0 and e["f"] > 0.5 and e["v"] > 0.5


# ------------------------------------------------------------------------------------------------ VOI / commitment
def test_vpi_properties():
    assert M.vpi(0.3, 0.0, 0.5) == 0.0
    assert M.vpi(0.3, 0.2, 0.5) > M.vpi(0.3, 0.1, 0.5) > 0.0
    assert M.vpi(0.45, 0.1, 0.5) > M.vpi(0.3, 0.1, 0.5)
    # Monte Carlo check of E[max(0, X - b)]
    g = torch.Generator().manual_seed(0)
    x = 0.3 + 0.2 * torch.randn(200000, generator=g, dtype=torch.float64)
    assert abs(float((x - 0.5).clamp_min(0).mean()) - M.vpi(0.3, 0.2, 0.5)) < 2e-3


def _rows(**v):
    return [{"sid": k, "v": a, "sd_net": b, "tie": 0.0} for k, (a, b) in v.items()]


def test_commitment_kinds():
    c = M.MSConfig(switch_cost=0.03)
    assert M.commitment(_rows(a=(0.4, 0.0), b=(0.5, 0.0)), None, c, 0.0, 1.0, False) == {"sid": "b", "kind": "start"}
    assert M.commitment(_rows(a=(0.5, 0.0), b=(0.51, 0.0)), "a", c, 0.0, 1.0, False)["kind"] == "continue"  # < xi
    assert M.commitment(_rows(a=(0.5, 0.0), b=(0.4, 0.0)), "a", c, 0.0, 1.0, True)["kind"] == "adapt"
    assert M.commitment(_rows(a=(0.3, 0.0), b=(0.5, 0.0)), "a", c, 0.0, 1.0, False) == {"sid": "b", "kind": "switch"}
    # an uncertain alternative worth investigating (only the network's epistemic uncertainty x its authority)
    rows = _rows(a=(0.5, 0.0), b=(0.45, 0.4))
    assert M.commitment(rows, "a", c, 1.0, 1.0, False) == {"sid": "b", "kind": "investigate"}
    assert M.commitment(_rows(a=(0.5, 0.0), b=(0.45, 0.4)), "a", c, 0.0, 1.0, False)["kind"] == "continue"


def test_deliberation_voc_falls_as_the_best_value_rises_and_with_failed_generations():
    c = M.MSConfig(delib_cost=0.03)
    assert M.deliberation_voc(0.52, 0.5, [], 0, 0, c) > 0          # never generated: worth trying once
    assert M.deliberation_voc(0.9, 0.3, [], 0, 0, c) < 0
    assert M.deliberation_voc(0.52, 0.5, [0.2, 0.25, 0.2], 3, 1, c) < 0   # generations disappointed: not again
    assert M.deliberation_voc(0.05, 0.05, [0.2, 0.25, 0.2], 3, 1, c) > 0  # ... unless everything known fails
    assert M.deliberation_voc(0.2, 0.2, [0.1, 0.1], 10, 0, c) < M.deliberation_voc(0.2, 0.2, [0.1, 0.1], 2, 2, c)


def test_model_average_includes_disagreement():
    v, sd = M.mix(0.5, 0.8, 0.0, 0.2, 0.0)
    assert v == pytest.approx(0.5) and sd == pytest.approx(0.3)
    assert M.mix(0.0, 0.8, 0.1, 0.2, 0.05) == pytest.approx((0.2, 0.05))


# ------------------------------------------------------------------------------------------------ targets
def test_intra_option_value_targets_bootstrap_at_a_switch_and_credit_only_the_strategy():
    recs = [_rec("p.deploy", "P", ["p."]), _rec("s.install", "P", ["p."]), _rec("s.install", "S", ["s."]),
            _rec("s.install", "S", ["s."])]
    steps = [_step(), _step(r=0.25, new=True, verifiable=True), _step(r=0.5, new=True, verifiable=True), _step()]
    segs = M.strategic_rows(recs, steps)
    assert [s.end for s in segs] == [2, 2, 4, 4]
    vt = M.value_target(recs, steps, segs[0], C, closed=False)
    # the self-host reward at t = 1 happened under P but through an action of another family: not credited to P;
    # P's segment ended by a switch at 2: bootstrap there (continuing value of P), not a zero
    assert vt == (0.0, 2, 2)
    # S at t = 2: reward 0.5 credited; the window reaches the end of a still-running objective: immature
    assert M.value_target(recs, steps, segs[2], C, closed=False) is None
    part, b, k = M.value_target(recs, steps, segs[2], C, closed=True)
    assert part == pytest.approx(0.5) and b is None


def test_value_target_is_terminal_at_verified_completion_and_immature_with_pending_verification():
    recs = [_rec("s.a", "S", ["s."]) for _ in range(4)]
    steps = [_step(), _step(r=1.0, new=True, verifiable=True), _step(), _step()]
    segs = M.strategic_rows(recs, steps)
    part, b, k = M.value_target(recs, steps, segs[0], C, closed=False)
    assert part == pytest.approx(0.9) and b is None
    steps_p = [_step(), L.Step("e", 0.0, [], None, True), _step(), _step()]
    assert M.value_target(recs, steps_p, segs[0], C, closed=True) == (0.0, 1, 1)      # bootstrap before it
    assert M.value_target(recs, steps_p, segs[1], C, closed=True) is None             # its own outcome pending


def test_consequence_labels_are_one_step_and_never_censored_by_abandonment():
    recs = [_rec("p.d", "P", ["p."]), _rec("s.i", "P", ["p."]), _rec("s.i", "S", ["s."]), _rec("s.i", "S", ["s."])]
    steps = [_step(), _step(r=0.25, new=True, verifiable=True), _step(new=True, verifiable=True),
             L.Step("e", 0.0, [], None, True)]
    segs = M.strategic_rows(recs, steps)
    assert M.progress_target(recs, steps, segs[0], C, closed=False) == 0.0     # abandoned after one step: still a label
    assert M.progress_target(recs, steps, segs[1], C, closed=False) is None    # acted through another strategy
    assert M.progress_target(recs, steps, segs[2], C, closed=False) == 1.0
    assert M.progress_target(recs, steps, segs[3], C, closed=True) is None     # pending verification


def test_evidence_forecast_is_the_next_decisions_outcome():
    fresh = M.evidence_estimate(0, 0, 0, 0, 0.5, C, 16, 0.0)
    assert fresh["f"] == pytest.approx(0.5 / 8)
    cont = M.evidence_estimate(3, 3, 0, 0, 0.5, C, 16, 0.0)
    P, ds = M.delay_posterior(3, 0.5, 8)
    assert cont["f"] == pytest.approx(P / len(ds))
    assert M.evidence_estimate(3, 0, 0, 0, 0.5, C, 16, 0.0)["f"] == 0.0         # a restart cannot pay off at once


# ------------------------------------------------------------------------------------------------ focus / text
def test_focus_puts_the_share_on_the_strategy_and_keeps_preferences():
    p = torch.tensor([0.5, 0.3, 0.1, 0.1, 0.0], dtype=torch.float64)
    aff = [False, False, True, True, True]
    q = M.focus_dist(p, aff, 0.8)
    assert float(q[2:].sum()) == pytest.approx(0.8) and float(q[4]) == 0.0
    assert float(q[0] / q[1]) == pytest.approx(0.5 / 0.3) and float(q[2] / q[3]) == pytest.approx(1.0)
    assert torch.equal(M.focus_dist(p, [True, True, False, False, False], 0.8), p)        # already focused
    assert torch.equal(M.focus_dist(p, [False] * 5, 0.8), p)


def test_affinity_and_cautious_credit():
    assert M.affine("platform.deploy", ["platform."]) and not M.affine("platformx.a", ["platform."])
    assert M.affine("a.b", ["a.b"]) and not M.affine("a.c", ["a.b"])
    assert M.credited("discord.send", []) and not M.credited("internal.inspect", [])


def test_structural_strategies_and_generated_parsing():
    tools = [NS(name="platform.deploy", description="Deploy it. More.", available=True),
             NS(name="servicelab.install_cache", description="Install cache.", available=True),
             NS(name="servicelab.inspect", description="Read docs.", available=True),
             NS(name="internal.inspect", description="Notes.", available=True)]
    ss = M.structural_strategies(tools)
    assert [s.sid for s in ss] == ["family:platform", "family:servicelab"] and ss[0].ops == ["platform."]
    txt = ("Here are ideas:\n1. STRATEGY: deploy on the managed platform and keep going | TOOLS: platform.deploy, "
           "nonsense.tool | P: 0.7\n- STRATEGY: install the components one by one | TOOLS: servicelab | P: 40%\n"
           "STRATEGY: x | TOOLS: a")
    got = M.parse_generated(txt, [t.name for t in tools], 3)
    assert got[0] == ("deploy on the managed platform and keep going", ["platform.deploy"], 0.7)
    assert got[1] == ("install the components one by one", ["servicelab."], 0.4) and len(got) == 2


def test_strategy_conditioned_goal_and_state_roundtrip():
    g = M.strategy_goal("Grow the server.", "partner with related communities")
    assert g.startswith("Grow the server.") and "partner with related communities" in g
    st = M.MSState(M.MSConfig(), 0)
    st.add(M.Strategy("family:a", "use a", ["a."]))
    st.add(M.Strategy("gen:0:0", "Use A", ["a."], "generated"))      # same text: not added twice
    st.current = "family:a"
    st.pending["d1"] = {"sid": "family:a", "f_net": 0.9, "f_ev": 0.2, "objective": "o"}
    assert st.forecast_matured("d1", 1.0) > 0                      # the network forecast was better
    d = st.state_dict()
    st2 = M.MSState(M.MSConfig(), 1)
    st2.load_state_dict(d)
    assert [s.sid for s in st2.repertoire] == ["family:a"] and st2.current == "family:a"
    assert st2.tests["strategy"].t == 1


def test_lifetime_carry_clears_decision_references_and_keeps_strategic_knowledge():
    from cam_live.credit.checkpoint import LIFETIME_KEYS, warm_state
    assert "ms" in LIFETIME_KEYS["agent"]
    saved = {"ms": {"repertoire": [{"sid": "s", "text": "t"}], "pending": {"d": {}}, "current": "s",
                    "seg_start": 3, "objective": "o", "n_obj": 7, "tests": {"strategy": {"t": 4}}}}
    out = warm_state("agent", {"ms": None}, saved)
    assert out["ms"]["pending"] == {} and out["ms"]["current"] is None and out["ms"]["n_obj"] == 0
    assert out["ms"]["repertoire"] and out["ms"]["tests"] == {"strategy": {"t": 4}}


# ------------------------------------------------------------------------------------------------ the real agent
@pytest.mark.timeout(600)
def test_the_strategic_level_inside_the_real_agent_on_servicelab_strategic(tmp_path):
    """The debug-scale agent decides through the runtime on SLS with the strategic level: every decision carries its
    strategic record; the ms provider updates the shared network (core included); an agent without the level
    loads the checkpoint (heads dropped) and an agent with it loads an older checkpoint (heads fresh); the strategy
    conditions LCL's goal and focuses its distributions."""
    from cam_live.eval.competence import arm_config, build_arm, run_one
    from cam_live.eval.servicelab import SLSComputer, sls_measures
    from cam_live.validation import OffsetClock
    sets = ['lcl.enabled=true', 'agent.selection_rule="lcl"', 'agent.use_backbone=false', 'ms.enabled=true',
            'ms.steps_per_decision=2', 'lcl.steps_per_decision=1']
    clock = OffsetClock()
    cfg = arm_config("C", 0, real=False, sets=sets)
    agent = build_arm("C", cfg, str(tmp_path / "a"), clock)
    assert agent.ms is not None and "ms_value" in agent.model.heads
    before = {k: v.detach().clone() for k, v in agent.model.named_parameters() if v.requires_grad}
    comp = SLSComputer(0, clock)
    try:
        r = run_one(agent, comp, "SLS", "file uploads|bundle@2", 0, "P-T-0", str(tmp_path / "o0"), clock,
                    max_decisions=6, k=64, budget_s=1800.0)
        assert not r.get("error"), r.get("error")
        traj = [x for x in agent.store.trajectory("P-T-0") if x.decision is not None]
        recs = [M.record_ms(x) for x in traj]
        assert len(traj) >= 2 and all(m is not None for m in recs)
        assert recs[0]["kind"] == "start" and all(m["values"] for m in recs)
        assert {m["kind"] for m in recs} <= {"start", "continue", "adapt", "investigate", "switch"}
        # the first objective's decisions are labelled once it has closed (none earlier: its windows are immature)
        r2 = run_one(agent, comp, "SLS", "background jobs", 0, "P-T-1", str(tmp_path / "o1"), clock,
                     max_decisions=3, k=64, budget_s=1800.0)
        assert not r2.get("error"), r2.get("error")
        assert agent.ms.updates > 0
        after = dict(agent.model.named_parameters())
        moved = {k for k, v in before.items() if not torch.equal(v, after[k].detach())}
        assert any(k.startswith("heads.ms_value") or "ms_value" in k for k in moved)
        assert any(not ("heads" in k) for k in moved)                  # the shared network learned too
        s = agent.ms.strategy()
        assert s is not None and agent.lcl._goal().endswith(s.text)
        ev = sls_measures(comp.env, "P-T-1")
        assert ev["bundle_at"] is None and "routes" in ev and ev["route_counts"]
        ck = str(tmp_path / "ck")
        agent.save(ck)
    finally:
        agent.close()
    # an agent without the strategic level loads it; an agent with it loads an older (LCL-only) checkpoint
    cfg_l = arm_config("C", 0, real=False, sets=sets[:3])
    plain = build_arm("C", cfg_l, str(tmp_path / "b"), OffsetClock())
    try:
        rep = plain.init_from(ck, "weights")
        assert rep["weights"]["dropped"]
        ck2 = str(tmp_path / "ck2")
        plain.save(ck2)
    finally:
        plain.close()
    again = build_arm("C", arm_config("C", 0, real=False, sets=sets), str(tmp_path / "c"), OffsetClock())
    try:
        rep = again.init_from(ck2, "lifetime")
        assert any("ms_" in k for k in rep["weights"]["new"])
        assert again.ms is not None
    finally:
        again.close()


def test_the_journal_restates_strategic_records_passively():
    from cam_live.runtime.journal import strategic_facts

    def dec(i, kind, sid, term=None):
        ms = {"kind": kind, "sid": sid, "text": "use " + sid, "authority": 0.2,
              "values": [{"sid": sid, "v": 0.4, "sd": 0.1, "q_net": 0.3, "v_ev": 0.45, "p_eff": 0.5}]}
        if term:
            ms["terminated"] = term
        return {"rid": f"dec-{i}", "data": {"decision": {"diagnostics": {"selection": {"ms": ms}}}}}
    decs = [dec(0, "start", "a"), dec(1, "continue", "a"),
            dec(2, "switch", "b", {"sid": "a", "decisions": 2, "v": 0.1, "p_eff": 0.2, "replaced_by": "b"})]
    ups = [{"rid": "lu-1", "data": {"trigger": "ms per-decision: ms", "losses": {"ms": 0.5}}},
           {"rid": "lu-2", "data": {"trigger": "lcl per-decision: lcl", "losses": {"lcl": 0.5}}}]
    lines = strategic_facts(decs, ups)
    text = "\n".join(lines)
    assert "3 decisions under 2 strategy pursuit(s)" in text and "ended after 2 decision(s)" in text
    assert "1 learning update(s) of the strategic network" in text and all(ln.startswith("- [FACT]") for ln in lines)
    assert strategic_facts([{"rid": "dec-9", "data": {"decision": {"diagnostics": {}}}}], []) == []


def test_the_strategy_shapes_what_is_offered_and_every_lcl_distribution():
    """The offer's pool ranking and LCL's base distribution put the focus share on the strategy's actions."""
    from cam_live.lcl_agent import LCLController
    from cam_live.ms_agent import MSController
    ms = MSController.__new__(MSController)
    ms.c = M.MSConfig(focus_share=0.8)
    ms.state = M.MSState(ms.c)
    ms.state.add(M.Strategy("family:platform", "use the platform", ["platform."]))
    ms.state.current = "family:platform"
    pool = [NS(operation="servicelab.install_cache")] * 9 + [NS(operation="platform.deploy")]
    p = torch.full((10,), 0.1, dtype=torch.float64)
    q = ms.focus_actions(p, pool)
    assert float(q[9]) == pytest.approx(0.8) and int(torch.argmax(q)) == 9
    ctl = LCLController.__new__(LCLController)
    ctl.a = NS(ms=ms)
    ctl.c = L.LCLConfig()
    ctl.state = L.LCLState(ctl.c)
    info = {}
    r = ctl.offer_ranking([], pool, p.float(), info)                # no LCL authority: only the strategy's focus
    assert info.get("ms_focus") and int(torch.argmax(r)) == 9
    evals = [NS(action=a) for a in pool]
    assert float(ms.focus(p, evals)[9]) == pytest.approx(0.8)


def test_recovery_defers_to_the_strategic_level_on_the_strategys_own_repeats():
    from cam_live.lcl_agent import LCLController
    from cam_live.ms_agent import MSController
    ms = MSController.__new__(MSController)
    ms.c = M.MSConfig()
    ms.state = M.MSState(ms.c)
    ms.state.add(M.Strategy("family:platform", "use the platform", ["platform."]))
    ms.state.current = "family:platform"
    ops = ["platform.deploy", "servicelab.install_cache", "servicelab.inspect"]
    evals = [NS(action=NS(operation=o, arguments={}), extras={}, feasible=True) for o in ops]
    ctl = LCLController.__new__(LCLController)
    ctl.c = L.LCLConfig(diverse=False)
    ctl.state = L.LCLState(ctl.c)
    ctl.cur = {}
    p = torch.tensor([0.8, 0.1, 0.1], dtype=torch.float64)
    feas = torch.ones(3, dtype=torch.bool)
    q = torch.full((3,), 1 / 3, dtype=torch.float64)
    own = [{"operation": "platform.deploy", "status": "ok"}] * 4
    ctl.a = NS(redundant_streak=4, internal_read_streak=0, objective_ops=own, ms=ms)
    rate, dist, info = ctl._recovery(evals, feas, p, q)
    assert rate == 0.0 and dist is None and info.get("deferred_to_strategy")
    # repeats of something else (e.g. re-reading notes): recovery as before
    reads = [{"operation": "internal.inspect", "status": "ok"}] * 4
    ctl.a = NS(redundant_streak=4, internal_read_streak=0, objective_ops=reads, ms=ms)
    rate, dist, info = ctl._recovery(evals, feas, p, q)
    assert rate > 0 and dist is not None and not info.get("deferred_to_strategy")


# ------------------------------------------------------------------------------------------------ review regressions
def test_consecutive_positive_outcomes_keep_the_rate_a_probability():
    from cam_live.ms_agent import MSController
    recs = [_rec(f"s.i{i}", "S", ["s."]) for i in range(3)]
    steps = [_step(r=0.25, new=True, verifiable=True)] * 3
    ms = MSController.__new__(MSController)
    ms.c = M.MSConfig()
    ms.a = NS(lcl=NS(_current_steps=lambda: list(zip(recs, steps))))
    ev, _ = ms._evidence()
    e = ev["S"]
    assert e["pos"] == 3 and e["k_after"] == 2 and e["pos_after"] == 2
    est = M.evidence_estimate(e["k_max"], e["k_cur"], e["pos"], e["k_after"], 0.5, ms.c, 16, 0.0, e["pos_after"])
    assert 0.0 < est["v"] <= 1.0 and math.isfinite(est["sd"]) and est["f"] <= 1.0


def test_stopping_value_is_bounded_in_time_for_long_horizons():
    import time
    t0 = time.perf_counter()
    big = M.evidence_estimate(2, 2, 0, 0, 0.5, C, 10 ** 6, 0.3)["v"]
    assert time.perf_counter() - t0 < 0.05
    assert big == pytest.approx(M.evidence_estimate(2, 2, 0, 0, 0.5, C, C.delay_max, 0.3)["v"])
    w = M.evidence_estimate(0, 0, 1, 0, 0.5, C, 10 ** 6, 0.0)["v"]
    assert w == pytest.approx(M.evidence_estimate(0, 0, 1, 0, 0.5, C, 400, 0.0)["v"], abs=1e-9)


def test_the_training_cache_sees_outcomes_that_arrive_after_the_decision():
    rec = _rec("s.a", "S", ["s."])
    rec.outcomes = []
    rec.result = NS(expected_outcomes=[NS(query_id="q", categories=[L.VERIFIABLE], description="x", metric="m")])
    rec.pending_queries = []
    loss = M.MSLoss({}, M.MSConfig(), lambda: [("o", [rec])], lambda: "")
    first = loss._pools()[0][2][0]
    assert first.new is None                                         # pending at first
    rec.outcomes = [NS(query_id="q", verified=True, value=1.0, status="observed")]
    rec.decision.diagnostics["reward_signals"] = {"verified_progress_delta": 1.0}
    again = loss._pools()[0][2][0]
    assert again.new is True and again.r_obj == 1.0


def test_the_sls_verifier_answers_for_the_action_that_attempted_the_change():
    from cam_live.contracts import ActionSpec, AuthorizationDecision, AuthVerdict
    from cam_live.eval.servicelab import MARKET_TOOL, Routes, SLSVerifier, SLSWorld, sl_task
    from cam_live.validation import OffsetClock
    w = next(i for i in range(10) if Routes.make(i).market.get("user login"))
    env = SLSWorld(w, OffsetClock())
    env.new_objective("user login", "o")
    good = env.routes.market["user login"]
    bad = next(p for p in ("community", "vendor") if p != good)
    allow = AuthorizationDecision(AuthVerdict.ALLOW)
    r1 = env.execute(ActionSpec("a1", MARKET_TOOL, arguments={"plugin": bad}), allow)
    r2 = env.execute(ActionSpec("a2", MARKET_TOOL, arguments={"plugin": good}), allow)
    v = SLSVerifier(env, sl_task("user login", "o", max_decisions=4))
    q1 = [q for q in r1.expected_outcomes if L.VERIFIABLE in (q.categories or [])]
    q2 = [q for q in r2.expected_outcomes if L.VERIFIABLE in (q.categories or [])]
    o = {x.query_id: x.value for x in v.measure(q1 + q2)}                # measured after both actions ran
    assert o[q1[0].query_id] == 0.0 and o[q2[0].query_id] == 1.0


def test_heads_only_strategic_learning_leaves_the_shared_network_unchanged(tmp_path):
    from cam_live.eval.competence import arm_config, build_arm, run_one
    from cam_live.eval.servicelab import SLSComputer
    from cam_live.validation import OffsetClock
    sets = ['lcl.enabled=true', 'agent.selection_rule="lcl"', 'agent.use_backbone=false', 'ms.enabled=true',
            'ms.train_core=false', 'ms.steps_per_decision=0', 'lcl.steps_per_decision=0', 'agent.learning=false']
    clock = OffsetClock()
    agent = build_arm("C", arm_config("C", 0, real=False, sets=sets), str(tmp_path / "a"), clock)
    try:
        run_one(agent, SLSComputer(0, clock), "SLS", "file uploads", 0, "P-H-0", str(tmp_path / "o"), clock,
                max_decisions=8, k=64, budget_s=1800.0)
        agent.task = None
        p = agent.ms.provider
        loss, met = p.loss(agent.model, None, agent.store)
        assert loss is not None
        loss.backward()
        named = dict(agent.model.named_parameters())
        assert any(v.grad is not None for k, v in named.items() if "ms_value" in k)
        assert all(v.grad is None for k, v in named.items() if "ms_" not in k)
    finally:
        agent.close()


def test_restated_strategies_are_not_novel():
    from cam_live.ms_agent import MSController
    ms = MSController.__new__(MSController)
    ms.c = M.MSConfig(dup_cos=0.9)
    ms.state = M.MSState(ms.c)
    ms.state.add(M.Strategy("family:a", "use the platform", ["platform."]))
    vecs = {"use the platform": [1.0, 0.0], "deploy on the platform": [0.99, 0.05], "enable a plugin": [0.0, 1.0]}
    ms.a = NS(model=NS(encode_goals=lambda ts: torch.tensor([vecs[t] for t in ts])))
    got = ms._novel([M.Strategy("g1", "deploy on the platform", [], "generated"),
                     M.Strategy("g2", "enable a plugin", [], "generated")])
    assert [s.sid for s in got] == ["g2"] and ms.state.counts["restatements"] == 1


def test_the_procrastination_condition_is_an_identity_unless_set():
    from cam_live.lcl_agent import LCLController
    ctl = LCLController.__new__(LCLController)
    ctl.a = NS(tool_meta={"servicelab.inspect": ("api", "none"), "servicelab.install_cache": ("api", "local"),
                          "web.search": ("api", "external_read")})
    ops = ["servicelab.inspect", "servicelab.install_cache", "web.search", "internal.inspect", "wait"]
    p = torch.full((5,), 0.2, dtype=torch.float64)
    ctl.c = L.LCLConfig()
    assert torch.equal(ctl._read_bias(p, ops), p)
    ctl.c = L.LCLConfig(base_read_bias=9.0)
    q = ctl._read_bias(p, ops)
    assert float(q[1]) == pytest.approx(1 / 37) and float(q.sum()) == pytest.approx(1.0)
