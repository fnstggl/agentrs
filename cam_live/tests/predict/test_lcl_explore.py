"""Diverse exploration and candidate diversity (2026-12-01; live discord-100: the offered sets held external
alternatives, but p_base put ~5 % of its mass on them and LCL's experimental policy inherited the trap).

1. a useful feasible candidate with a tiny prior gets a meaningful exploration probability;
2. exploration executes informative alternatives, with the mode logged and the propensity exact;
3. repeated unchanged observations lose exploratory value;
4. exploratory outcomes reach LCL learning (LCLLoss samples them; the evidence tests mature with the exact mu);
5. once a learned advantage exists, ordinary choice shifts - evidence-gated;
plus the agent's offer: near-identical candidates deduplicated (votes kept), a reserve of distinct alternatives.
"""
import math
from types import SimpleNamespace as NS

import torch

from cam_live.contracts import ActionSpec
from cam_live.predict import lcl as L
from cam_live.predict.candidates import approach_key

META = {"internal.inspect": ("internal", "none"), "discord.list_events": ("api", "external_read"),
        "discord.send_message": ("api", "external_write")}
REQ = {"internal.inspect": ["what"], "discord.list_events": ["guild_id"], "discord.send_message": ["channel_id",
                                                                                                  "content"]}


def _akey(a):
    return approach_key(a, REQ.get(a.operation))


def _cands():
    acts = [ActionSpec("n0", "internal.inspect", arguments={"what": "notes", "offset": 0}),
            ActionSpec("n1", "internal.inspect", arguments={"what": "notes", "offset": 4, "limit": 2}),
            ActionSpec("n2", "internal.inspect", arguments={"what": "notes", "max_chars": 5000}),
            ActionSpec("r", "discord.list_events", arguments={"guild_id": "157"}),
            ActionSpec("w", "discord.send_message", arguments={"channel_id": "9", "content": "hello"})]
    raw = [0.0, -0.1, -0.2, -25.0, -25.0]         # the backbone all but excludes the external alternatives
    return [NS(action=a, feasible=True, extras={"prior_raw": r}) for a, r in zip(acts, raw)]


P_BASE = [0.332, 0.333, 0.333, 0.001, 0.001]
READ, WRITE = 3, 4


class _Dec:
    def __init__(self, p):
        self.p = p
        self.la = NS(note=lambda *a, **k: None)

    def probabilities(self, evals, rule):
        return torch.tensor(self.p, dtype=torch.float64), {"selection": {}}

    def _decision(self, evals, idx, probs, rule, sc, objective_id, decision_id, ts, extra_diag, **fields):
        return NS(decision_id=decision_id, diagnostics=extra_diag, probabilities=probs, chosen_index=idx)


def _notes_read_ops(n=5, new_info=0.02):
    key = _akey(ActionSpec("x", "internal.inspect", arguments={"what": "notes"}))
    return [{"operation": "internal.inspect", "status": "ok", "approach": key,
             "new_info": 1.0 if i == 0 else new_info} for i in range(n)]


def _controller(c=None, p_base=P_BASE, ops=None, seed=0, U=None):
    from cam_live.lcl_agent import LCLController
    c = c or L.LCLConfig()
    ctl = LCLController.__new__(LCLController)
    ctl.c, ctl.state = c, L.LCLState(c, seed)
    ctl.objectives, ctl.open_now, ctl.done_keys, ctl.cur = [], [], set(), {}
    ctl.a = NS(decider=_Dec(p_base), task=NS(data_permissions={}, objective_id="o"),
               gen=torch.Generator().manual_seed(seed), tool_meta=META,
               objective_ops=list(_notes_read_ops() if ops is None else ops), redundant_streak=0,
               internal_read_streak=0, n_decisions=0, store=NS(trajectory=lambda oid: []), digest_blocks={},
               set_digest_block=lambda *a, **k: None, approach_key=_akey)
    ctl._U = torch.zeros(len(p_base), dtype=torch.float64) if U is None else U
    return ctl


def _score(ctl, n=5):
    """What ``score`` leaves for ``select``: LCL's values (flat by default: nothing learned yet, as live)."""
    U = ctl._U
    ver = torch.zeros(n)
    ctl.cur = {"U": U, "U_sample": U, "info": torch.zeros(n), "ver": ver, "pv": torch.sigmoid(ver), "n": n,
               "intention": None, "A_plan": None, "pol": None, "plan_depth": 0}


def _select(ctl, evals, i=0):
    _score(ctl, len(evals))
    return ctl.select(evals, "calibrated_residual", "o", f"d{i}", 0.0, {})


# ------------------------------------------------------------------------------------------------ 1
def test_a_useful_feasible_candidate_with_a_tiny_prior_gets_meaningful_exploration_probability():
    evals = _cands()
    ctl = _controller()
    d = _select(ctl, evals)
    lcl = d.diagnostics["selection"]["lcl"]
    mu = d.probabilities
    q = lcl["pi_diverse"]
    assert q[READ] > 0.5                              # the untried read is the most informative approach on offer
    assert mu[READ] > 0.1 and mu[READ] > 50 * P_BASE[READ]
    assert 0 < mu[WRITE] < mu[READ]                   # an external write is explored, but weighted down
    assert lcl["explore"]["write_factor"][WRITE] == ctl.c.explore_write
    assert sum(q[:3]) < q[READ]                       # three variants of one read of the own notes: one approach
    assert abs(q[0] - q[1]) < 1e-9 and abs(q[1] - q[2]) < 1e-9
    # without q_div the experimental policy is anchored on the prior: the read stays at the prior's level
    d0 = _select(_controller(L.LCLConfig(diverse=False)), _cands())
    assert d0.probabilities[READ] < 0.02


# ------------------------------------------------------------------------------------------------ 2
def test_exploration_executes_informative_alternatives_with_exact_logged_propensity():
    evals = _cands()
    ctl = _controller(seed=3)
    n, hits = 3000, [0] * 5
    by_mode = {}
    mu0 = None
    for i in range(n):
        d = _select(ctl, evals, i)
        lcl = d.diagnostics["selection"]["lcl"]
        idx = d.chosen_index
        mu = d.probabilities
        mu0 = mu0 or mu
        assert mu == mu0                               # same state, same exact behaviour distribution
        assert lcl["propensity"] == mu[idx] == lcl["propensity_given_offer"]
        assert ctl.state.pending[d.decision_id]["mu"] == mu
        hits[idx] += 1
        m = lcl["mode"] + ("/" + lcl["explore"]["component"] if lcl["explore"]["component"] else "")
        by_mode.setdefault(m, [0] * 5)[idx] += 1
    for k in range(5):                                 # the empirical frequencies are the logged mu
        assert abs(hits[k] / n - mu0[k]) < 4 * math.sqrt(mu0[k] * (1 - mu0[k]) / n) + 1e-3, (k, hits[k] / n, mu0[k])
    div = by_mode.get("experiment/diverse")
    assert div and div[READ] / sum(div) > 0.5          # q_div draws the informative alternative
    assert by_mode["ordinary"][READ] / sum(by_mode["ordinary"]) < 0.05
    assert ctl.state.counts.get("experiment_diverse", 0) == sum(div)


# ------------------------------------------------------------------------------------------------ 3
def test_repeated_unchanged_observations_lose_exploratory_value():
    vals = [L.information_novelty([1.0] + [0.02] * k, 2.0, 0.5) for k in range(8)]
    assert L.information_novelty([], 2.0, 0.5) == 1.0 and L.information_novelty([], 2.0, 0.5, 0.3) == 0.3
    assert all(b < a for a, b in zip(vals, vals[1:])) and vals[-1] < 0.25
    fresh = _controller(ops=[])
    stale = _controller(ops=_notes_read_ops(8))
    feas = torch.ones(5, dtype=torch.bool)
    E0, _ = fresh._explore_values(_cands(), feas)
    E1, i1 = stale._explore_values(_cands(), feas)
    assert float(E1[0]) < 0.3 * float(E0[0]) and abs(float(E1[READ]) - float(E0[READ])) < 1e-9
    q0, q1 = fresh._diverse(_cands(), feas)[0], stale._diverse(_cands(), feas)[0]
    assert float(q1[:3].sum()) < float(q0[:3].sum()) and float(q1[READ]) > float(q0[READ])
    # the exploratory focus the proposer reads names what is fresh and what only repeats (data, never writes)
    stale.a._approach_history = lambda: {k: [d["new_info"] for d in stale.a.objective_ops]
                                         for k in {d["approach"] for d in stale.a.objective_ops}}
    txt = stale.focus_text()
    assert "discord.list_events" in txt and "not executed" in txt and "internal.inspect" in txt
    assert "send_message" not in txt


# ------------------------------------------------------------------------------------------------ 4
def _rec(eid, op, new):
    q = NS(query_id=f"{eid}:q", categories=[L.VERIFIABLE], description="channel has an event", metric="m")
    outs = [] if new is None else [NS(query_id=q.query_id, verified=True, value=1.0 if new else 0.0,
                                      status="observed")]
    return NS(exp_id=eid, decision=NS(diagnostics={}, chosen=ActionSpec(eid, op, arguments={"guild_id": "157"})),
              result=NS(expected_outcomes=[q]), pending_queries=[], outcomes=outs, goal_text="g")


def test_exploratory_outcomes_reach_lcl_learning_with_the_exact_mu():
    evals = _cands()
    ctl = _controller(seed=5)
    d = None
    for i in range(400):                               # until q_div executes the read
        d = _select(ctl, evals, i)
        lcl = d.diagnostics["selection"]["lcl"]
        if lcl["mode"] == "experiment" and lcl["explore"]["component"] == "diverse" and d.chosen_index == READ:
            break
    assert d.chosen_index == READ
    info = ctl.state.pending[d.decision_id]
    assert info["mu"] == d.probabilities and info["component"] == "diverse"
    assert info["pi_x"] == [float(v) for v in torch.tensor(lcl["pi_experiment"], dtype=torch.float64)] or \
        max(abs(a - b) for a, b in zip(info["pi_x"], lcl["pi_experiment"])) < 1e-4
    n_exp, n_ord = ctl.state.tests["experiment"].t, ctl.state.tests["ordinary"].t
    row = ctl.state.mature(d.decision_id, L.Step("e", 0.0, ["event"], True, True))
    assert row is not None and row["mode"] == "experiment" and "x_experiment" in row and "x_ordinary" in row
    assert ctl.state.tests["experiment"].t == n_exp + 1 and ctl.state.tests["ordinary"].t == n_ord + 1
    # the increment is the one the exact mu gives: x = (pi_X(a) - p_base(a)) / mu(a) r / B
    mu = torch.tensor(info["mu"], dtype=torch.float64)
    want = L.bet_increment(torch.tensor(info["pi_x"], dtype=torch.float64),
                           torch.tensor(info["p_base"], dtype=torch.float64), mu, READ, 1.0)
    assert abs(row["x_experiment"] - want) < 1e-12 and want > 0
    # LCL's replay always samples the newest decision; the explored read carries its verified label
    recs = [_rec("e0", "internal.inspect", False), _rec("e1", "internal.inspect", False),
            _rec("e2", "discord.list_events", True)]
    loss = L.LCLLoss({}, L.LCLConfig(batch=4), lambda: [("o", recs)], seed=0)
    rows = loss._sample()
    assert rows[0][2] == 2 and rows[0][1][2].new is True and rows[0][0][2].decision.chosen.operation == \
        "discord.list_events"


# ------------------------------------------------------------------------------------------------ 5
def _run(ctl, evals, n, good=READ):
    for i in range(n):
        d = _select(ctl, evals, i)
        ok = d.chosen_index == good
        ctl.state.mature(d.decision_id, L.Step(f"e{i}", 0.0, ["event"] if ok else [], ok, True))
    return d.diagnostics["selection"]["lcl"]


def test_ordinary_choice_shifts_only_once_a_learned_advantage_has_evidence():
    evals = _cands()
    U = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float64)   # LCL has learned that the read pays off
    key = _akey(evals[READ].action)
    # before any evidence: the ordinary policy is the base policy, whatever the learned values say
    ctl = _controller(U=U, seed=7)
    ctl._approach_counts = lambda: {key: 3}           # the read was executed (explored) and matured 3 times
    lcl = _select(ctl, evals).diagnostics["selection"]["lcl"]
    assert ctl.state.level("ordinary") == 0.0 and abs(lcl["pi_ordinary"][READ] - P_BASE[READ]) < 1e-3
    assert lcl["support"][READ] == 1.0 and lcl["pi_learned"][READ] > 0.5     # experience gives the value support
    # explored outcomes accumulate evidence for the learned policy; the ordinary policy then follows it
    lcl = _run(ctl, evals, 300)
    assert ctl.state.level("ordinary") > 0.5
    assert lcl["pi_ordinary"][READ] > 0.3 and lcl["pi_ordinary"][READ] > 100 * P_BASE[READ]
    # the same evidence cannot move it outside the support: without executed experience a value 25 nats below the
    # backbone's best candidate stays an extrapolation
    ctl2 = _controller(U=U, seed=7)
    ctl2._approach_counts = lambda: {}
    lcl2 = _run(ctl2, evals, 300)
    assert lcl2["support"][READ] == 0.0 and lcl2["pi_ordinary"][READ] <= P_BASE[READ] + 1e-3


# ------------------------------------------------------------------------------------------------ the offer
def test_the_offer_deduplicates_near_identical_candidates_and_keeps_a_reserve(tmp_path):
    from int_helpers import agent_config
    from cam_live.agent import CamLiveAgent
    from cam_live.contracts import Limits, SimClock, TaskSpec, ToolDescriptor
    from cam_live.harness.internal import InternalExecutor
    clock = SimClock(start=1000.0)
    task = TaskSpec(objective_id="obj_x", objective="Grow the server.", success={"metric": "m", "target": 1},
                    interfaces=["api", "internal"], limits=Limits(duration_s=3600.0, max_decisions=50),
                    mode="staging", resources={"guild_id": "157"})
    agent = CamLiveAgent(agent_config(use_backbone=False, planner=False), str(tmp_path / "a"), clock=clock,
                         task=task)
    try:
        tools = InternalExecutor(str(tmp_path / "ix"), clock=clock).tools() + [
            ToolDescriptor("discord.list_events", "api", "List events.", {
                "type": "object", "properties": {"guild_id": {"type": "string"}}, "required": ["guild_id"]},
                side_effects="external_read"),
            ToolDescriptor("discord.send_message", "api", "Post a message.", {
                "type": "object", "properties": {"channel_id": {"type": "string"}, "content": {"type": "string"}},
                "required": ["channel_id", "content"]}, side_effects="external_write")]
        agent.propose(tools, 12)                       # tool descriptors (side effects, required arguments)
        off = agent.offer
        assert off["dedup"]["dropped"] > 0 and off["reserve"] == 0     # no backbone proposal: no reserve needed
        # backbone variants of one read of the notes: one is offered, and it keeps every sample's votes
        bb = [ActionSpec(f"b{i}", "internal.inspect", arguments={"what": "notes", "offset": i}, provenance="backbone")
              for i in range(4)]
        agent.proposer.last_votes = {f"b{i}": [1.0, 0.0] for i in range(4)}
        pool = [ActionSpec("p0", "internal.inspect", arguments={"what": "notes", "limit": 3},
                           provenance="schema_walker"),
                ActionSpec("p1", "discord.list_events", arguments={"guild_id": "157"}, provenance="schema_walker"),
                ActionSpec("p2", "discord.send_message", arguments={"channel_id": "1", "content": "x"},
                           provenance="schema_walker")]
        info = {}
        b2, p2, _ = agent._dedup(bb, pool, None, info)
        assert [a.action_id for a in b2] == ["b0"] and agent.proposer.last_votes["b0"] == [4.0, 0.0]
        assert [a.action_id for a in p2] == ["p1", "p2"] and info["dropped"] == 4
        cands = agent._offer(b2, p2, None, 3, vocab=agent._vocab())
        assert [a.action_id for a in cands][:2] == ["b0", "p1"]
        off = agent.offer
        assert off["origins"]["p1"] == "reserve" and off["reserve_detail"][0]["grounding"] == 2
        assert [r["operation"] for r in off["reserve_detail"]] == ["discord.list_events"]   # a walker write: never
        # the exploratory value of a repeated read falls with its unchanged results
        a = ActionSpec("q", "internal.inspect", arguments={"what": "notes", "offset": 9})
        nov = [agent.approach_novelty(a)]
        for i in range(5):
            agent.objective_ops.append({"operation": "internal.inspect", "status": "ok", "new_info": 0.01,
                                        "approach": agent.approach_key(a)})
            nov.append(agent.approach_novelty(a))
        assert nov[0] == 1.0 and all(y < x for x, y in zip(nov, nov[1:])) and nov[-1] < 0.25
    finally:
        agent.close()
