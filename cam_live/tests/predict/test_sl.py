"""Superlearner phase 1 (docs/SUPERLEARNER.md §4.1): targeted CPU tests.

1. the actor's gradients reach ``sl_actor`` only (not ``predict_policy``, R_psi, the core); the reward head's reach the core;
2. the offer keeps its size, the backbone and skill slots; actor / explore slots come out of the policy-ranked share;
3. memory retrievals pass the feasibility filter and the validator; grounding failures are logged by reason;
4. the search policy improves the actor through the KL on a toy world where search knows better (a preparation);
5. imagined values never become value / consequence / reward targets;
6. pi_S reaches the ordinary policy only with its own evidence; mu stays exact; pending / restore round trip;
7. information gain prefers learnable uncertainty over aleatoric noise, and never enters pi_S;
8. checkpoint and lifetime round trips; older checkpoints load; disabled = no superlearner at all.
"""
import math
import os
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from cam_live.contracts import ActionSpec
from cam_live.predict import lcl as L
from cam_live.predict import sl as S
from cam_live.predict.sl_search import latent_search, search_policy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))         # test_lcl_explore's controller helpers


# ------------------------------------------------------------------------------------------------ helpers
def _sl_config(tmp=None, **sl):
    from int_helpers import agent_config
    cfg = agent_config(use_backbone=False, planner=False, selection_rule="lcl")
    cfg.sections["lcl"] = {"enabled": True}
    cfg.sections["superlearner"] = {"enabled": True, **sl}
    return cfg


def _task(**res):
    from cam_live.contracts import Limits, TaskSpec
    return TaskSpec(objective_id="obj_sl", objective="Grow the server.", success={"metric": "m", "target": 1},
                    interfaces=["api", "internal"], limits=Limits(duration_s=3600.0, max_decisions=50),
                    mode="staging", resources={"guild_id": "157", **res})


def _agent(tmp_path, name="a", cfg=None, **res):
    from cam_live.agent import CamLiveAgent
    from cam_live.contracts import SimClock
    clock = SimClock(start=1000.0)
    return CamLiveAgent(cfg or _sl_config(), str(tmp_path / name), clock=clock, task=_task(**res))


def _tools(tmp_path, clock=None):
    from cam_live.contracts import SimClock, ToolDescriptor
    from cam_live.harness.internal import InternalExecutor
    return InternalExecutor(str(tmp_path / "ix"), clock=clock or SimClock(start=1000.0)).tools() + [
        ToolDescriptor("discord.list_events", "api", "List events.", {
            "type": "object", "properties": {"guild_id": {"type": "string"}}, "required": ["guild_id"]},
            side_effects="external_read"),
        ToolDescriptor("discord.list_bans", "api", "List bans.", {
            "type": "object", "properties": {"guild_id": {"type": "string"}}, "required": ["guild_id"]},
            side_effects="external_read"),
        ToolDescriptor("discord.get_member", "api", "Get a member.", {
            "type": "object", "properties": {"user": {"type": "string"}}, "required": ["user"]},
            side_effects="external_read", available=False),
        ToolDescriptor("discord.send_message", "api", "Post a message.", {
            "type": "object", "properties": {"channel_id": {"type": "string"}, "content": {"type": "string"}},
            "required": ["channel_id", "content"]}, side_effects="external_write")]


def _lab_loss(lab_rig, **c):
    from cam_live.predict.lcl import LCLConfig, attach_lcl_heads
    from cam_live.predict.sl_loss import SuperLearnerLoss
    rig = lab_rig(n_lifetimes=2, n_decisions=6)
    model = rig.model
    lcl_heads = attach_lcl_heads(model, LCLConfig(), 0)
    cfg = S.SLConfig(enabled=True, **{"batch": 4, "reanalyse_depth": 1, "reanalyse_k": 2, **c})
    slh = S.attach_sl_heads(model, cfg, 0)
    by = {}
    for r in rig.records:
        by.setdefault(r.objective_id, []).append(r)
    trajs = list(by.items())
    loss = SuperLearnerLoss(slh, lcl_heads, cfg, lambda: trajs, transition=lambda: model.heads["predict_transition"],
                            depth=lambda: 1, seed=0)
    return rig, model, slh, lcl_heads, loss


def _grads(model, loss):
    named = [(n, p) for g, ps in model.param_groups().items() for p in ps if p.requires_grad
             for n in [g + ":" + str(id(p))]]
    gs = torch.autograd.grad(loss, [p for _, p in named], allow_unused=True, retain_graph=True)
    return {id(p): g for (_, p), g in zip(named, gs)}


def _nonzero(grads, module):
    return any(grads.get(id(p)) is not None and float(grads[id(p)].abs().sum()) > 0 for p in module.parameters())


# ------------------------------------------------------------------------------------------------ 1. gradients
def test_actor_gradients_reach_the_actor_only_and_the_reward_head_reaches_the_core(lab_rig):
    rig, model, slh, lcl_heads, prov = _lab_loss(lab_rig, w_reward=0.0)
    model.train()
    loss, m = prov.loss(model, None, rig.store)
    assert loss is not None and m["reanalysed"] >= 1 and "kl" in m and "imag_kl" in m and "proto" in m
    g = _grads(model, loss)
    assert _nonzero(g, slh["sl_actor"].policy) and _nonzero(g, slh["sl_actor"].proto)
    for name in ("predict_policy", "predict_transition", "lcl_value", "lcl_verified", "sl_reward"):
        assert not _nonzero(g, model.heads[name]), name
    exp = model.param_groups()["experiential"]
    assert all(g.get(id(p)) is None or float(g[id(p)].abs().sum()) == 0 for p in exp)        # stop-gradient at z, b
    if "reward" in model.param_groups():
        assert all(g.get(id(p)) is None for p in model.param_groups()["reward"])            # R_psi never
    # the real-consequence reward head: it reaches the core (as LCL's losses do)
    rig2, model2, slh2, _, prov2 = _lab_loss(lab_rig, w_reward=1.0, w_imag=0.0, w_proto=0.0, prior_weight=0.0)
    model2.train()
    loss2, m2 = prov2.loss(model2, None, rig2.store)
    assert m2["reward_rows"] > 0
    g2 = _grads(model2, loss2)
    assert _nonzero(g2, slh2["sl_reward"])
    assert any(g2.get(id(p)) is not None and float(g2[id(p)].abs().sum()) > 0
               for p in model2.param_groups()["experiential"])
    assert not _nonzero(g2, model2.heads["predict_policy"])
    # validation (no gradient): no loss - the actor's KL never gates promotion
    with torch.no_grad():
        assert prov.loss(model, None, rig.store)[0] is None


# ------------------------------------------------------------------------------------------------ 2. the offer
def test_slots_keep_the_offer_size_and_never_displace_backbone_or_skills(tmp_path):
    agent = _agent(tmp_path)
    try:
        tools = _tools(tmp_path)
        cands = agent.propose(tools, 12)                       # the full path: memory, slots, logging
        org = agent.offer["origins"]
        n = len(cands)
        assert n == min(12, agent.offer["pool"]) and agent.offer["actor"] == 4 and agent.offer["explore"] == 2
        assert sum(1 for v in org.values() if v == "actor") == 4 and not agent.offer["tracked"]
        ev = agent.evaluate(cands)
        dec = agent.select(ev)
        sl = dec.diagnostics["selection"]["lcl"]["sl"]
        assert sl["search"]["depth"] >= 1 and len(sl["pi_search"]) == n and dec.diagnostics["sl_pool"] is not None
        assert dec.diagnostics["offer"]["origins"].count("actor") == 4
        # synthetic offer: two backbone proposals, two skills, 24 walker reads (no reserve candidate)
        bb = [ActionSpec(f"b{i}", "internal.inspect", arguments={"what": "notes", "q": i}, provenance="backbone")
              for i in range(2)]
        pool = [ActionSpec(f"s{i}", "skill.run", arguments={"skill_id": f"k{i}"}, provenance="skill_library")
                for i in range(2)]
        pool += [ActionSpec(f"p{i}", "internal.inspect", arguments={"what": "notes", "offset": i},
                            provenance="schema_walker") for i in range(24)]
        probs = torch.linspace(1.0, 0.1, len(pool), dtype=torch.float64)
        probs = probs / probs.sum()
        st = agent.rng.getstate()
        sl_ctl, agent.sl = agent.sl, None
        base = agent._offer(bb, pool, probs, 16)
        off0 = dict(agent.offer)
        agent.sl = sl_ctl
        agent.rng.setstate(st)
        sl_ctl.begin_offer(agent._items())
        got = agent._offer(bb, pool, probs, 16)
        off1 = dict(agent.offer)
        assert len(got) == len(base) == 16
        assert [a.action_id for a in got[:2]] == ["b0", "b1"]                    # backbone slots untouched
        assert {"s0", "s1"} <= {a.action_id for a in got}                         # skill slots untouched
        o = off1["origins"]
        assert [o[x] for x in ("b0", "b1", "s0", "s1")] == ["backbone", "backbone", "skill", "skill"]
        assert sum(v == "actor" for v in o.values()) == 4 and sum(v == "explore" for v in o.values()) == 2
        assert off1["random"] == off0["random"] and off1["policy_ranked"] == off0["policy_ranked"] - 6
        assert off0["tracked"] is False and len({a.action_id for a in got}) == 16
    finally:
        agent.close()


# ------------------------------------------------------------------------------------------------ 3. memory
def test_memory_retrievals_pass_feasibility_and_grounding_failures_are_logged(tmp_path):
    cfg = _sl_config(memory_min_cos=-1.0, memory_k=8)
    agent = _agent(tmp_path, cfg=cfg, authorized_tools=["internal", "discord.list_events", "discord.get_member",
                                                         "discord.send_message"])
    try:
        tools = _tools(tmp_path)
        agent.propose(tools, 8)                                  # tool descriptors (side effects)
        agent.set_action_validator(lambda a: ["unknown guild"] if a.arguments.get("guild_id") == "999" else [])
        st = agent.sl.state
        st.memory.clear()
        for a in (ActionSpec("m1", "discord.list_events", arguments={"guild_id": "157"}),
                  ActionSpec("m2", "discord.get_member", arguments={"user": "x"}),
                  ActionSpec("m4", "discord.list_events", arguments={"guild_id": "999"}),
                  ActionSpec("m5", "discord.list_bans", arguments={"guild_id": "157"})):
            st.remember(a, "executed", 0)
        st.memory["discord.send_message:{}"] = {"spec": {"operation": "discord.send_message", "modality": "api",
                                                          "arguments": {"channel_id": "9", "content": "hi"}},
                                                 "n": 1, "src": "proposed", "t": 0}
        items = agent._items()
        b = agent._belief(items)
        out = agent.sl.retrieve(items, b, [], tools, 1000.0, "axx")
        assert [(x.operation, x.arguments) for x in out] == [("discord.list_events", {"guild_id": "157"})]
        assert out[0].provenance == "memory" and out[0].action_id.startswith("axx_m")
        info = agent.sl.offer["memory"]
        assert info["retrieved"] == 5 and info["accepted"] == 1
        assert info["failures"] == {"tool_unavailable": 1, "external_write_excluded": 1, "validator_refused": 1,
                                    "tool_not_authorized": 1}
        assert st.counts["grounding_failures"]["validator_refused"] == 1
        # a pool that already holds the action: nothing retrieved twice
        again = agent.sl.retrieve(items, b, out, tools, 1000.0, "axy")
        assert all(x.arguments != {"guild_id": "157"} or x.operation != "discord.list_events" for x in again)
        # an executed write never enters the memory
        n0 = len(st.memory)
        agent.sl.note_result(NS(chosen=ActionSpec("w", "discord.send_message", arguments={"channel_id": "1",
                                                                                         "content": "x"})),
                             NS(status="ok"))
        assert len(st.memory) == n0
    finally:
        agent.close()


# ------------------------------------------------------------------------------------------------ 4. toy world
D = 4


def _dl(b, e, g):
    return e + b.unsqueeze(-2) * torch.tensor([1.0, 0.0, 0.0, 0.0])


class _Value(torch.nn.Module):
    """Q(b, a): high for action 1 once the belief is prepared (b[0] > 0.5), low otherwise (two members)."""
    def forward(self, z):
        q = 6.0 * z[..., 2] * (z[..., 0] - 0.5)
        return torch.stack([q - 3.0, q - 3.0], -1)


class _Flat(torch.nn.Module):
    def __init__(self, v, n):
        super().__init__()
        self.v, self.n = v, n

    def forward(self, z):
        return torch.full(z.shape[:-1] + (self.n,), float(self.v))


class _Trans:
    """Two-member transition: action 0 ('prepare') moves the belief to where action 1 succeeds."""
    n_members = 2

    def __init__(self, effect=1.0, spread=0.01):
        self.effect, self.spread = effect, spread

    def __call__(self, z, dt, b):
        nxt = b.clone()
        nxt[..., 0] = nxt[..., 0] + self.effect * z[..., 1]
        mm = torch.stack([nxt, nxt + self.spread])
        return NS(member_mean=mm, member_log_var=torch.zeros_like(mm))


def _toy(actor, trans=None, value=None, depth=1, **kw):
    e_A = torch.zeros(1, 3, D)
    e_A[0, 0, 1] = 1.0
    e_A[0, 1, 2] = 1.0
    e_A[0, 2, 3] = 1.0
    model = NS(decision_latent=_dl)
    heads = {"lcl_value": value or _Value(), "lcl_verified": _Flat(0.0, 1)}
    b = torch.zeros(1, D)
    args = dict(b=b, h=torch.zeros(1, 1, D), pad=torch.ones(1, 1, dtype=torch.bool), e_A=e_A, dt_A=torch.ones(3),
                n_root=3, root_feas=torch.ones(3, dtype=torch.bool), allowed=torch.ones(3, dtype=torch.bool),
                e_goals=torch.zeros(1, D), w_goals=[1.0], w_ver=0.0, gamma=0.9, depth=depth, k_child=2, beta=3.0,
                scale=0.05, generator=torch.Generator().manual_seed(0))
    args.update(kw)
    res = latent_search(model, heads, actor, _Flat(-8.0, 2), trans or _Trans(), **args)
    z = _dl(b, e_A, None)
    return res, z, b


def test_the_search_policy_improves_the_actor_through_the_kl_on_a_toy_world():
    torch.manual_seed(0)
    actor = S.SLActor(D, hidden=16, proto_hidden=8)
    res, z, b = _toy(actor)
    t0 = res.t_means[:, 0]
    assert abs(float(t0[0] - t0[2])) < 1e-9 and float(t0[1]) < float(t0[0])   # LCL's values: no preparation seen
    assert int(torch.argmax(res.q_hat)) == 0 and float(res.q_hat[0]) > float(res.q_hat[2]) + 0.05
    opt = torch.optim.Adam(actor.parameters(), lr=0.02)
    ones = torch.ones(1, 3, dtype=torch.bool)
    p_first = None
    for it in range(120):                                  # policy iteration: reanalysed targets, KL steps
        with torch.no_grad():
            lg = actor.logits(z, ones, b)[0]
            r, _, _ = _toy(actor, root_logits=lg)
            pa = torch.softmax(lg.double(), -1)
            pol = search_policy(r, pa, None, torch.ones(3, dtype=torch.bool), 3.0, 1.0, 0.05)
        if p_first is None:
            p_first = pa.clone()
            assert float(pol["pi_s"][0]) > float(pa[0]) + 0.3                    # pi_S knows better
        loss = S.kl_on_set(pol["pi_s"][None], actor.logits(z, ones, b), ones).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    pa = torch.softmax(actor.logits(z, ones, b)[0].double(), -1)
    assert float(pa[0]) > 0.8 and float(p_first[0]) < 0.5                       # the actor learned the preparation
    # depth 2 with the actor re-sampling at imagined beliefs gives the same ranking
    r2, _, _ = _toy(actor, depth=2)
    assert r2.depth == 2 and int(torch.argmax(r2.q_hat)) == 0 and r2.nodes["S"].shape[1] == 2


def test_search_reduces_to_the_actor_with_an_uninformative_model_and_respects_support_and_budget():
    actor = S.SLActor(D, hidden=16, proto_hidden=8)
    res, z, b = _toy(actor, trans=_Trans(effect=0.0, spread=0.0), value=_Flat(-2.0, 2))
    pa = torch.softmax(actor.logits(z, torch.ones(1, 3, dtype=torch.bool), b)[0].double(), -1)
    pol = search_policy(res, pa, None, torch.ones(3, dtype=torch.bool), 3.0, 1.0, 0.05)
    assert float(pol["adv"].abs().max()) < 1e-9 and torch.allclose(pol["pi_s"], pa, atol=1e-9)
    # an action without support never gains mass from extrapolated values
    res, z, b = _toy(actor)
    sup = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64)
    pol = search_policy(res, pa, sup, torch.ones(3, dtype=torch.bool), 3.0, 1.0, 0.05)
    assert float(pol["adv"][0]) > 0 and float(pol["pi_s"][0]) <= float(pa[0]) + 1e-12
    # STEVE: a horizon whose members disagree loses its weight to h = 0
    T0 = torch.tensor([[0.10, 0.11, 0.10]])
    w_small = S.steve_combine([T0, torch.tensor([[0.5, 0.52, 0.5, 0.51]])])[2][0]
    w_large = S.steve_combine([T0, torch.tensor([[0.1, 0.9, 0.2, 0.8]])])[2][0]
    assert float(w_large[0]) > float(w_small[0]) and float(w_large[0]) > 0.99
    # budget: a deeper level is skipped (recorded) when it would exceed the budget
    rb, _, _ = _toy(actor, depth=3, budget_ms=0.0)
    assert rb.depth == 1 and rb.skipped.startswith("budget")


def test_kl_on_set_is_lightzeros_normalised_formula_with_no_gradient_outside_the_set():
    logits = torch.tensor([[0.3, -1.0, 2.0, 0.5]], requires_grad=True)
    mask = torch.tensor([[True, True, False, True]])
    t = torch.tensor([[0.5, 0.2, 0.0, 0.3]])
    loss = S.kl_on_set(t, logits, mask)
    pn = torch.softmax(logits[0, [0, 1, 3]], -1)                     # actor renormalised on the sampled set
    want = (t[0, [0, 1, 3]] * (torch.log(t[0, [0, 1, 3]]) - torch.log(pn))).sum()
    assert torch.allclose(loss[0], want, atol=1e-6)
    loss.sum().backward()
    assert float(logits.grad[0, 2]) == 0.0 and float(logits.grad.abs().sum()) > 0


# ------------------------------------------------------------------------------------------------ 5. labels
def test_imagined_values_never_become_value_consequence_or_reward_targets(lab_rig):
    rig, model, slh, lcl_heads, prov = _lab_loss(lab_rig, w_reward=1.0)
    model.train()
    loss, m = prov.loss(model, None, rig.store)
    g = _grads(model, loss)
    for name in ("lcl_value", "lcl_verified", "lcl_intent", "predict_transition", "predict_world"):
        assert not _nonzero(g, model.heads[name]), name                  # critic, consequence, dynamics: no target
    # the reward head's labels are the stored verified rewards: the same whatever the imagination predicts
    from cam_live.predict.sl_loss import SuperLearnerLoss

    class _Wild:
        n_members = 3

        def __call__(self, z, dt, b):
            mm = torch.stack([b + 50.0 * k for k in range(3)])
            return NS(member_mean=mm, member_log_var=torch.zeros_like(mm))
    p_a = SuperLearnerLoss(slh, lcl_heads, prov.c, prov.trajectories, transition=prov.transition, depth=lambda: 1)
    p_b = SuperLearnerLoss(slh, lcl_heads, prov.c, prov.trajectories, transition=lambda: _Wild(), depth=lambda: 1)
    _, ma = p_a.loss(model, None, rig.store)
    _, mb = p_b.loss(model, None, rig.store)
    assert ma["reward_bce"] == mb["reward_bce"] and ma["reward_y"] == mb["reward_y"]
    assert ma["kl"] != mb["kl"]                                         # the actor's target is what imagination moves


# ------------------------------------------------------------------------------------------------ 6. behaviour
def _ctl_with_sl(pi_s, pi_actor, w_fixed=-1.0, probe=True):
    from test_lcl_explore import _cands, _controller, P_BASE
    from cam_live.sl_agent import SuperLearner
    ctl = _controller(seed=5)
    sl = SuperLearner.__new__(SuperLearner)
    sl.c = S.SLConfig(enabled=True, w_fixed=w_fixed, probe=probe, ig_signal=False)
    sl.lcl = ctl
    sl.cur = {}
    for k in ("search", "actor"):
        ctl.state.tests[k] = L.RestartBetting(alpha=ctl.c.bet_alpha)
    ctl.a.sl = sl

    def arm():
        sl.cur = {"n": 5, "pi_s": torch.tensor(pi_s, dtype=torch.float64),
                  "pi_actor": torch.tensor(pi_actor, dtype=torch.float64), "ig": None, "diag": {}}
    return ctl, sl, arm, _cands(), P_BASE


def test_pi_s_reaches_the_ordinary_policy_only_with_evidence_and_mu_stays_exact():
    from test_lcl_explore import _controller, _select, _cands
    pi_s = [0.05, 0.05, 0.05, 0.8, 0.05]
    pi_a = [0.2, 0.2, 0.2, 0.2, 0.2]
    ctl, sl, arm, evals, pb = _ctl_with_sl(pi_s, pi_a)
    base = _controller(seed=5)                                  # the same controller without the superlearner
    arm()
    d = _select(ctl, evals, 0)
    d0 = _select(base, _cands(), 0)
    lc, lc0 = d.diagnostics["selection"]["lcl"], d0.diagnostics["selection"]["lcl"]
    assert lc["pi_ordinary"] == lc0["pi_ordinary"]               # no evidence for search: no ordinary influence
    assert lc["pi_probe"][3] > lc0["pi_probe"][3] + 0.05         # probes execute pi_S (its evidence)
    assert lc["sl"]["w_search"] == 0.0
    info = ctl.state.pending[d.decision_id]
    assert info["pi_s"] == pytest.approx(pi_s) and info["pi_actor"] == pytest.approx(pi_a)
    # Monte Carlo: draw frequencies match the logged mu
    n, hits, mu0 = 4000, [0] * 5, None
    for i in range(n):
        arm()
        dd = _select(ctl, evals, i + 1)
        hits[dd.chosen_index] += 1
        mu0 = dd.probabilities if mu0 is None else mu0
        assert dd.probabilities == pytest.approx(mu0, abs=1e-12)
    for k in range(5):
        se = math.sqrt(mu0[k] * (1 - mu0[k]) / n)
        assert abs(hits[k] / n - mu0[k]) < 4.5 * se + 1e-9
    # maturing: the search test (pi_S vs pi_L) and the actor's monitor test are updated
    row = ctl.state.mature(d.decision_id, L.Step(exp_id="e", r_obj=1.0, achieved=[], new=True, has_verifiable=True))
    assert "x_search" in row and "x_actor" in row and ctl.state.tests["search"].t == 1
    # with the search's evidence, pi_S moves the ordinary policy; the actor's level never gates anything
    for _ in range(300):
        ctl.state.tests["search"].update(0.9)
    assert ctl.state.level("search") >= 1.0
    arm()
    d2 = _select(ctl, evals, 9999)
    assert d2.diagnostics["selection"]["lcl"]["pi_ordinary"][3] > lc0["pi_ordinary"][3] + 0.3
    # restore_pending rebuilds the superlearner's entries from the logged diagnostics
    dec = NS(decision_id="dR", diagnostics=d2.diagnostics, probabilities=d2.probabilities, chosen_index=d2.chosen_index,
             exploration="lcl", candidates=[NS(extras={}) for _ in range(5)])
    ctl.state.pending.pop("dR", None)
    assert ctl.restore_pending(dec)
    assert ctl.state.pending["dR"]["pi_s"] == pytest.approx(ctl.state.pending[d2.decision_id]["pi_s"], abs=1e-6)
    # a fixed weight (matched evaluations): the ordinary policy is pi_S's mixture without evidence
    ctl3, _, arm3, ev3, _ = _ctl_with_sl(pi_s, pi_a, w_fixed=1.0)
    arm3()
    d3 = _select(ctl3, ev3, 0)
    assert d3.diagnostics["selection"]["lcl"]["pi_ordinary"] == pytest.approx(pi_s, abs=1e-4)


# ------------------------------------------------------------------------------------------------ 7. information gain
def test_information_gain_prefers_learnable_uncertainty_over_aleatoric_noise():
    from cam_live.predict.world import LatentTransition, transition_nll
    torch.manual_seed(0)
    d = 8
    tr = LatentTransition(d, hidden=32, n_members=3, seed=1, prior_scale=1.0)
    opt = torch.optim.Adam(tr.parameters(), lr=3e-3)
    zA = torch.zeros(d)
    zA[0] = 1.0
    zB = torch.zeros(d)
    zB[1] = 1.0                                                  # never taken
    g = torch.Generator().manual_seed(1)
    for _ in range(600):                                         # action A: a noisy outcome, observed often
        b = torch.zeros(64, d)
        nxt = b + 2.0 * torch.randn(64, d, generator=g)
        out = tr(zA.expand(64, d), torch.ones(64), b)
        loss, _ = transition_nll(out, nxt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        o = tr(torch.stack([zA, zB]), torch.ones(2), torch.zeros(2, d))
        ig = S.transition_ig(o.member_mean, o.member_log_var)
        total = (o.epistemic_var + o.aleatoric_var).mean(-1)
    assert float(total[0]) > float(total[1])                    # raw predictive variance would pick the noise ...
    assert float(ig[1]) > 3 * float(ig[0])                       # ... the information gain picks the learnable one
    # members that agree carry no information gain; BALD likewise
    mm = torch.ones(3, 5, d)
    assert float(S.transition_ig(mm, torch.zeros(3, 5, d)).abs().max()) == 0.0
    assert float(S.bald(torch.full((4, 3), 0.3)).abs().max()) < 1e-9 and float(S.bald(torch.tensor([[0.1, 0.9]]))) > 0.3
    # information gain never enters pi_S: the search's values and policy do not depend on its scales
    actor = S.SLActor(D, hidden=16, proto_hidden=8)
    r1, z, b = _toy(actor, ig_scales=(1.0, 1.0))
    r2, _, _ = _toy(actor, ig_scales=(1e-3, 1e3))
    assert torch.equal(r1.q_hat, r2.q_hat) and not torch.allclose(r1.ig_star, r2.ig_star)


# ------------------------------------------------------------------------------------------------ 8. state
def test_checkpoint_and_lifetime_round_trip_and_older_checkpoints_load(tmp_path):
    from cam_live.credit.checkpoint import LIFETIME_KEYS, warm_state
    a = _agent(tmp_path, "a")
    try:
        sl = a.sl
        sl.state.remember(ActionSpec("x", "discord.list_events", arguments={"guild_id": "1"}), "executed", 3)
        sl.state.norm.update(torch.tensor([0.1, 0.5, 0.9]))
        sl.state.ig_dyn.update(torch.tensor([0.3, 0.4]))
        sl.state.count_failure("validator_refused", 2)
        sl.state.last, sl.state.log = {"d": "dec_1"}, [{"d": "dec_1"}]
        a.lcl.state.tests["search"].update(0.5)
        with torch.no_grad():
            for p in sl.actor.parameters():
                p.add_(0.01)
        a.save(str(tmp_path / "ck"))
        ref = {k: v.detach().clone() for k, v in sl.actor.state_dict().items()}
        js = a._json_state()["superlearner"]
    finally:
        a.close()
    b = _agent(tmp_path, "b")
    try:
        b.load(str(tmp_path / "ck"))
        assert all(torch.equal(v, ref[k]) for k, v in b.sl.actor.state_dict().items())
        assert b.sl.state_dict() == js and b.lcl.state.tests["search"].t == 1
        assert b.sl.state.norm.scale() == pytest.approx(sl.state.norm.scale())
        # a continued lifetime keeps the memory and the statistics, not the source run's decisions
        assert "superlearner" in LIFETIME_KEYS["agent"]
        w = warm_state("agent", b._json_state(), {**b._json_state(), "superlearner": js})
        assert w["superlearner"]["memory"] == js["memory"] and w["superlearner"]["last"] == {} and \
            w["superlearner"]["log"] == [] and w["superlearner"]["counts"] == js["counts"]
    finally:
        b.close()
    # an older checkpoint (no superlearner): the heads and state start fresh
    from int_helpers import agent_config
    cfg0 = agent_config(use_backbone=False, planner=False, selection_rule="lcl")
    cfg0.sections["lcl"] = {"enabled": True}
    o = _agent(tmp_path, "o", cfg=cfg0)
    try:
        assert o.sl is None and "sl_actor" not in o.model.heads and \
            all(p.name != "superlearner" for p in o.learner.providers)          # disabled: nothing added
        o.save(str(tmp_path / "ck0"))
    finally:
        o.close()
    c = _agent(tmp_path, "c")
    try:
        fresh = {k: v.detach().clone() for k, v in c.sl.actor.state_dict().items()}
        c.load(str(tmp_path / "ck0"))
        assert all(torch.equal(v, fresh[k]) for k, v in c.sl.actor.state_dict().items())
        assert c.sl.state.memory == {} and "search" in c.lcl.state.tests and c.lcl.state.tests["search"].t == 0
    finally:
        c.close()


# ------------------------------------------------------------------------------------------------ review 2026-12-01
class _FlatHead(torch.nn.Module):
    def __init__(self, vals):
        super().__init__()
        self.v = torch.tensor(vals)

    def forward(self, z):
        return self.v.expand(*z.shape[:-1], len(self.v))


class _ZeroActor:
    def logits(self, z, mask, b, e_u=None):
        return z.sum(-1) * 0


class _StillTrans:
    n_members = 2

    def __call__(self, z, dt, b):
        mm = torch.stack([b + 0.0 * z, b + 0.0 * z])
        return NS(member_mean=mm, member_log_var=torch.zeros_like(mm))


def test_an_imagined_node_with_no_action_left_backs_up_its_bootstrap_value_not_zero():
    """A universe of 2 actions at depth 2: the second imagined node has nothing left to sample. Its horizons fall back
    to the bootstrapped Q(b, a), so every horizon's target stays near the flat value (it used to back up r + gamma 0,
    a low-variance target that STEVE trusted: q_hat 0.54 against 0.79 with 6 actions)."""
    model = NS(decision_latent=lambda b, e, g: e + b.unsqueeze(-2))
    heads = {"lcl_value": _FlatHead([1.0, 1.1, 0.9]), "lcl_verified": _FlatHead([0.0])}     # Q ~ 0.73
    q = {}
    for na in (2, 6):
        res = latent_search(model, heads, _ZeroActor(), _FlatHead([-2.0, -2.05, -1.95]), _StillTrans(),
                            b=torch.zeros(1, D), h=torch.zeros(1, 1, D), pad=torch.ones(1, 1, dtype=torch.bool),
                            e_A=torch.randn(1, na, D, generator=torch.Generator().manual_seed(1)), dt_A=torch.ones(na),
                            n_root=2, root_feas=torch.ones(2, dtype=torch.bool),
                            allowed=torch.ones(na, dtype=torch.bool), e_goals=torch.zeros(1, D), w_goals=[1.0],
                            w_ver=0.0, gamma=0.9, depth=2, k_child=6, beta=3.0, scale=0.1,
                            generator=torch.Generator().manual_seed(0))
        assert res.depth == 2
        assert float(res.t_means[0].min()) > 0.7
        q[na] = float(res.q_hat[0])
    assert q[2] > 0.7 and q[6] > 0.7


def test_review_fixes_memory_spec_weight_clamp_guarded_mixture_and_support_without_a_prior(tmp_path):
    from test_lcl_explore import _select, _cands
    from cam_live.contracts import ToolDescriptor
    # the stored spec keeps the action's own verification and its target; the key tells targets apart
    a1 = ActionSpec("x", "browser.click", modality="browser", arguments={"ref": "e1"}, target="https://a.example/")
    a1.verify.kind = "element_state"
    a1.verify.spec = {"changed": True}
    back = S.spec_from(S.spec_compact(a1))
    assert back.verify.kind == "element_state" and back.verify.spec == {"changed": True}
    assert back.target == "https://a.example/"
    a2 = ActionSpec("y", "browser.click", modality="browser", arguments={"ref": "e1"}, target="https://b.example/")
    assert S.exact_key(a1) != S.exact_key(a2)
    # w_S is a mixture weight
    ctl, sl, arm, evals, _ = _ctl_with_sl([0.05, 0.05, 0.05, 0.8, 0.05], [0.2] * 5, w_fixed=2.5)
    assert sl.weight() == 1.0
    arm()
    d = _select(ctl, evals, 0)
    assert all(p >= 0 for p in d.probabilities) and abs(sum(d.probabilities) - 1.0) < 1e-9
    # a failing superlearner never takes the decision down: LCL's own policy acts
    def boom(*_a, **_k):
        raise RuntimeError("sl broke")
    sl.mixture = boom
    sl.explore_signal = boom
    arm()
    d = _select(ctl, _cands(), 1)
    assert "sl_error" in d.diagnostics["selection"]["lcl"] and abs(sum(d.probabilities) - 1.0) < 1e-9
    # no backbone prior at all (independence arms): only experience supports a learned value
    s0 = L.support_weights([None, None, None], -20.0, -10.0, experience=[0.5, None, 0.0], missing=0.0)
    assert s0.tolist() == [0.5, 0.0, 0.0]
    s1 = L.support_weights([None, None], -20.0, -10.0)
    assert s1.tolist() == [1.0, 1.0]
    # a remembered action is judged on its own interface (the filter's fail-open is for whole proposal sets)
    agent = _agent(tmp_path)
    try:
        assert "browser" not in (agent.task.interfaces or ["browser"])
        sl2 = agent.sl
        sl2.c.memory_min_cos = -1.0
        tools = _tools(tmp_path) + [ToolDescriptor("browser.open", "browser", "Open a page.",
                                                   {"type": "object", "properties": {"url": {"type": "string"}},
                                                    "required": ["url"]}, side_effects="external_read")]
        sl2.state.memory.clear()
        sl2.state.remember(ActionSpec("m", "browser.open", modality="browser",
                                      arguments={"url": "https://a.example"}), "executed", 1)
        items = agent._items()
        out = sl2.retrieve(items, agent._belief(items), [], [t for t in tools if t.available], 1000.0, "pfx")
        assert out == []
        assert sl2.offer["memory"]["failures"].get("interface_not_permitted") == 1
    finally:
        agent.close()
