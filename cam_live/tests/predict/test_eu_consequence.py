"""EU: history-dependent consequence prediction (predict.consequence) and the action-conditioned history readout
(nn.readout). Level (a): targets, the loss arithmetic and its gradients (finite differences), readout masking /
matching, the result identity; the separating test (the same objective met with the full window, without the
older items, and without the readout)."""
import math
import random

import torch

from cam_live.contracts import (ActionResult, ActionSpec, CandidateEvaluation, Decision, ExperienceItem,
                                ExperienceRecord, ItemKind, Quantity, ResultStatus)
from cam_live.diagnostics.memstore import MemoryStore
from cam_live.nn.readout import ActionHistoryReadout
from cam_live.predict import consequence as C


# ---------------------------------------------------------------------------------------------------- targets
def test_outcome_classes():
    assert C.outcome_class(ResultStatus.OK) == C.C_OK
    assert C.outcome_class(ResultStatus.DENIED) == C.C_REFUSED
    assert C.outcome_class(ResultStatus.FAILED) == C.C_FAILED
    assert C.outcome_class(ResultStatus.TIMEOUT) == C.C_OTHER
    assert C.outcome_class(ResultStatus.NEEDS_APPROVAL) is None


def test_result_identity_ignores_the_retry_after_countdown():
    """D-EU-4: two refusals of the same rate limit differ only in the seconds left; they are the same result."""
    a = ActionResult(action_id="a", status=ResultStatus.DENIED, failure_class="resource_limit",
                     failure_detail="resource: rate limit reached (10 writes per 3600 s); retry in 3278 s")
    b = ActionResult(action_id="b", status=ResultStatus.DENIED, failure_class="resource_limit",
                     failure_detail="resource: rate limit reached (10 writes per 3600 s); retry in 3256 s")
    c = ActionResult(action_id="c", status=ResultStatus.DENIED, failure_class="missing_permission",
                     failure_detail="outside the operator's permission scope")
    assert C.result_identity(a) == C.result_identity(b)
    assert C.result_identity(a) != C.result_identity(c)


def _rec(store, i, status, op="probe.write", t0=1.0e9, objective="o", ctx=(), result_detail=""):
    act = ActionSpec(f"a{i}", op, arguments={"k": 1}, modality="api")
    dec = Decision(decision_id=f"d{i}", ts=t0 + i, objective_id=objective, chosen=act,
                   candidates=[CandidateEvaluation(action=act)], probabilities=[1.0])
    rec = ExperienceRecord(exp_id=f"e{i}", objective_id=objective, decision=dec,
                           result=ActionResult(action_id=act.action_id, status=status, failure_detail=result_detail),
                           context_item_refs=list(ctx), goal_text="goal", provenance="diagnostic", seq=i)
    store.append(rec)
    return rec


def test_novelty_labels_follow_the_objectives_order():
    st = MemoryStore()
    r0 = _rec(st, 0, ResultStatus.OK)
    r1 = _rec(st, 1, ResultStatus.OK)                                       # same identity as r0
    r2 = _rec(st, 2, ResultStatus.DENIED, result_detail="retry in 30 s")
    r3 = _rec(st, 3, ResultStatus.DENIED, result_detail="retry in 12 s")    # same identity as r2 (countdown)
    r4 = _rec(st, 4, ResultStatus.NEEDS_APPROVAL)
    r5 = _rec(st, 5, ResultStatus.OK, objective="p")                        # another objective: new again
    lab = C.NoveltyLabels()
    assert [lab(st, r) for r in (r0, r1, r2, r3, r4, r5)] == [1.0, 0.0, 1.0, 0.0, None, 1.0]


# ------------------------------------------------------------------------------------------------------ loss
def test_consequence_nll_matches_the_hand_computation_and_finite_differences():
    torch.manual_seed(0)
    M, B = 3, 5
    cls = torch.randn(M, B, 1, 4, dtype=torch.float64, requires_grad=True)
    nov = torch.randn(M, B, 1, dtype=torch.float64, requires_grad=True)
    yc = torch.tensor([0, 1, 2, 3, 0])
    mc = torch.tensor([True, True, True, False, True])
    yn = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    mn = torch.tensor([True, True, False, True, True])
    out = C.ConsequenceOutput(cls, nov)
    l_c, l_n = C.consequence_nll(out, yc, mc, yn, mn)
    for m in range(M):
        for b in range(B):
            want_c = -torch.log_softmax(cls[m, b, 0], -1)[yc[b]] if mc[b] else 0.0
            p = torch.sigmoid(nov[m, b, 0])
            want_n = -(yn[b] * torch.log(p) + (1 - yn[b]) * torch.log(1 - p)) if mn[b] else 0.0
            assert abs(float(l_c[m, b].detach()) - float(want_c)) < 1e-10
            assert abs(float(l_n[m, b].detach()) - float(want_n)) < 1e-10

    def f(a, b):
        lc, ln = C.consequence_nll(C.ConsequenceOutput(a, b), yc, mc, yn, mn)
        return lc.sum() + ln.sum()
    assert torch.autograd.gradcheck(f, (cls, nov), eps=1e-6, atol=1e-6)


# --------------------------------------------------------------------------------------------------- readout
def _readout_inputs(B=2, N=3, T=7, D=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    unit = lambda *s: (lambda x: x / x.pow(2).mean(-1, keepdim=True).sqrt())(torch.randn(*s, generator=g))  # noqa
    c = unit(B, T, D)
    c_a = unit(B, N, D)
    e_a, h, x = torch.randn(B, N, D, generator=g), torch.randn(B, T, D, generator=g), torch.randn(B, T, D, generator=g)
    pad = torch.ones(B, T, dtype=torch.bool)
    pad[1, 5:] = False
    dt = torch.rand(B, T, generator=g) * 100
    return c_a, e_a, c, h, x, pad, dt


def test_readout_ignores_padding_matches_by_content_and_handles_an_empty_window():
    torch.manual_seed(0)
    ro = ActionHistoryReadout(16, n_heads=2, d_head=4)
    c_a, e_a, c, h, x, pad, dt = _readout_inputs()
    r = ro(c_a, e_a, c, h, x, pad, dt)
    h2, x2, c2 = h.clone(), x.clone(), c.clone()
    h2[1, 5:] += 100.0
    x2[1, 5:] -= 50.0
    c2[1, 5:] *= -1
    assert torch.allclose(r, ro(c_a, e_a, c2, h2, x2, pad, dt), atol=1e-5)
    # an item whose content equals the candidate's is attended most (cosine 1 x sim_init)
    c3 = c.clone()
    c3[0, 2] = c_a[0, 1]
    att, sim = ro.logits(c_a, e_a, c3, h, pad, torch.zeros(2, 7, 28))
    assert abs(float(sim[0, 1, 2]) - 1.0) < 1e-5
    assert int(att[0, :, 1].argmax(-1)[0]) == 2
    empty = torch.zeros(2, 7, dtype=torch.bool)
    r0 = ro(c_a, e_a, c, h, x, empty, dt)
    assert torch.isfinite(r0).all()
    r0.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in ro.parameters() if p.grad is not None)


def test_readout_gradients_match_finite_differences():
    for values in ("full", "event", "kind"):
        torch.manual_seed(0)
        ro = ActionHistoryReadout(8, n_heads=2, d_head=4, sim_init=2.0, learned_init_std=0.3, values=values,
                                  n_kinds=5).double()
        with torch.no_grad():
            ro.kind_bias.weight.normal_()
        c_a, e_a, c, h, x, pad, dt = [t.double() if t.is_floating_point() else t for t in _readout_inputs(D=8)]
        kind = torch.randint(0, 5, pad.shape, generator=torch.Generator().manual_seed(3))
        e_a.requires_grad_(True)
        h.requires_grad_(True)
        x.requires_grad_(True)
        assert torch.autograd.gradcheck(lambda a, b, d: ro(c_a, a, c, b, d, pad, dt, kind).sum(), (e_a, h, x),
                                        eps=1e-6, atol=1e-5)
        sc = ro.sim_scale.detach().clone().requires_grad_(True)
        rec = ro.recency.detach().clone().requires_grad_(True)

        def f(s_, r_):
            return torch.func.functional_call(ro, {"sim_scale": s_, "recency": r_},
                                              (c_a, e_a.detach(), c, h.detach(), x.detach(), pad, dt, kind)).sum()
        assert torch.autograd.gradcheck(f, (sc, rec), eps=1e-6, atol=1e-5)


# ----------------------------------------------------------------------------------------- separating test
def _sep_store(rng, n, lag=6, n_items=12, t0=1.0e9):
    """Every record executes a write. The window holds, ``lag`` items back (older than the newest 3), the previous
    write and its outcome; the new write is refused iff that one was (a refusal window). The other items are
    unrelated observations, so the goal, the action and the newest 3 items are distributed identically."""
    st = MemoryStore()
    recs = []
    write = ActionSpec("w", "probe.write", arguments={"k": 1}, modality="api")
    for i in range(n):
        refused = rng.random() < 0.5
        ts0 = t0 + 1000.0 * i
        items = [ExperienceItem(kind=ItemKind.GOAL, text="keep the shared page up to date", ts=ts0, ref=f"g{i}")]
        for k in range(1, n_items):
            if k == n_items - lag:
                status = ResultStatus.DENIED if refused else ResultStatus.OK
                items.append(ExperienceItem(
                    kind=ItemKind.FAILURE if refused else ItemKind.ACTION,
                    text=f"{write.render()} => {status}/{'resource_limit' if refused else 'none'}", ts=ts0 + k,
                    quantities=[Quantity("action.ok", 0.0 if refused else 1.0, kind="binary")], ref=f"x{i}_{k}",
                    trust="self"))
            else:
                items.append(ExperienceItem(kind=ItemKind.OBSERVATION, text=f"{rng.choice(WORDS)} {rng.choice(WORDS)}",
                                            ts=ts0 + k, ref=f"x{i}_{k}"))
        for it in items:
            st.put_item(it)
        act = ActionSpec(f"a{i}", "probe.write", arguments={"k": 1}, modality="api")
        dec = Decision(decision_id=f"d{i}", ts=ts0 + n_items + 1, objective_id=f"o{i}", chosen=act,
                       candidates=[CandidateEvaluation(action=act)], probabilities=[1.0])
        rec = ExperienceRecord(exp_id=f"e{i}", objective_id=f"o{i}", decision=dec,
                               result=ActionResult(action_id=act.action_id,
                                                   status=ResultStatus.DENIED if refused else ResultStatus.OK),
                               context_item_refs=[it.ref for it in items], goal_text=items[0].text,
                               provenance="diagnostic", seq=i)
        st.append(rec)
        recs.append(rec)
    return st, recs


WORDS = ("amber", "basil", "cobalt", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "jasper", "kelp",
         "lumen", "mosaic", "nectar", "onyx", "prism", "quartz", "russet", "sable", "tundra")


def test_separating_a_refusal_needs_the_older_item_and_the_readout_reads_it(measure):
    """Held out: the debug-scale model with the readout and the full window predicts the refusal far better than the
    same objective met with the goal + newest 3 items. (Without the readout, z alone also learns this synthetic cue
    at a fixed lag - as PS / CT found for the core; the readout's advantage is measured on CAM's real stores.)"""
    from cam_live.predict import labdata as L
    torch.set_num_threads(2)
    res = {}
    for arm in ("full", "cut3", "z_only"):
        rng = random.Random(0)
        torch.manual_seed(0)
        model, heads = L.build(0)
        st, recs = _sep_store(rng, 160)
        train, held = recs[:128], recs[128:]
        if arm == "cut3":
            orig = model.tokenize
            model.tokenize = lambda cs, **kw: orig([[c[0]] + list(c)[-3:] for c in cs], **kw)
        cfg = C.ConsequenceConfig(enabled=True, readout=arm != "z_only", hidden=32, n_members=2, n_heads=2, d_head=8)
        head = C.ensure_consequence_head(model, cfg)
        loss_p = C.ConsequenceLoss(heads, cfg)
        params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("exp.")]
        params += list(head.parameters())
        opt = torch.optim.Adam(params, lr=3e-3)
        g = random.Random(1)
        for _ in range(120):
            batch = type("B", (), {"records": g.sample(train, 16)})()
            loss, m = loss_p.loss(model, batch, st)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        with torch.no_grad():
            out = C.consequence_forward(model, head, st, held)
            p_ok = out.p_ok()[:, 0]
        y = torch.tensor([1.0 if r.result.status == ResultStatus.OK else 0.0 for r in held], dtype=torch.float64)
        lp = y * torch.log(p_ok.clamp_min(1e-6)) + (1 - y) * torch.log((1 - p_ok).clamp_min(1e-6))
        res[arm] = float(-lp.mean())
    measure("eu_separating_refusal_nll_full_cut3_zonly", [res["full"], res["cut3"], res["z_only"]])
    assert res["full"] < res["cut3"] - 0.3, res


# ------------------------------------------------------------------------------------------- runtime path
def test_predictor_records_consequences_and_exec_source_replaces_the_execution_prediction(lab_rig):
    """With the head registered every candidate carries the learned consequences; with ``exec_source`` the
    registered ``action.succeeded`` prediction is the head's p(ok); without the head nothing changes."""
    from cam_live.contracts import OutcomeKind, OutcomeQuery
    rig = lab_rig(n_lifetimes=0)
    q = [OutcomeQuery(query_id="", metric="action.succeeded", kind=OutcomeKind.BINARY, horizon_s=0.0, issued_at=1.0)]
    cands = rig.candidates()

    def evaluate():
        return rig.predictor.evaluate_candidates(rig.context(), rig.task.objective, cands, q)
    base = evaluate()
    assert all("cq_p_ok" not in e.extras for e in base)
    for exec_source in (False, True):
        head = C.ensure_consequence_head(rig.model, C.ConsequenceConfig(enabled=True, exec_source=exec_source,
                                                                         hidden=32, n_heads=2, d_head=8))
        head.cfg.exec_source = exec_source
        evs = evaluate()
        for e in evs:
            ex = e.extras
            assert 0 < ex["cq_p_ok"] < 1 and 0 < ex["cq_p_new"] < 1 and ex["cq_p_ok_sd"] >= 0
            p = next(p for p in e.predictions if p.query.metric == "action.succeeded")
            if exec_source:
                assert abs(p.dist.mean - ex["cq_p_ok"]) < 1e-6
        if not exec_source:
            assert any(abs(next(p for p in e.predictions if p.query.metric == "action.succeeded").dist.mean
                           - e.extras["cq_p_ok"]) > 1e-6 for e in evs)


def test_provider_registered_only_when_enabled():
    from cam_live.predict import labdata as L
    from cam_live.predict.content import ensure_content_head
    from cam_live.predict.providers import default_providers
    model, heads = L.build(0)
    ensure_content_head(model)
    assert not any(p.name == "consequence" for p in default_providers(heads))
    model.cfg.sections["consequence"] = {"enabled": True}
    model2 = type(model)(model.cfg, backbone=model.backbone)
    from cam_live.predict.heads import attach_heads
    heads2 = attach_heads(model2)
    ensure_content_head(model2)
    assert any(p.name == "consequence" for p in default_providers(heads2))
    assert C.HEAD_CONSEQUENCE in model2.head_names() and model2.keep_content


def test_consequence_predictions_are_registered_and_resolved_once(lab_rig):
    from cam_live.contracts import OutcomeKind, OutcomeQuery, OutcomeStatus
    from cam_live.predict.predictor import CQ_NEW, CQ_OK, CQ_REFUSED
    rig = lab_rig(n_lifetimes=0)
    C.ensure_consequence_head(rig.model, C.ConsequenceConfig(enabled=True, hidden=32, n_heads=2, d_head=8,
                                                              record_cut=3))
    q = [OutcomeQuery(query_id="", metric="action.succeeded", kind=OutcomeKind.BINARY, horizon_s=0.0, issued_at=1.0)]
    evs = rig.predictor.evaluate_candidates(rig.context(), rig.task.objective, rig.candidates(), q)
    for e in evs:
        ms = {p.query.metric: p for p in e.predictions}
        assert {CQ_NEW, CQ_REFUSED, CQ_OK} <= set(ms)
        assert abs(ms[CQ_NEW].dist.mean - e.extras["cq_p_new"]) < 1e-6
        assert 0 < e.extras["cq_cut_p_ok"] < 1                          # the history-cut baseline, recorded
        assert rig.registry.get(ms[CQ_NEW].prediction_id).resolved_status == OutcomeStatus.PENDING
    a = evs[0].action
    t = rig.clock.now() + 5.0
    done = rig.predictor.resolve_consequences(a.action_id, "denied", True, t)
    got = {r.query.metric: r.resolved_value for r in done}
    assert got == {CQ_NEW: 1.0, CQ_REFUSED: 1.0, CQ_OK: 0.0}
    assert rig.predictor.resolve_consequences(a.action_id, "ok", False, t + 1) == []      # once


def test_the_agent_trains_the_heads_registers_and_resolves_and_checkpoints_them(tmp_path):
    """Runtime path (debug scale, LabWorld): with sections consequence and horizon on, the agent's continual learner
    trains both providers, the executed actions' consequence predictions are resolved in the registry, and a rebuilt
    agent restores the trained heads (the learning state travels with the checkpoint)."""
    import shutil

    from cam_live.agent import CamLiveAgent
    from cam_live.contracts import OutcomeStatus, SimClock
    from cam_live.eval.conditions import base_config, eval_config
    from cam_live.eval.runner import run_lifetime
    from cam_live.predict import horizon as H
    from cam_live.predict.predictor import CQ_NEW
    torch.set_num_threads(2)
    cfg = eval_config(base_config(real=False, seed=3), "E", seed=3)
    cfg.sections["consequence"] = {"enabled": True, "exec_source": True, "record_cut": 3}
    cfg.sections["horizon"] = {"enabled": True, "horizons": [1, 4]}
    clock = SimClock()
    agent = CamLiveAgent(cfg, str(tmp_path / "agent"), clock=clock)
    try:
        names = [p.name for p in agent.learner.providers]
        assert "consequence" in names and "horizon" in names
        run_lifetime(agent, "T1", 9_300, str(tmp_path / "lt0"), clock, max_decisions=8, k=16)
        ups = [u for u in agent.learner.history if "consequence" in u.losses]
        assert ups and all(math.isfinite(u.losses["consequence"]) for u in ups)
        resolved = [r for r in agent.predictor.registry.records() if r.query.metric == CQ_NEW
                    and r.resolved_status == OutcomeStatus.OBSERVED]
        assert resolved
        trained = {k: v.detach().clone() for k, v in agent.model.head(C.HEAD_CONSEQUENCE).state_dict().items()}
        agent.save(str(tmp_path / "ckpt"))
    finally:
        agent.close()
    shutil.copytree(str(tmp_path / "agent"), str(tmp_path / "agent_b"))
    fresh = CamLiveAgent(cfg, str(tmp_path / "agent_b"), clock=clock)
    try:
        fresh.load(str(tmp_path / "ckpt"))
        got = fresh.model.head(C.HEAD_CONSEQUENCE).state_dict()
        assert set(got) == set(trained) and all(torch.equal(got[k].cpu(), trained[k].cpu()) for k in trained)
        assert H.HEAD_HORIZON in fresh.model.head_names()
    finally:
        fresh.close()


def test_refusal_detail_becomes_an_item_with_its_numbers():
    """D-EU-3: a refusal without observations keeps its detail in the experience (text + exact numbers)."""
    from cam_live.agent import refusal_item
    a = ActionSpec("a1", "probe.write")
    r = ActionResult(action_id="a1", status=ResultStatus.DENIED, failure_class="resource_limit", ended=5.0,
                     failure_detail="rate limit for account:x:1575680989060010034 reached (10 writes per 3600 s); "
                                    "retry in 3278 s")
    it = refusal_item(a, 1.0, r)
    q = {(x.name, x.unit): x.value for x in it.quantities}
    assert it.kind == ItemKind.FAILURE and it.ref == "a1:detail" and it.ts == 5.0 and "retry in 3278 s" in it.text
    assert q[("detail.in", "s")] == 3278.0 and q[("detail.per", "s")] == 3600.0
    assert all(v < 1e9 for v in q.values())                                  # the 19-digit id is not a quantity
    assert refusal_item(a, 1.0, ActionResult(action_id="a1", status=ResultStatus.OK)) is None


def test_per_decision_refresh_trains_the_head_and_reverts_a_harmful_step(tmp_path):
    """Section 6: with consequence.refresh_steps the agent refreshes the head after every executed decision (head
    only: the experiential network is not moved by it); a refresh that raises the held-out NLL is reverted."""
    from cam_live.agent import CamLiveAgent
    from cam_live.contracts import SimClock
    from cam_live.eval.conditions import base_config, eval_config
    from cam_live.eval.runner import run_lifetime
    torch.set_num_threads(2)
    cfg = eval_config(base_config(real=False, seed=4), "E", seed=4)
    cfg.sections["consequence"] = {"enabled": True, "refresh_steps": 2, "refresh_batch": 6}
    clock = SimClock()
    agent = CamLiveAgent(cfg, str(tmp_path / "agent"), clock=clock)
    try:
        head = agent.model.head(C.HEAD_CONSEQUENCE)
        before = {k: v.detach().clone() for k, v in head.state_dict().items()}
        run_lifetime(agent, "T1", 9_400, str(tmp_path / "lt0"), clock, max_decisions=6, k=16)
        r = agent._cq_refresher
        assert r and r.stats["refreshes"] >= 1 and r.stats["steps"] == 2 * r.stats["refreshes"]
        assert any(not torch.equal(before[k], v) for k, v in head.state_dict().items())
        # the guard: a step that makes the held-out NLL worse is undone
        recs = [x for x in agent.store.iter_records() if r.loss.eligible(x)]
        r.is_validation = lambda x: x.exp_id == recs[0].exp_id
        r.cfg.refresh_tol = -1e9                      # every refresh counts as harmful
        snap = {k: v.detach().clone() for k, v in head.state_dict().items()}
        out = r.step(recs[-1])
        assert out["reverted"] and all(torch.equal(snap[k], v) for k, v in head.state_dict().items())
    finally:
        agent.close()


def test_temperature_fit_recovers_an_overconfident_scale():
    g = torch.Generator().manual_seed(0)
    nov = torch.randn(1, 4000, generator=g, dtype=torch.float64)
    yn = torch.bernoulli(torch.sigmoid(nov[0]), generator=g)
    true = torch.randn(1, 4000, 4, generator=g, dtype=torch.float64) * 2
    y = torch.multinomial(torch.softmax(true[0], -1), 1, generator=g)[:, 0]
    tc, tn = C.fit_temperature(true * 3.0, y, nov * 3.0, yn)          # logits 3x too confident
    assert 2.5 < tc < 3.6 and 2.5 < tn < 3.6


def test_novelty_labels_are_kept_per_store():
    """Two stores whose objective and record ids repeat (paired replays) get their own labels."""
    a, b = MemoryStore(), MemoryStore()
    ra = [_rec(a, 0, ResultStatus.OK), _rec(a, 1, ResultStatus.OK)]                    # repeat in a
    rb = [_rec(b, 0, ResultStatus.OK), _rec(b, 1, ResultStatus.DENIED)]                # new in b
    lab = C.NoveltyLabels()
    assert [lab(a, r) for r in ra] == [1.0, 0.0]
    assert [lab(b, r) for r in rb] == [1.0, 1.0]


def test_sim_temp_scales_every_heads_content_match_sharpness():
    """Section 8: the content-match temperature (fitted per backbone) multiplies sim_init .. sim_max of every head;
    1.0 is the earlier head exactly."""
    import torch
    from cam_live.predict.consequence import ConsequenceConfig, ConsequenceHead
    torch.manual_seed(0)
    a = ConsequenceHead(64, ConsequenceConfig(enabled=True, n_heads=4, d_head=8))
    torch.manual_seed(0)
    b = ConsequenceHead(64, ConsequenceConfig(enabled=True, n_heads=4, d_head=8, sim_temp=0.5))
    assert torch.allclose(b.readout.sim_scale, 0.5 * a.readout.sim_scale)
    assert abs(float(a.readout.sim_scale[0]) - 4.0) < 1e-5 and abs(float(a.readout.sim_scale[-1]) - 64.0) < 1e-4
    assert ConsequenceConfig().sim_temp == 1.0
