"""CT (PS-3): a generic self-supervised target whose optimum needs the history — predict.cpc (novelty "what is new",
result "what will I find", recall "what I know"), trained by the continual learner when section ``history_cpc`` is
enabled. Level (a): the targets, the InfoNCE arithmetic, gradients (finite differences), the separating test (the
same objective met with the full window and without the older items), compatibility; level (b): the provider in the
agent's learner on the real runtime path."""
import dataclasses
import math
import random

import pytest
import torch

from cam_live.contracts import (ActionResult, ActionSpec, CandidateEvaluation, Decision, ExperienceItem,
                                ExperienceRecord, ItemKind, ResultStatus)
from cam_live.diagnostics.memstore import MemoryStore
from cam_live.predict import cpc
from cam_live.predict.content import ensure_content_head
from cam_live.predict.providers import default_providers

WORDS = ("amber", "basil", "cobalt", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "jasper", "kelp",
         "lumen", "mosaic", "nectar", "onyx", "prism", "quartz", "russet", "sable", "tundra")


class _Embed:
    """Deterministic stand-in for model.embed_texts (a hash of the text): the target arithmetic is under test."""
    d_sem = 24
    d_model = 16

    def embed_texts(self, texts):
        out = []
        for t in texts:
            g = torch.Generator().manual_seed(abs(hash(("e", t))) % (2 ** 31))
            out.append(torch.randn(self.d_sem, generator=g))
        return torch.stack(out) if out else torch.zeros(0, self.d_sem)


def _record(store, ctx_texts, ret_texts, *, i, op="probe.read", t0=1.0e9):
    """An executed decision whose context holds ``ctx_texts`` (oldest first, a goal first) and whose result returned
    ``ret_texts``."""
    ctx = [ExperienceItem(kind=ItemKind.GOAL if k == 0 else ItemKind.OBSERVATION, text=t, ts=t0 + k, ref=f"r{i}c{k}")
           for k, t in enumerate(ctx_texts)]
    ret = [ExperienceItem(kind=ItemKind.OBSERVATION, text=t, ts=t0 + 500 + k, ref=f"r{i}o{k}")
           for k, t in enumerate(ret_texts)]
    for it in ctx + ret:
        store.put_item(it)
    act = ActionSpec(f"a{i}", op, arguments={"what": "the code"}, modality="api")
    dec = Decision(decision_id=f"d{i}", ts=t0 + 400, objective_id="o", chosen=act,
                   candidates=[CandidateEvaluation(action=act)], probabilities=[1.0])
    rec = ExperienceRecord(exp_id=f"e{i}", objective_id="o", decision=dec,
                           result=ActionResult(action_id=act.action_id, status=ResultStatus.OK),
                           context_item_refs=[it.ref for it in ctx],
                           post_item_refs=[it.ref for it in ctx] + [it.ref for it in ret], goal_text=ctx_texts[0],
                           provenance="diagnostic", seq=i)
    store.append(rec)
    return rec


def test_novelty_target_is_zero_for_a_repeat_and_depends_on_the_history_not_the_action():
    m, st = _Embed(), MemoryStore()
    seen = _record(st, ["goal", "the code is amber", "x status", "y status"], ["the code is amber"], i=0)
    fresh = _record(st, ["goal", "z status", "x status", "y status"], ["the code is amber"], i=1)
    lay = cpc.layout(m, st, [seen, fresh])
    nu, mask = cpc.novelty_targets(lay)
    assert mask.tolist() == [True, True]
    assert abs(float(nu[0])) < 1e-12                                # everything returned was already known
    u = m.embed_texts(["the code is amber", "goal", "z status", "x status", "y status"]).double()
    un = u / u.norm(dim=-1, keepdim=True)
    expect = 1.0 - float((un[1:] @ un[0]).max())
    assert abs(float(nu[1]) - expect) < 1e-5 and float(nu[1]) > 0.2  # same action, same result, other history
    # an empty context: nothing was known
    none = _record(st, ["goal"], ["the code is amber"], i=2)
    lay2 = cpc.layout(m, st, [none])
    lay2.ctx[0] = []
    assert abs(float(cpc.novelty_targets(lay2)[0][0]) - 1.0) < 1e-12


def test_info_nce_matches_the_hand_computation_with_duplicates_as_positives_and_siblings_masked():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, dtype=torch.float64)
    pos = torch.tensor([[1, 0, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
    valid = torch.tensor([[1, 1, 1, 0, 1], [1, 1, 1, 1, 1]], dtype=torch.bool)
    out = cpc._info_nce(logits, pos, valid)
    e = logits[0].exp()
    assert abs(float(out[0]) - float(-torch.log((e[0] + e[2]) / (e[0] + e[1] + e[2] + e[4])))) < 1e-12
    assert float(out[1]) == 0.0                                      # no positive: no term
    # result_terms: an earlier identical result in the window is a positive, the record's other returned item is
    # masked (neither positive nor negative)
    m, st = _Embed(), MemoryStore()
    r = _record(st, ["goal", "the code is amber", "x status"], ["the code is amber", "read ok"], i=0)
    o = _record(st, ["goal", "q status"], ["other result"], i=1)
    lay = cpc.layout(m, st, [r, o])
    head = cpc.HistoryCPCHead(m.d_model, m.d_sem, cpc.HistoryCPCConfig(d_key=8, d_proj=12, hidden=16))
    head = head.double()
    keys = head.keys(lay.u)
    z = torch.randn(2, m.d_model, dtype=torch.float64)
    nll, mask = cpc.result_terms(head, z, lay, keys)
    q = torch.nn.functional.normalize(head.q_result(z), dim=-1)
    s = (q @ keys.T) / head.tau()
    idx = {t: lay.ret[0][k] for k, t in enumerate(["the code is amber", "read ok"])}
    idx.update({"other result": lay.ret[1][0]})
    ctx0 = lay.ctx[0]
    amber, ok, other = idx["the code is amber"], idx["read ok"], idx["other result"]
    assert amber in ctx0                                             # the identical earlier item is the same id
    keys0 = sorted({amber, ok, other} | set(ctx0))
    # anchor "amber": positives {amber}; valid = all keys but the sibling "read ok"
    va = [k for k in keys0 if k != ok]
    s = s.detach()
    la = float(torch.logsumexp(s[0, va], 0) - s[0, amber])
    vb = [k for k in keys0 if k != amber]
    lb = float(torch.logsumexp(s[0, vb], 0) - s[0, ok])
    assert abs(float(nll[0]) - 0.5 * (la + lb)) < 1e-9 and mask.tolist() == [True, True]


def test_gradients_of_the_three_terms_match_finite_differences():
    torch.manual_seed(1)
    m, st = _Embed(), MemoryStore()
    recs = [_record(st, ["goal"] + [f"{WORDS[(i + k) % 20]} status" for k in range(7)], [f"result {WORDS[i]}"], i=i)
            for i in range(4)]
    lay = cpc.layout(m, st, recs)
    cfg = cpc.HistoryCPCConfig(d_key=6, d_proj=10, hidden=8, recall_anchors=2)
    head = cpc.HistoryCPCHead(m.d_model, m.d_sem, cfg).double()
    keys = head.keys(lay.u).detach()
    nu, _ = cpc.novelty_targets(lay)

    def f(z, b):
        rl, _ = cpc.result_terms(head, z, lay, keys)
        ml, _ = cpc.recall_terms(head, b, lay, keys, [f"k{i}" for i in range(4)])
        nl, _, _ = cpc.novelty_nll(head, z, nu)
        return rl.sum() + ml.sum() + nl.sum()
    z = torch.randn(4, m.d_model, dtype=torch.float64, requires_grad=True)
    b = torch.randn(4, m.d_model, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(f, (z, b), eps=1e-6, atol=1e-5)


def _separating_data(rng, n, n_items=14, lag=8):
    """Every record executes the same action; the world returns the code it holds. Half the windows already hold the
    item that action returns, ``lag`` positions back (older than the newest 3): its novelty is 0; otherwise the result
    is new. The goal, the action and the newest 3 items are distributed identically in both halves."""
    st = MemoryStore()
    recs = []
    for i in range(n):
        code = rng.choice(WORDS)
        seen = rng.random() < 0.5
        texts = ["read the codes the world holds"]
        for k in range(1, n_items):
            if seen and k == n_items - lag:
                texts.append(f"the code is {code}")
            else:
                texts.append(f"{rng.choice(WORDS)} {rng.choice(WORDS)} status")
        recs.append(_record(st, texts, [f"the code is {code}"], i=i))
    return st, recs


def test_separating_the_novelty_target_needs_the_older_item_and_the_core_learns_to_use_it(measure):
    """The objective's optimum needs history: on held-out records the debug-scale model trained with the full window
    reaches a novelty NLL well below one trained and measured with the goal + newest 3 items (same objective, same
    steps), and its belief becomes sensitive to the older item."""
    from cam_live.learning_api import encode_decisions
    from cam_live.predict import labdata as L
    torch.set_num_threads(2)
    res = {}
    for arm in ("full", "cut3"):
        rng = random.Random(0)
        torch.manual_seed(0)
        model, heads = L.build(0)
        st, recs = _separating_data(rng, 160)
        train, held = recs[:128], recs[128:]
        if arm == "cut3":
            orig = model.tokenize
            model.tokenize = lambda cs, **kw: orig([[c[0]] + list(c)[-3:] for c in cs], **kw)
        cfg = cpc.HistoryCPCConfig(enabled=True, result=0.0, recall=0.0, d_key=16, d_proj=32, hidden=64)
        loss_p = cpc.HistoryCPCLoss(heads, cfg)
        head = cpc.ensure_history_cpc_head(model, cfg)
        params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("exp.")]
        params += list(head.parameters())
        opt = torch.optim.Adam(params, lr=3e-3)
        g = random.Random(1)
        for _ in range(150):
            b = encode_decisions(model, st, g.sample(train, 16), grad=True)
            loss, m = loss_p.loss(model, b, st)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        model.eval()
        ev = cpc.evaluate_records(model, st, held)
        res[arm] = sum(e["novelty_nll"] for e in ev) / len(ev)
        if arm == "full":
            # removing the older item moves the belief (G3-act's measure) on the records that hold it
            with_it = [r for r in held if any("the code is" in (it.text or "") for it in st.items(r.context_item_refs))]
            cut = [dataclasses.replace(r, context_item_refs=[x for x, it in zip(r.context_item_refs,
                                                                                 st.items(r.context_item_refs))
                                                             if "the code is" not in (it.text or "")])
                   for r in with_it]
            with torch.no_grad():
                bw = encode_decisions(model, st, with_it, grad=False).b
                bo = encode_decisions(model, st, cut, grad=False).b
            res["rel_db"] = float(((bw - bo).norm(dim=-1) / bw.norm(dim=-1)).mean())
    measure("ct_separating_novelty_nll_full_cut3_reldb", [res["full"], res["cut3"], res["rel_db"]])
    assert res["full"] < res["cut3"] - 0.3, res
    assert res["rel_db"] > 1e-2, res


def test_provider_is_registered_only_when_enabled_and_old_checkpoints_load(lab_rig):
    rig = lab_rig(n_lifetimes=2, n_decisions=6)
    model, heads = rig.model, rig.heads
    assert "history_cpc" not in [p.name for p in default_providers(heads)]          # default: off
    model.cfg.sections["history_cpc"] = {"enabled": True, "weight": 0.5}
    ensure_content_head(model)                                       # records the configuration on the content head
    provs = default_providers(heads)
    p = next(x for x in provs if x.name == "history_cpc")
    assert p.weight == 0.5 and p.timescale == "frequent"
    with pytest.raises(KeyError):
        cpc.HistoryCPCConfig.from_cfg(dataclasses.replace(model.cfg, sections={"history_cpc": {"enabeld": True}}))
    from cam_live.learning_api import encode_decisions
    recs = [r for r in rig.records if r.post_item_refs]
    batch = encode_decisions(model, rig.store, recs[:8], grad=True)
    loss, m = p.loss(model, batch, rig.store)
    loss.backward()
    assert math.isfinite(float(loss)) and {"hcpc_novelty_nll", "hcpc_result_nll", "hcpc_recall_nll"} <= set(m)
    head = model.head(cpc.HEAD_HCPC)
    assert any(q.grad is not None and float(q.grad.abs().sum()) > 0 for q in head.parameters())
    assert any(q.grad is not None and float(q.grad.abs().sum()) > 0
               for n, q in model.named_parameters() if n.startswith("exp.core."))      # it reaches the core
    # a checkpoint written before CT has no weights for the head: reported missing, the head keeps its init
    state = {k: v for k, v in model.trainable_state().items() if cpc.HEAD_HCPC not in k}
    rep = model.load_trainable_state(state, strict=False)
    assert rep["missing"] and all(cpc.HEAD_HCPC in k for k in rep["missing"]) and not rep["unexpected"]
    # the target embeddings are fixed: no gradient reaches them, and they do not move with the adapters
    lay = cpc.layout(model, rig.store, recs[:4])
    assert not lay.u.requires_grad


def test_the_agents_continual_learner_trains_it_on_the_runtime_path(tmp_path):
    from cam_live.agent import CamLiveAgent
    from cam_live.contracts import SimClock
    from cam_live.eval.conditions import base_config, eval_config
    from cam_live.eval.runner import run_lifetime
    torch.set_num_threads(2)
    cfg = eval_config(base_config(real=False, seed=3), "E", seed=3)
    cfg.sections["history_cpc"] = {"enabled": True}
    clock = SimClock()
    agent = CamLiveAgent(cfg, str(tmp_path / "agent"), clock=clock)
    try:
        assert "history_cpc" in [p.name for p in agent.learner.providers]
        run_lifetime(agent, "T1", 9_300, str(tmp_path / "lt0"), clock, max_decisions=6, k=16)
        ups = [u for u in agent.learner.history if "history_cpc" in u.losses]
        assert ups, [u.losses for u in agent.learner.history]
        assert all(math.isfinite(u.losses["history_cpc"]) for u in ups)
        assert cpc.HEAD_HCPC in agent.model.head_names()
        trained = {k: v.detach().clone() for k, v in agent.model.head(cpc.HEAD_HCPC).state_dict().items()}
        agent.save(str(tmp_path / "ckpt"))
    finally:
        agent.close()
    # a rebuilt agent restores the trained head (it exists before the restore, so its weights are not dropped)
    import shutil
    shutil.copytree(str(tmp_path / "agent"), str(tmp_path / "agent_b"))
    fresh = CamLiveAgent(cfg, str(tmp_path / "agent_b"), clock=clock)
    try:
        fresh.load(str(tmp_path / "ckpt"))
        got = fresh.model.head(cpc.HEAD_HCPC).state_dict()
        assert set(got) == set(trained) and all(torch.equal(got[k].cpu(), trained[k].cpu()) for k in trained)
        hcfg = cpc.HistoryCPCConfig.from_cfg(cfg)
        with torch.random.fork_rng(devices=[]):                    # the head's own seeded initialisation
            torch.manual_seed(5_000_011 + hcfg.seed)
            init = cpc.HistoryCPCHead(fresh.model.d_model, fresh.model.d_sem, hcfg)
        assert any(not torch.equal(init.state_dict()[k], trained[k].cpu()) for k in trained)    # it was trained
    finally:
        fresh.close()


def test_counterfactual_twin_drops_the_repeated_items_and_its_target_says_new():
    m, st = _Embed(), MemoryStore()
    rep = _record(st, ["goal", "the code is amber", "x status", "the code is amber", "y status"],
                  ["the code is amber"], i=0)
    new = _record(st, ["goal", "x status", "y status"], ["the code is amber"], i=1)
    lay = cpc.layout(m, st, [rep, new])
    twins, src = cpc.counterfactual_twins(lay, [rep, new], 0.95, 1.0, "k")
    assert src == [0] and len(twins) == 1                              # only the row whose result is in its window
    tw = twins[0]
    texts = [it.text for it in st.items(tw.context_item_refs)]
    assert texts == ["goal", "x status", "y status"] and tw.exp_id == rep.exp_id and tw.decision is rep.decision
    nu0 = float(cpc.novelty_targets(lay)[0][0])
    nut = float(cpc.novelty_targets(cpc.layout(m, st, [tw]))[0][0])
    assert nu0 < 1e-6 and nut > 0.2                                   # same action and result, other answer
    assert cpc.counterfactual_twins(lay, [rep, new], 0.95, 0.0, "k") == ([], [])
    # the goal (first item) is never dropped, even when the result repeats it
    g = _record(st, ["the code is amber", "x status"], ["the code is amber"], i=2)
    assert cpc.counterfactual_twins(cpc.layout(m, st, [g]), [g], 0.95, 1.0, "k") == ([], [])


def _hooked():
    import inspect
    from cam_live.agent import CamLiveAgent
    return hasattr(CamLiveAgent, "_hcpc_novelty") and "hcpc_novelty" in inspect.getsource(CamLiveAgent.evaluate)


@pytest.mark.skipif(not _hooked(), reason="change request docs/change_requests/CT.md CT-1 (agent.py hook) not applied")
def test_hook_records_the_learned_novelty_of_every_candidate_at_decision_time(tmp_path):
    from cam_live.agent import CamLiveAgent
    from cam_live.contracts import SimClock
    from cam_live.eval.conditions import base_config, eval_config
    from cam_live.eval.runner import run_lifetime
    torch.set_num_threads(2)
    cfg = eval_config(base_config(real=False, seed=4), "E", seed=4)
    cfg.sections["history_cpc"] = {"enabled": True}
    clock = SimClock()
    agent = CamLiveAgent(cfg, str(tmp_path / "agent"), clock=clock)
    try:
        lt = run_lifetime(agent, "T1", 9_400, str(tmp_path / "lt0"), clock, max_decisions=4, k=16)
        n = 0
        for row in lt["decision_rows"]:
            rec = agent.store.by_decision(row["decision_id"])
            for ev in rec.decision.candidates:
                assert "hcpc_novelty" in ev.extras and math.isfinite(ev.extras["hcpc_novelty"])
                assert ev.extras["hcpc_novelty_sd"] > 0
                n += 1
        assert n > 0 and "hcpc_error" not in agent.last
    finally:
        agent.close()
    # off: nothing recorded, nothing created
    cfg2 = eval_config(base_config(real=False, seed=4), "E", seed=4)
    agent = CamLiveAgent(cfg2, str(tmp_path / "agent_off"), clock=SimClock())
    try:
        assert cpc.HEAD_HCPC not in agent.model.head_names()
        assert agent._hcpc_novelty([], []) == ([], [])
    finally:
        agent.close()


def test_action_readout_diagnostic_starts_as_the_identity_ignores_padding_and_learns():
    torch.manual_seed(2)
    d = 16
    head = cpc.HistoryCPCHead(d, 24, cpc.HistoryCPCConfig(d_key=8, d_proj=12, hidden=16, action_readout=True))
    z, e_a = torch.randn(3, d), torch.randn(3, d)
    h = torch.randn(3, 5, d)
    pad = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]], dtype=torch.bool)
    assert torch.equal(head.novelty_in(z, e_a, h, pad), z)                     # zero output projection at init
    assert torch.equal(head.novelty_in(z), z)                                  # no window given: z itself
    torch.nn.init.normal_(head.readout.o.weight)
    h2 = h.clone()
    h2[0, 3:] = 100.0                                                           # padded positions: no influence
    assert torch.allclose(head.novelty_in(z, e_a, h, pad), head.novelty_in(z, e_a, h2, pad))
    assert not torch.allclose(head.novelty_in(z, e_a, h, pad), z)
    hh = h.clone().requires_grad_(True)
    head.novelty_dist(head.novelty_in(z, e_a, hh, pad))[0].sum().backward()
    assert float(hh.grad[1].abs().sum()) > 0 and float(hh.grad[0, 3:].abs().sum()) == 0.0
    off = cpc.HistoryCPCHead(d, 24, cpc.HistoryCPCConfig(d_key=8, d_proj=12, hidden=16))
    assert off.readout is None and torch.equal(off.novelty_in(z, e_a, h, pad), z)
