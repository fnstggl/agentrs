"""ACCEL (docs/ACCELERATION.md): the slow adapter step's exact restructurings give the reference implementation's
gradients, updates and verdicts (float rounding aside) on the debug backbone.

* slow_deferred_vjp: embedding gradients taken at the representation boundary, one backbone VJP per loss over the
  deduplicated texts of the step;
* slow_reader_dedup: readers' sensitivity on records-only chunks, identical chunks evaluated once;
* slow_cache_restore: a reverted step gives back the embedding cache of the (bitwise) restored adapters.
"""
import json

import torch

from cam_live.config import CamLiveConfig
from cam_live.credit.learner import LearnerSettings, encode_with_adapter_grad
from cam_live.learning_api import TIMESCALE_FREQUENT, TIMESCALE_SLOW, UpdatePlan
from cam_live.nn.api import GROUP_ADAPTERS


#: the reference computation path: every ACCEL switch off (the exact ones are on by default since 2026-12-02)
REFERENCE = dict(slow_deferred_vjp=False, slow_reader_dedup=False, slow_cache_restore=False, slow_reader_fallback=False,
                 slow_validation_reuse=False, eligibility_return_memo=False)


def _lab(lab_factory, **st):
    cfg = CamLiveConfig.debug()
    cfg.optim.lr_adapters = 1e-3
    cfg.backbone.embed_cache_dedup = False
    cfg.backbone.embed_grad_only_in_grad_mode = False
    s = dict(slow_guard=True, val_split="record", val_fraction=0.3, slow_batch_size=4, warmup_steps=0, **REFERENCE)
    s.update(st)
    torch.manual_seed(0)
    lab = lab_factory(n_worlds=8, n_decisions=6, cfg=cfg, world=True, policy=False, credit=True, bridge=True,
                      settings=LearnerSettings.from_cfg(cfg, **s))
    lab.learner.refresh_eligibility(full=True)
    torch.manual_seed(1)
    for _ in range(3):                      # a trained hindsight model (COCOA reads the representation)
        lab.learner.learn(UpdatePlan(trigger="test", timescales=(TIMESCALE_FREQUENT,), max_steps=2))
    return lab


def _flat(gs):
    return torch.cat([x.detach().flatten().double().cpu() for x in gs if x is not None])


def _assert_same(g1, g2, rtol, *, keys=None):
    keys = sorted(g1) if keys is None else keys
    assert set(g1) == set(g2), (sorted(g1), sorted(g2))
    checked = 0
    for k in keys:
        assert [x is None for x in g1[k]] == [x is None for x in g2[k]], k     # the same parameters reached
        if all(x is None for x in g1[k]):
            continue
        a, b = _flat(g1[k]), _flat(g2[k])
        scale = max(float(a.norm()), 1e-30)
        assert float((a - b).norm()) / scale < rtol, (k, float((a - b).norm()) / scale, float(a.norm()))
        checked += float(a.norm()) > 0
    return checked


def _slow_providers(L):
    return [p for p in L.providers if getattr(p, "uses_batch", True)
            and (p.timescale == TIMESCALE_SLOW or getattr(p, "adapter_grad", True))]


def test_deferred_embedding_vjp_gives_the_reference_adapter_gradient_per_provider(lab_factory):
    lab = _lab(lab_factory)
    L, m = lab.learner, lab.model
    provs = _slow_providers(L)
    params = m.param_groups()[GROUP_ADAPTERS]
    recs = lab.store.get_many(lab.store.sample_ids(4, loss=provs[0].name, seed=3))
    m.eval()
    # one pass
    torch.manual_seed(5)
    b = encode_with_adapter_grad(m, lab.store, recs, grad_last=4)
    l1, _, g1, r1 = L._collect(provs, b, params)
    torch.manual_seed(5)
    with m.deferred_embedding_grad() as d:
        mark = d.mark()
        b = encode_with_adapter_grad(m, lab.store, recs, grad_last=4)
        l2, _, g2, r2 = L._collect(provs, b, params, deferred=d, mark=mark)
    g2 = L._materialize(g2, params)
    assert l1 == l2 and r1 == r2                                     # the losses are bitwise the same values
    assert _assert_same(g1, g2, 1e-5) >= 2
    # micro-batched (live: slow_micro_batch 1): every record its own chunk
    chunks = [[r] for r in recs]
    torch.manual_seed(5)
    l1, _, g1, r1 = L._collect_chunks(provs, chunks, params)
    st0 = dict(m.backbone.stats)
    torch.manual_seed(5)
    with m.deferred_embedding_grad() as d:
        l2, _, g2, r2 = L._collect_chunks(provs, chunks, params, deferred=d)
    g2 = L._materialize(g2, params)
    st = m.backbone.stats
    assert l1 == l2 and r1 == r2
    assert _assert_same(g1, g2, 1e-5) >= 2
    # the backbone work: each unique text forward once with gradient, one backward per loss that reached them
    assert st["grad_texts"] == st0["grad_texts"] and st["deferred_texts"] > st0["deferred_texts"]
    assert st["vjp_texts"] - st0["vjp_texts"] <= st["deferred_texts"] - st0["deferred_texts"]


def test_reader_sensitivity_dedup_and_deferred_give_the_reference_protection(lab_factory):
    lab = _lab(lab_factory, slow_micro_batch=1)
    L, m = lab.learner, lab.model
    params = m.param_groups()[GROUP_ADAPTERS]
    cocoa = lab.cocoa
    validated = {cocoa.name}
    recs = lab.store.get_many(lab.store.sample_ids(4, loss=cocoa.name, seed=1))
    recs = recs + recs[:2]                             # repeated units: what dedup exploits
    chunks = [[r] for r in recs]
    ref = L._reader_pass(None, chunks, recs, params, validated, set(), False, {})
    assert ref and cocoa.name in ref
    for dedup, deferred in ((True, False), (False, True), (True, True)):
        L.settings.slow_reader_dedup = dedup
        notes = {}
        got = L._reader_pass(None, chunks, recs, params, validated, set(), deferred, notes)
        _assert_same(ref, got, 1e-5)
        if dedup:
            assert notes["reader_chunks_evaluated"] < len(chunks)
    L.settings.slow_reader_dedup = False


def _twin(lab_factory, **st):
    a, b = _lab(lab_factory, **st), _lab(lab_factory, **st)
    for x, y in zip(a.model.parameters(), b.model.parameters()):
        assert torch.equal(x, y)
    return a, b


def _slow(lab, seed=11):
    torch.manual_seed(seed)
    rec = lab.learner.learn(UpdatePlan(trigger="test", timescales=(TIMESCALE_SLOW,)))[-1]
    return rec, json.loads(rec.notes or "{}")


def test_a_whole_slow_step_with_every_switch_matches_the_reference(lab_factory):
    for micro in (0, 1):
        ref, acc = _twin(lab_factory, slow_micro_batch=micro)
        S = acc.learner.settings
        S.slow_deferred_vjp = S.slow_reader_dedup = S.slow_cache_restore = True
        r1, n1 = _slow(ref)
        r2, n2 = _slow(acc)
        assert n1.get("skipped") == n2.get("skipped") and r1.exp_ids == r2.exp_ids and r1.losses == r2.losses
        g1, g2 = n1.get("guard") or {}, n2.get("guard") or {}
        assert g1.get("accepted") == g2.get("accepted") and g1.get("reverted") == g2.get("reverted")
        for k, v in n1["adapter_grad_norm_by_loss"].items():
            assert abs(v - n2["adapter_grad_norm_by_loss"][k]) <= 1e-5 * max(1.0, v), k
        assert set(n1.get("protected_readers") or {}) == set(n2.get("protected_readers") or {})
        pa = ref.model.param_groups()[GROUP_ADAPTERS]
        pb = acc.model.param_groups()[GROUP_ADAPTERS]
        d = max(float((x - y).abs().max()) for x, y in zip(pa, pb))
        assert d < 1e-6 * max(1.0, max(float(x.abs().max()) for x in pa)), d
        oa, ob = ref.learner.optimizers[GROUP_ADAPTERS], acc.learner.optimizers[GROUP_ADAPTERS]
        for x, y in zip(pa, pb):
            sa, sb = oa.state.get(x, {}), ob.state.get(y, {})
            assert set(sa) == set(sb)
            for k in sa:
                if torch.is_tensor(sa[k]):
                    assert torch.allclose(sa[k], sb[k], rtol=1e-4, atol=1e-10), k
        assert "timing" in n2 and n2["total_s"] >= 0 and "backbone_work" in n2 and n2["consecutive_reverts"] >= 0
        with open(acc.learner.log_path or "/dev/null") as _:
            pass


class _Hurts:
    """A judged provider whose held-out loss rises with any adapter change (the guard must revert the step)."""
    timescale = TIMESCALE_SLOW
    needs_latents = False
    name, weight = "hurts", 1.0

    def eligible(self, record):
        return True

    def loss(self, model, batch, store):
        ps = model.param_groups()[GROUP_ADAPTERS]
        x = sum((p.float() ** 2).sum() for p in ps) * 1e3 + sum(p.float().sum() for p in ps) * 1e-3
        return (10.0 - x if model.training else 10.0 + x), {}


def test_a_reverted_step_gives_back_the_exact_embedding_cache(lab_factory):
    from cam_live.nn.backbone import _sha
    lab = _lab(lab_factory, slow_cache_restore=True)
    L, m = lab.learner, lab.model
    L.register(_Hurts())
    L.refresh_eligibility(full=True)
    bb = m.backbone
    texts = []
    for r in lab.store.get_many(lab.store.sample_ids(8, loss="cocoa", seed=0)):
        texts += [it.text for it in lab.store.items(r.context_item_refs) if it.text]
    texts = list(dict.fromkeys(texts))[:12]
    assert texts
    bb.embed(texts)
    keys = [_sha(t) for t in texts]
    before = {k: bb._cache[k].clone() for k in keys}
    rec, notes = _slow(lab)
    assert (notes.get("guard") or {}).get("reverted"), notes.get("guard")
    assert notes.get("embedding_cache_restored") is True and bb.stats["cache_restores"] >= 1
    for k in keys:                                                    # the entries of the restored adapters
        assert torch.equal(bb._cache[k], before[k])
    bb.mark_adapters_updated()                                        # ... are what recomputing them gives
    assert not bb._cache
    bb.embed(texts)
    for k in keys:
        assert torch.equal(bb._cache[k], before[k])
    h = bb.cache_state()                                              # adapters that differ: no restore
    with torch.no_grad():
        m.param_groups()[GROUP_ADAPTERS][0].add_(1e-3)
    assert bb.restore_cache_state(h) is False and not bb._cache


def test_the_journal_line_of_a_slow_step_carries_its_timing_total_and_revert_streak(lab_factory, tmp_path):
    """Before ACCEL, total_s and consecutive_reverts were added to the notes after the learner had written the log
    line (live run 9's learner_updates.jsonl had neither)."""
    lab = _lab(lab_factory)
    L = lab.learner
    L.log_path = str(tmp_path / "learner_updates.jsonl")
    rec, notes = _slow(lab)
    line = json.loads(open(L.log_path).read().splitlines()[-1])
    logged = json.loads(line["notes"])
    assert line["timescale"] == TIMESCALE_SLOW and logged["total_s"] >= 0 and "consecutive_reverts" in logged
    assert {"validation_before_s", "collect_core_s", "readers_s"} <= set(logged["timing"])
    assert "backbone_work" in logged and logged == notes


def test_a_reader_without_matured_units_in_the_batch_is_protected_on_its_newest_training_units(lab_factory):
    lab = _lab(lab_factory, slow_micro_batch=1)
    L, m, cocoa = lab.learner, lab.model, lab.cocoa
    params = m.param_groups()[GROUP_ADAPTERS]
    recs = lab.store.get_many(lab.store.sample_ids(4, loss=cocoa.name, seed=1))
    batch_ids = {r.exp_id for r in recs}
    orig = cocoa.adapter_sensitivity_loss

    def immature_batch(model, batch, store, **kw):      # the step's own records: no matured unit (live run 9)
        if {r.exp_id for r in batch.records} <= batch_ids:
            return None
        return orig(model, batch, store, **kw)
    cocoa.adapter_sensitivity_loss = immature_batch
    chunks = [[r] for r in recs]
    assert not L._reader_pass(None, chunks, recs, params, {cocoa.name}, set(), False, {})
    L.settings.slow_reader_fallback = True
    notes = {}
    got = L._reader_pass(None, chunks, recs, params, {cocoa.name}, set(), True, notes)
    assert cocoa.name in got and notes["reader_fallback"][cocoa.name]
    for e in notes["reader_fallback"][cocoa.name]:                    # training records only, never held out
        r = lab.store.get(e)
        assert r.eligible.get(cocoa.name) and not L.is_validation(r)


def test_validation_reuse_and_cache_dedup_are_bitwise_the_reference(lab_factory):
    lab = _lab(lab_factory)
    L, m = lab.learner, lab.model
    ref = L._validation_cells()
    L.settings.slow_validation_reuse = True
    m.backbone.cfg.embed_cache_dedup = True
    try:
        got = L._validation_cells()
        assert got == ref and len(ref) > 0                           # every (provider, chunk) cell, bitwise
        texts = []
        for r in lab.store.get_many(lab.store.sample_ids(6, loss="cocoa", seed=0)):
            texts += [it.text for it in lab.store.items(r.context_item_refs) if it.text]
        texts = texts + texts[::-1]                                   # repeated texts: what dedup exploits
        a = m.backbone.embed(texts)
        m.backbone.cfg.embed_cache_dedup = False
        b = m.backbone.embed(texts)
        assert torch.equal(a, b)
    finally:
        L.settings.slow_validation_reuse = False
        m.backbone.cfg.embed_cache_dedup = False


def test_validation_without_the_unusable_gradient_forward_is_bitwise_the_reference(lab_factory):
    from cam_live.predict.providers import encode_with_adapters
    lab = _lab(lab_factory)
    L, m = lab.learner, lab.model
    recs = lab.store.get_many(lab.store.sample_ids(3, loss="cocoa", seed=0))
    with torch.no_grad():
        a = encode_with_adapters(m, lab.store, recs, grad_last=2)
        st0 = dict(m.backbone.stats)
        m.backbone.cfg.embed_grad_only_in_grad_mode = True
        try:
            b = encode_with_adapters(m, lab.store, recs, grad_last=2)
        finally:
            m.backbone.cfg.embed_grad_only_in_grad_mode = False
    assert torch.equal(a.b, b.b) and torch.equal(a.z, b.z) and torch.equal(a.e_g, b.e_g)
    assert m.backbone.stats["grad_texts"] == st0["grad_texts"] and m.backbone.stats["grad_skipped_texts"] > 0
    provs = _slow_providers(L)                                         # many small VJP forwards: the same gradient
    params = m.param_groups()[GROUP_ADAPTERS]
    m.eval()
    chunks = [[r] for r in recs]
    torch.manual_seed(5)
    _, _, g1, _ = L._collect_chunks(provs, chunks, params)
    m.backbone.cfg.vjp_batch_tokens = 16
    try:
        torch.manual_seed(5)
        with m.deferred_embedding_grad() as d:
            _, _, g2, _ = L._collect_chunks(provs, chunks, params, deferred=d)
        st0 = m.backbone.stats["vjp_passes"]
        g2 = L._materialize(g2, params)
        assert m.backbone.stats["vjp_passes"] - st0 > len(g2)          # several forwards per loss
    finally:
        m.backbone.cfg.vjp_batch_tokens = 0
    _assert_same(g1, g2, 1e-5)


def test_eligibility_refresh_with_the_return_memo_writes_the_same_flags(lab_factory):
    """Live run 8 from 19:16: refresh_eligibility recomputed a closed lifetime's (not yet matured) trajectory return
    for every record and estimator - 1029-1287 s per learn call. Memoised per pass, the flags are the same."""
    lab = _lab(lab_factory)
    L, st = lab.learner, lab.store
    for oid in st.objective_ids():                 # closed lifetimes whose outcomes may still be pending
        if st.objective_outcome(oid) is None and hasattr(st, "put_objective_outcome"):
            break
    L.refresh_eligibility(full=True)
    ref = {r.exp_id: dict(r.eligible) for r in st.iter_records(since_seq=0)}
    for p in (lab.rudder, lab.cocoa):
        p.returns._final.clear()
        p.returns.stats.update(computed=0, memo_hits=0)
    for r in st.iter_records(since_seq=0):          # force every flag to be re-derived and written again
        r.eligible = {}
        st.update(r)
    L.settings.eligibility_return_memo = True
    try:
        L.refresh_eligibility(full=True)
    finally:
        L.settings.eligibility_return_memo = False
    got = {r.exp_id: dict(r.eligible) for r in st.iter_records(since_seq=0)}
    assert got == ref
    n_units = len(st.objective_ids())
    for p in (lab.rudder, lab.cocoa):
        assert p.returns.stats["computed"] <= 2 * n_units, p.returns.stats    # once per unit, not once per record


def test_the_exact_accelerations_are_the_default_and_the_experimental_ones_are_off():
    """2026-12-02: the exact switches are CAM Live's permanent default - in the code defaults and in the canonical
    configuration every deployment configuration extends; the experimental ones stay off everywhere."""
    import glob
    import os
    from cam_live.config import BackboneConfig
    exact = ("eligibility_return_memo", "slow_cache_restore", "slow_validation_reuse", "slow_reader_dedup")
    experimental = ("slow_deferred_vjp", "slow_reader_fallback")
    d = LearnerSettings()
    assert all(getattr(d, k) is True for k in exact) and all(getattr(d, k) is False for k in experimental)
    assert BackboneConfig().embed_cache_dedup is True and BackboneConfig().embed_grad_only_in_grad_mode is True
    root = os.path.join(os.path.dirname(__file__), "..", "..", "configs")
    names = ["cam_live.yaml", "cam_live_lcl.yaml", "cam_live_lcl_2gpu.yaml"]
    for name in names + [os.path.basename(p) for p in glob.glob(os.path.join(root, "cam_live*.yaml"))
                         if os.path.basename(p) not in names]:
        cfg = CamLiveConfig.load(os.path.join(root, name))
        ls = LearnerSettings.from_cfg(cfg)
        assert all(getattr(ls, k) is True for k in exact), name
        assert all(getattr(ls, k) is False for k in experimental), name
        assert cfg.backbone.embed_cache_dedup and cfg.backbone.embed_grad_only_in_grad_mode, name
        assert cfg.section("credit").get("store", {}).get("lookup_indexes") is True, name
        from cam_live.reward.inner import InnerConfig
        from cam_live.reward.metalearner import MetaConfig
        mc, ic = MetaConfig.from_cfg(cfg), InnerConfig.from_cfg(cfg)
        assert all(getattr(mc, k) for k in ("replay_memo", "theta_memo", "zero_advantage_first", "lazy_query_encode"))
        assert ic.returns_memo and ic.value_baseline_reuse, name
        assert ls.slow_update_rule == "adamw" and not ls.keep_promoted_optim and not ls.slow_guard_unit_chunks, name
        assert not cfg.backbone.decode_sync_free and not cfg.backbone.embed_pipeline_overlap, name


def test_a_rollback_keeps_moments_that_belong_to_the_restored_weights(lab_factory, tmp_path):
    """Research switches (off by default). Live run 8: two rollbacks to promoted checkpoints without optimizer state
    left the adapters' AdamW empty; every later slow step was lr * sign(g). (a) rollback_keep_unchanged_moments: a group
    that took no step since the promotion keeps its moments, any other starts fresh as before; (b) keep_promoted_optim:
    the rollback target keeps its optimizer state on disk and the rollback restores it."""
    import os
    from cam_live.credit import checkpoint as C
    from cam_live.nn.api import GROUP_EXPERIENTIAL
    lab = _lab(lab_factory)
    L = lab.learner
    ret = {"lab/base/neg_nll": -1.0}
    plan = lambda: UpdatePlan(trigger="t", timescales=(TIMESCALE_FREQUENT,), max_steps=1, budget_s=1e9,  # noqa: E731
                              exp_ids=[r.exp_id for r in lab.store.all()])
    # (a) the adapters take a step before the promotion and none after it; the experiential group keeps stepping
    torch.manual_seed(3)
    _slow(lab)
    mgr = C.CheckpointManager(str(tmp_path / "a"), keep_last=2, keep_promoted=1)
    dec, _, _ = C.promote_learner(mgr, L, retention=ret, validation={"v": 0.0})
    assert dec.promoted
    L.learn(plan())
    ad = L.optimizers[GROUP_ADAPTERS]
    moments = {id(p): {k: (v.clone() if torch.is_tensor(v) else v) for k, v in ad.state[p].items()}
               for g in ad.param_groups for p in g["params"] if p in ad.state}
    assert moments
    dec, _, rb = C.promote_learner(mgr, L, retention=ret, validation={"v": -100.0}, keep_unchanged_moments=True)
    assert not dec.promoted and rb["optimizer_state_kept"] == [GROUP_ADAPTERS]
    assert GROUP_EXPERIENTIAL in rb["optimizer_state_reset"] and not L.optimizers[GROUP_EXPERIENTIAL].state
    for g in ad.param_groups:
        for p in g["params"]:
            if id(p) in moments:
                assert all(torch.equal(ad.state[p][k], v) if torch.is_tensor(v) else ad.state[p][k] == v
                           for k, v in moments[id(p)].items())
    # (b) the promoted checkpoint keeps its optimizer state; the rollback restores every group's moments
    mgr2 = C.CheckpointManager(str(tmp_path / "b"), keep_last=2, keep_promoted=1, keep_promoted_optim=True)
    dec, info, _ = C.promote_learner(mgr2, L, retention=ret, validation={"v": 0.0})
    exp = L.optimizers[GROUP_EXPERIENTIAL]
    saved = {id(p): exp.state[p]["exp_avg"].clone() for g in exp.param_groups for p in g["params"] if p in exp.state}
    L.learn(plan())
    dec, _, rb = C.promote_learner(mgr2, L, retention=ret, validation={"v": -100.0})
    assert not dec.promoted and rb["optimizer_state_reset"] == []
    assert os.listdir(os.path.join(mgr2.get(info.checkpoint_id).path, "optim"))
    for g in exp.param_groups:
        for p in g["params"]:
            if id(p) in saved:
                assert torch.equal(exp.state[p]["exp_avg"], saved[id(p)])


def test_unit_level_providers_get_one_validation_chunk_per_distinct_unit(lab_factory):
    """Research switch slow_guard_unit_chunks (off by default): COCOA's / RUDDER's held-out loss is a function of the
    credit units of a chunk's records; chunks now hold whole units (no unit in two chunks), so the paired change over
    chunks is a mean over independent units. Other providers' cells are unchanged."""
    lab = _lab(lab_factory, val_batch=32, slow_guard_chunks=8)
    L = lab.learner
    ref = L._validation_cells()
    L.settings.slow_guard_unit_chunks = True
    try:
        got = L._validation_cells()
    finally:
        L.settings.slow_guard_unit_chunks = False
    for name in {n for n, _ in ref}:
        p = L.provider(name)
        if hasattr(p, "loss_unit_of"):
            recs = L.store.sample(L.settings.val_batch, loss="val:" + name, seed=L.settings.seed,
                                  strata={"family": 1.0}, provenance=L.settings.provenance)
            n_units = len({p.loss_unit_of(r) for r in recs})
            assert len([1 for n, _ in got if n == name]) <= min(8, n_units)
        else:
            assert {k: v for k, v in got.items() if k[0] == name} == {k: v for k, v in ref.items() if k[0] == name}


def test_the_gradient_trust_rule_steps_along_the_gradient_with_the_sign_steps_norm(lab_factory):
    """Research switch slow_update_rule="gradient_trust" (off by default): the applied update (before the projection)
    is the clipped, balanced gradient direction with the norm of AdamW's empty-state step; AdamW's moments untouched;
    the guard and its revert are unchanged."""
    lab = _lab(lab_factory, slow_protect_readers=False, slow_balance=False)
    L, m = lab.learner, lab.model
    L.settings.slow_update_rule = "gradient_trust"
    opt = L.optimizers[GROUP_ADAPTERS]
    before_state = {id(p): dict(opt.state[p]) for g in opt.param_groups for p in g["params"] if p in opt.state}
    ps = m.param_groups()[GROUP_ADAPTERS]
    w0 = [p.detach().clone() for p in ps]
    rec, notes = _slow(lab)
    ur = notes.get("update_rule") or {}
    assert ur.get("rule") == "gradient_trust" and ur["trust_norm"] > 0
    lr = notes["lr"][GROUP_ADAPTERS]
    assert abs(ur["trust_norm"] - lr * (ur["n"] ** 0.5)) < 1e-9 * max(1.0, ur["trust_norm"])
    if not (notes.get("guard") or {}).get("reverted"):
        d = torch.cat([(p.detach() - w).flatten() for p, w in zip(ps, w0)])
        assert 0.5 * ur["trust_norm"] < float(d.norm()) < 1.5 * ur["trust_norm"]
    after_state = {id(p): dict(opt.state[p]) for g in opt.param_groups for p in g["params"] if p in opt.state}
    assert set(after_state) == set(before_state)
