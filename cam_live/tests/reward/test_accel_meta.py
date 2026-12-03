"""ACCEL-META: computation-preserving accelerations of the learned reward's meta-gradient (every switch off by default).

    InnerConfig.returns_memo          R_psi, r, G and standardised G once per (psi, batch) inside a returns_scope
    InnerConfig.value_baseline_reuse  the value baseline on a detached alias of theta is the main forward's value
    MetaConfig.replay_memo            the "logged policy is current" replay remembered per update event
    MetaConfig.theta_memo             theta_K (values) remembered per event: refused episodes need no graph
    MetaConfig.zero_advantage_first   all advantages exactly 0: no differentiation of a gradient that is identically 0
    MetaConfig.lazy_query_encode      query rows encoded only once the independent-outcome count admits an update

Parity is checked against the reference path on the debug model: bitwise wherever the accelerated path evaluates the
same arithmetic (theta_K, the live policy update, every skipped / refused meta-update), float rounding where the
returns memo reorders the sum of the K inner steps' contributions to the meta-gradient, plus finite differences.
"""
import copy
import math

import pytest
import torch

from cam_live.config import CamLiveConfig
from cam_live.diagnostics.collect import LabCollector
from cam_live.diagnostics.world import LabConfig, LabVerifier, LabWorld, lab_task
from cam_live.reward import diagnose as dg
from cam_live.reward.inner import POLICY_PREFIX, TRUNK_PREFIX, GroupClip, InnerConfig
from cam_live.reward.integrity import params_hash
from cam_live.reward.meta import MetaGradient, QueryData, finite_difference, flat
from cam_live.reward.metalearner import MetaConfig

INNER_SW = ("returns_memo", "value_baseline_reuse")
META_SW = ("replay_memo", "theta_memo", "zero_advantage_first", "lazy_query_encode")


# ============================================================================================================ rig
def _stack(seed=0, *, inner=(), meta=(), min_independent=2):
    """The live meta-learning configuration (cold start: bootstrap mix 1, shadow update at meta_mix 0, importance
    weighting, trust-region step search, direct verified utility) on the debug model, LabWorld measurements
    authenticated by the verifier."""
    ec = dg.ExperimentConfig(inner_lr=0.01, inner_steps=2, entropy_coef=0.01, min_independent=min_independent,
                             lr_reward=1e-3)
    auth = dg.LabMeasurementAuth()
    model, store, clock, ml = dg.make_stack(seed, ec, mix=1.0, meta_mix=0.0, check_measurement=auth,
                                            estimator="query", utility="direct", target_kl=0.05, replay_matured=16,
                                            goal_coef=1.0, model_coef=1.0, **{k: (k in meta) for k in META_SW})
    for k in INNER_SW:                   # the reference path is explicit: the switches are on by default since 2026-12-03
        setattr(ml.inner.cfg, k, k in inner)
    return ec, auth, store, clock, ml


def _lifetime(ec, auth, store, clock, ml, *, seed=7, n_events=8, every=4, batch=12):
    """Act with the live policy, reward every decision, a real policy update on the ``batch`` newest decisions every
    ``every`` decisions (the agent's policy_update_every / policy_update_batch)."""
    lab = dict(ec.lab)
    lab.update(horizon_s=1e9, budget=1e9, target=10 ** 9)
    world = LabWorld(LabConfig(seed=seed, **lab), clock=clock)
    verifier = LabVerifier(world)
    act = dg.model_policy(ml, store, torch.Generator().manual_seed(50_000 + seed))
    rewarded, since, ups = [], [], []

    def on_step(rec):
        auth.register(rec, verifier)
        ml.internal_rewards([rec])
        rewarded.append(rec)
        since.append(rec)
        if len(since) >= every:
            ups.append(ml.policy_update(rewarded[-batch:]))
            since.clear()
    task = lab_task(world, objective_id=f"obj_lab_{seed}")
    ml.register_objective(task)
    LabCollector(store, max_context=ec.max_context, seq_start=1).run(world, act, every * n_events + every, seed=seed,
                                                                     on_step=on_step, task=task)
    return ups


_CACHE = {}


def _built(name, **kw):
    """(reference stack, accelerated stack) after the same lifetime, built once per module and deep-copied per use.
    Built independently (the live policy updates themselves run with or without the switches); record and experience
    ids are random per stack."""
    if name not in _CACHE:
        ref = _stack(**kw.get("stack", {}))
        acc = _stack(inner=INNER_SW, meta=META_SW, **kw.get("stack", {}))
        _CACHE[name] = (ref, _lifetime(*ref), acc, _lifetime(*acc))
    ref, ups_r, acc, ups_a = _CACHE[name]
    return copy.deepcopy(ref[-1]), ups_r, copy.deepcopy(acc[-1]), ups_a


def _pair(name="contrast"):
    """Two copies of one meta-learner after its lifetime (same ids): the reference, and one with every switch on."""
    ref, _, _, _ = _built(name)
    acc = copy.deepcopy(ref)
    _switch(acc, True)
    return ref, acc


def _switch(ml, on, inner=INNER_SW, meta=META_SW):
    for k in inner:
        setattr(ml.inner.cfg, k, on)
    for k in meta:
        setattr(ml.mc, k, on)


def _zero_utilities(ml):
    """Every verified query utility 0 (as in every live run so far): all advantages are exactly 0."""
    orig = ml._episode

    def ep(i):
        e = orig(i)
        if e is not None and e.utility:
            e.utility = [0.0] * len(e.utility)
        return e
    ml._episode = ep


def _record(rec):
    d = rec.to_dict()
    d.pop("meta_id")
    d.pop("ts")
    return d


def _opt_state(ml):
    st = ml.optimizer.state_dict()["state"]
    return {k: {n: (v.clone() if torch.is_tensor(v) else v) for n, v in s.items()} for k, s in st.items()}


# ============================================================================================================ tests
def test_switches_are_the_default():
    """2026-12-03: the exact meta switches are CAM Live's default (bitwise GPU parity on a run-10 copy)."""
    for f in INNER_SW:
        assert getattr(InnerConfig(), f) is True
        assert getattr(InnerConfig.from_cfg(CamLiveConfig.debug()), f) is True
    for f in META_SW:
        assert getattr(MetaConfig(), f) is True
        assert getattr(MetaConfig.from_cfg(CamLiveConfig.debug()), f) is True
    assert MetaConfig().theta_memo_cpu is True


def test_live_policy_updates_and_rewards_are_bitwise_identical():
    """The real inner update (K steps, trust-region step search, replay of matured decisions) with returns memo and
    value-baseline reuse: the same steps tried, the same KL, the same parameters bit for bit, the same rewards."""
    ref, ups_r, acc, ups_a = _built("contrast")
    assert len(ups_r) == len(ups_a) >= 4 and len(ref.events) == len(acc.events)
    for a, b in zip(ups_r, ups_a):
        assert a.hash_after == b.hash_after and a.hash_before == b.hash_before
        assert a.diagnostics["step_search"] == b.diagnostics["step_search"]
        assert a.losses == b.losses and a.intrinsic_reward_stats == b.intrinsic_reward_stats
        assert a.prediction_change == b.prediction_change
    assert [e.theta1_hash for e in ref.events] == [e.theta1_hash for e in acc.events]
    assert params_hash(ref.subset.live()) == params_hash(acc.subset.live())
    assert params_hash(ref.reward) == params_hash(acc.reward)
    st = acc.inner.memo_stats
    assert st["returns_hit"] > 0 and st["value_reuse"] > 0
    assert ref.inner.memo_stats == {"returns_hit": 0, "returns_miss": 0, "value_reuse": 0}


@pytest.fixture(scope="module")
def f64():
    """Float64 support / query batches of stored LabWorld decisions (two goal-free rows: the null goal is in psi)."""
    ec = dg.ExperimentConfig()
    model, store, clock, ml = dg.make_stack(3, ec, mix=0.0, goal_coef=1.0, model_coef=1.0)
    lt, _, _ = dg.lab_lifetime(ml, store, clock, ec, seed=4303, update_every=0, goal_free_rows=(2, 5))
    D = torch.float64
    ib = ml.inner.build_batch(store, lt.records[:8]).to(D)
    ibq = ml.inner.build_batch(store, lt.records[8:], policy_only=True).to(D)
    theta = ml.subset.snapshot(D)
    psi = {k: v.detach().clone().to(D).requires_grad_(True) for k, v in ml.reward.psi().items()}
    q = QueryData(batch=ibq, utility=torch.linspace(-1, 1, ibq.n, dtype=D), baseline=0.0)
    return ml, ib, theta, psi, q


def _engine(ml, K):
    return MetaGradient(ml.inner.inner_loss, ml.inner.logp, inner_lr=0.1, K=K,
                        grad_transform=GroupClip({POLICY_PREFIX: 1.0, TRUNK_PREFIX: 1.0}))


def _with(ml, on):
    for k in INNER_SW:
        setattr(ml.inner.cfg, k, on)


@pytest.mark.parametrize("K", [1, 2, 4])
def test_inner_update_bitwise_and_meta_gradient_within_rounding(f64, K):
    ml, ib, theta, psi, q = f64
    mg = _engine(ml, K)
    out = {}
    for on in (False, True):
        _with(ml, on)
        try:
            with ml.inner.returns_scope():
                tr = mg.inner_update(theta, psi, [ib], create_graph=True)
                nog = mg.inner_update(theta, {k: v.detach() for k, v in psi.items()}, [ib], create_graph=False)
            res = mg.meta_gradient(tr, q, "on_policy")
        finally:
            _with(ml, False)
        out[on] = (tr, nog, res)
    (tr0, ng0, r0), (tr1, ng1, r1) = out[False], out[True]
    for k in range(K + 1):                                   # every theta_k of both unrolls, bit for bit
        assert params_hash({n: v.detach() for n, v in tr0.thetas[k].items()}) == \
            params_hash({n: v.detach() for n, v in tr1.thetas[k].items()})
    assert params_hash(ng0.detached()) == params_hash(ng1.detached())
    assert tr0.inner_losses == tr1.inner_losses
    g0, g1 = flat(r0.grads), flat(r1.grads)
    assert float(g0.norm()) > 0
    assert float((g0 - g1).norm()) <= 1e-12 * float(g0.norm())   # the same sum, another order (float64 rounding)


def test_shared_returns_meta_gradient_matches_finite_differences(f64):
    ml, ib, theta, psi, q = f64
    mg = _engine(ml, 2)
    _with(ml, True)
    try:
        with ml.inner.returns_scope():
            res = mg.meta_gradient(mg.inner_update(theta, psi, [ib], create_graph=True), q, "on_policy")

        def J(p):
            with ml.inner.returns_scope():
                return float(mg.outer_surrogate(mg.inner_update(theta, p, [ib], create_graph=False).detached(),
                                                q).surrogate)
        g = flat(res.grads)
        sizes = [p.numel() for p in psi.values()]
        offs = [sum(sizes[:i]) for i in range(len(sizes))]
        gen = torch.Generator().manual_seed(1)
        coords = [o + int(j) for o, s in zip(offs, sizes) for j in torch.randperm(s, generator=gen)[:2].tolist()]
        fd = finite_difference(J, {k: v.detach() for k, v in psi.items()}, eps=1e-4, coords=coords)
        assert float((fd[coords] - g[coords]).norm() / g[coords].norm()) < 1e-4
        d = torch.randn(g.numel(), dtype=torch.float64, generator=gen)
        d = d / d.norm()
        base = flat({k: v.detach() for k, v in psi.items()})

        def unflat(v):
            out, i = {}, 0
            for n, p in psi.items():
                out[n] = v[i:i + p.numel()].view(p.shape)
                i += p.numel()
            return out
        dd = (J(unflat(base + 1e-4 * d)) - J(unflat(base - 1e-4 * d))) / 2e-4
        assert abs(float(g @ d) - dd) / abs(dd) < 1e-5
    finally:
        _with(ml, False)


def test_returns_scope_matches_inputs_by_identity_and_version(f64):
    ml, ib, theta, psi, q = f64
    pd = {k: v.detach().clone() for k, v in psi.items()}
    inner = ml.inner
    assert inner._returns_memo is None
    with inner.returns_scope():                              # switch off: the scope does nothing
        assert inner._returns_memo is None
    _with(ml, True)
    try:
        st = inner.memo_stats
        with inner.returns_scope():
            h0, m0 = st["returns_hit"], st["returns_miss"]
            a = inner._psi_side(pd, ib, False)
            b = inner._psi_side(pd, ib, False)
            assert all(x is y for x, y in zip(a, b))
            c = inner._psi_side(pd, ib.with_mix(ib.mix), False)       # a copy with the same inputs
            assert all(x is y for x, y in zip(a, c))
            assert (st["returns_hit"] - h0, st["returns_miss"] - m0) == (2, 1)
            inner._psi_side(pd, ib.with_mix(0.5), False)              # another mix
            inner._psi_side(pd, ib, True)                             # reward detached
            with torch.no_grad():
                inner._psi_side(pd, ib, False)                        # another grad mode
            with inner.returns_scope():                               # nested: the same memo
                inner._psi_side(pd, ib, False)
            assert (st["returns_hit"] - h0, st["returns_miss"] - m0) == (3, 4)
            name = next(iter(pd))
            pd[name].add_(0.0)                                        # an in-place write: a different input
            d = inner._psi_side(pd, ib, False)
            assert d[3] is not a[3] and st["returns_miss"] - m0 == 5
            ref = inner._psi_side_compute(pd, ib, False)
            assert all(torch.equal(x, y) for x, y in zip(d, ref))     # the memoised values are the plain values
        assert inner._returns_memo is None                            # released with the scope
    finally:
        _with(ml, False)


def test_value_baseline_reuse_only_on_a_detached_alias(f64):
    ml, ib, theta, psi, q = f64
    inner = ml.inner
    th = {n: v.detach().requires_grad_(True) for n, v in theta.items()}
    assert inner._detached_alias({n: v.detach() for n, v in th.items()}, th)
    assert not inner._detached_alias(th, th)                          # the same graph node: the inner gradient sees it
    assert not inner._detached_alias({n: v.detach().clone() for n, v in th.items()}, th)
    alias = {n: v * 1.0 for n, v in th.items()}                       # a graph-connected alias (unroll step >= 1)
    assert not inner._detached_alias(alias, th)
    one = dict({n: v.detach() for n, v in th.items()})
    one.pop(next(iter(one)))
    assert not inner._detached_alias(one, th)
    trunk = inner.subset.trunk
    was, mode = trunk.center_belief, trunk.training
    try:
        trunk.center_belief = True
        trunk.train(True)                                             # a forward that updates a running mean
        assert not inner._detached_alias({n: v.detach() for n, v in th.items()}, th)
    finally:
        trunk.center_belief = was
        trunk.train(mode)
    # the loss itself: identical value and inner gradient, one policy forward fewer
    sg = {n: v.detach() for n, v in th.items()}
    L0 = inner.functional(th, psi, ib, theta_sg=sg)
    g0 = torch.autograd.grad(L0, list(th.values()), allow_unused=True)
    _with(ml, True)
    try:
        n0 = inner.memo_stats["value_reuse"]
        L1 = inner.functional(th, psi, ib, theta_sg=sg)
        assert inner.memo_stats["value_reuse"] == n0 + 1
        g1 = torch.autograd.grad(L1, list(th.values()), allow_unused=True)
    finally:
        _with(ml, False)
    assert torch.equal(L0.detach(), L1.detach())
    assert all((a is None and b is None) or torch.equal(a, b) for a, b in zip(g0, g1))


def test_query_meta_update_zero_advantage_regime_is_bitwise_identical():
    """The live regime (every meta-update so far: verified utilities all 0, most episodes refused by the outer
    estimate's support checks): identical records, psi, optimizer, consumed rows and running mean of J_hat on every
    call, while after the first call no unroll, replay or outer differentiation is run at all."""
    ref, acc = _pair()
    _zero_utilities(ref)
    _zero_utilities(acc)
    for call in range(3):
        u0 = acc.accel_stats["unrolls"] + acc.accel_stats["replays"]
        a, b = ref.meta_update(), acc.meta_update()
        assert a.skipped_reason.startswith("zero_advantage") and a.n_query > 0, a.skipped_reason
        assert _record(a) == _record(b)
        assert params_hash(ref.reward) == params_hash(acc.reward)
        assert ref._used == acc._used and ref.engine.objective_ema == acc.engine.objective_ema
        assert _opt_state(ref).keys() == _opt_state(acc).keys()
        if call:
            assert acc.accel_stats["unrolls"] + acc.accel_stats["replays"] == u0
    st = acc.accel_stats
    assert st["theta_memo_hit"] > 0 and st["replay_memo_hit"] > 0 and st["zero_advantage_skipped"] > 0
    assert st["precheck_refused"] > 0


def test_query_meta_update_with_contrast_memos_bitwise_returns_memo_within_rounding():
    """Utilities with contrast (the update is applied): with the memos alone the arithmetic of every differentiated
    episode is the reference's (bitwise); with the returns memo the meta-gradient is the same sum in another order.
    After psi moved every remembered value is invalid and recomputed (the second call is compared too)."""
    ref, acc = _pair()
    memo_only = copy.deepcopy(acc)
    _switch(memo_only, False, meta=())
    recs = {}
    for name, ml in (("ref", ref), ("memo", memo_only), ("all", acc)):
        recs[name] = []
        for _ in range(2):
            ml.mc.min_independent = 2
            recs[name].append((_record(ml.meta_update()), params_hash(ml.reward),
                               {k: v.detach().clone() for k, v in ml.reward.psi().items()}, set(ml._used)))
    assert recs["ref"][0][0]["applied"], recs["ref"][0][0]["skipped_reason"]
    for i in range(2):
        r, m, a = recs["ref"][i], recs["memo"][i], recs["all"][i]
        assert r[0] == m[0] and r[1] == m[1] and r[3] == m[3]                     # memos: bitwise
        assert r[3] == a[3]
        da, dr = dict(a[0]), dict(r[0])
        for k in ("meta_grad_norm", "reward_version_after", "reward_version_before"):
            da.pop(k), dr.pop(k)
        da["diagnostics"].pop("meta_grad_norm", None), dr["diagnostics"].pop("meta_grad_norm", None)
        assert da == dr
        assert a[0]["meta_grad_norm"] == pytest.approx(r[0]["meta_grad_norm"], rel=1e-5)
        assert max(float((a[2][k] - r[2][k]).abs().max()) for k in r[2]) < 1e-6
    assert memo_only.accel_stats["unrolls"] > 0


def test_remembered_theta_K_then_contrast_differentiates_exactly():
    """A zero-advantage call leaves psi and the rows in place and fills the memo; when contrast arrives the supported
    episodes are differentiated from a freshly built unroll (memo hits decide only what needs no graph)."""
    ref, acc = _pair()
    memo_only = copy.deepcopy(acc)
    _switch(memo_only, False, meta=())
    out = {}
    for name, ml in (("ref", ref), ("memo", memo_only), ("all", acc)):
        zero = {"on": True}
        orig = ml._episode

        def ep(i, orig=orig, zero=zero):
            e = orig(i)
            if zero["on"] and e is not None and e.utility:
                e.utility = [0.0] * len(e.utility)
            return e
        ml._episode = ep
        first = ml.meta_update()
        assert first.skipped_reason.startswith("zero_advantage"), first.skipped_reason
        zero["on"] = False
        second = ml.meta_update()
        out[name] = (_record(first), _record(second), params_hash(ml.reward),
                     {k: v.detach().clone() for k, v in ml.reward.psi().items()}, set(ml._used))
    assert out["ref"][1]["applied"], out["ref"][1]["skipped_reason"]
    assert out["ref"][0] == out["memo"][0] == out["all"][0]
    assert out["ref"][1] == out["memo"][1] and out["ref"][2] == out["memo"][2] and out["ref"][4] == out["memo"][4]
    assert memo_only.accel_stats["theta_memo_hit"] > 0 and memo_only.accel_stats["replay_memo_hit"] > 0
    a, r = out["all"], out["ref"]
    assert a[1]["meta_grad_norm"] == pytest.approx(r[1]["meta_grad_norm"], rel=1e-5) and a[4] == r[4]
    assert max(float((a[3][k] - r[3][k]).abs().max()) for k in r[3]) < 1e-6


def test_lazy_query_encode_encodes_nothing_for_a_refused_call_and_the_same_rows_otherwise():
    ref, acc = _pair()
    calls = {"ref": 0, "acc": 0}
    for name, ml in (("ref", ref), ("acc", acc)):
        orig = ml.inner.build_batch

        def bb(*a, name=name, orig=orig, **k):
            calls[name] += int(bool(k.get("policy_only")))
            return orig(*a, **k)
        ml.inner.build_batch = bb
    for ml in (ref, acc):
        ml.mc.min_independent = 10 ** 6
    a, b = ref.meta_update(), acc.meta_update()
    assert a.skipped_reason.startswith("insufficient_independent_outcomes") and _record(a) == _record(b)
    assert calls["ref"] > 0 and calls["acc"] == 0
    assert ref.ready() == acc.ready() and calls["acc"] == 0
    for ml in (ref, acc):
        ml.mc.min_independent = 2
    n_ref = calls["ref"]
    a, b = ref.meta_update(), acc.meta_update()
    assert a.applied and _record(a)["n_query"] == _record(b)["n_query"] and a.estimator == b.estimator
    assert calls["acc"] == calls["ref"] - n_ref                     # the same query batches, once each


def test_episode_memo_is_invalidated_by_anything_theta_K_depends_on():
    _, acc = _pair()
    ev = acc.events[-2:]
    dev = next(acc.reward.parameters()).device
    e1 = acc._episode_memo(ev, ev[-1].inner_lr, 2, dev)
    e1["current"] = True
    assert acc._episode_memo(ev, ev[-1].inner_lr, 2, dev) is e1                 # unchanged inputs: the same entry
    assert acc._episode_memo(ev, ev[-1].inner_lr * 2, 2, dev) is not e1         # another step
    assert acc._episode_memo(ev, ev[-1].inner_lr, 2, dev) is not e1             # (and the old one is gone)
    e2 = acc._episode_memo(ev, ev[-1].inner_lr, 2, dev)
    with torch.no_grad():
        next(acc.reward.parameters()).add_(1e-3)                                 # psi moved
    e3 = acc._episode_memo(ev, ev[-1].inner_lr, 2, dev)
    assert e3 is not e2
    acc.mc.meta_mix = 0.5                                                        # another mix
    assert acc._episode_memo(ev, ev[-1].inner_lr, 2, dev) is not e3
    acc.mc.meta_mix = 0.0
    e4 = acc._episode_memo(ev, ev[-1].inner_lr, 2, dev)
    n = torch.get_num_threads()
    torch.set_num_threads(max(1, n - 1) if n > 1 else 2)                         # another reduction order
    try:
        assert acc._episode_memo(ev, ev[-1].inner_lr, 2, dev) is not e4
    finally:
        torch.set_num_threads(n)
    acc._episode_memo(ev, ev[-1].inner_lr, 2, dev)
    acc.load_state_dict(acc.state_dict())                                        # restored events: nothing kept
    assert acc._ep_memo == {}


def test_outer_only_is_meta_gradients_bookkeeping(f64):
    ml, ib, theta, psi, q = f64
    mg = _engine(ml, 2)
    tr = mg.inner_update(theta, psi, [ib], create_graph=True)
    ibq = q.batch
    D = torch.float64
    cases = {"supported": QueryData(batch=ibq, utility=q.utility, baseline=0.0,
                                    behaviour_logp=ml.inner.logp(tr.detached(), ibq).detach()),
             "unsupported": QueryData(batch=ibq, utility=q.utility, baseline=0.0,
                                      behaviour_logp=torch.full((ibq.n,), math.log(1e-8), dtype=D))}
    for name, qq in cases.items():
        for est in ("on_policy", "importance"):
            mg.objective_ema = 0.25
            r_ref = mg.meta_gradient(mg.inner_update(theta, psi, [ib], create_graph=True), qq, est)
            ema_ref = mg.objective_ema
            mg.objective_ema = 0.25
            r_acc = mg.outer_only(tr.detached(), psi, qq, est, K=2, inner_lr=0.1, note_objective=True)
            assert (r_acc.supported, r_acc.reason, r_acc.estimator) == (r_ref.supported, r_ref.reason, r_ref.estimator)
            for f in ("n", "n_groups", "ess", "max_weight", "clipped_fraction", "objective"):
                assert getattr(r_acc, f) == getattr(r_ref, f), (name, est, f)
            assert mg.objective_ema == ema_ref
            if r_acc.supported:
                assert set(r_acc.grads) == set(psi) and r_acc.grad_norm == 0.0
                mg.objective_ema = 0.25
                mg.outer_only(tr.detached(), psi, qq, est, K=2, inner_lr=0.1)      # without note: no state change
                assert mg.objective_ema == 0.25
    assert any(not mg.outer_only(tr.detached(), psi, qq, "importance", K=2, inner_lr=0.1).supported
               for qq in cases.values())


def test_all_advantages_zero_is_exact():
    from cam_live.reward.metalearner import MetaLearner, _Episode
    e = _Episode(0, [], "", "", None, ["a", "b"], [0.0, 1.0], [True, True], ["g", "h"], [False, False], set(), [])
    rows = [(0, 0), (0, 1)]
    assert MetaLearner._all_advantages_zero([e], rows, {(0, 0): 0.0, (0, 1): 1.0}, "cpu")
    assert not MetaLearner._all_advantages_zero([e], rows, {(0, 0): 0.0, (0, 1): 1.0 + 1e-6}, "cpu")
    assert not MetaLearner._all_advantages_zero([e], rows, {(0, 0): 1e-12, (0, 1): 1.0}, "cpu")
    assert not MetaLearner._all_advantages_zero([e], rows, {(0, 0): float("nan"), (0, 1): 1.0}, "cpu")
