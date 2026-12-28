"""The one path. Every test runs the real ``research_episode`` with a small investigator."""
import json
import subprocess

import pytest
import torch

from swm2.v3gpu import contract, crossing as CR, episode as E, graph as G, keyed as KE, learn as LE, rivals as RV, standalone as SA, teach as T, workspace as WS, worlds as W

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the card")
BUD = E.Budget(work=3000.0, labels=32, rounds=6, trial=8, final=12)
SCRIPT = E.Script("observe", "probe", "revise", "observe", "probe", "revise")


def small(seed=0, noise=0.05, **k):
    torch.manual_seed(seed)
    a = WS.Investigator(**{**dict(d=64, blocks=2, depth=1, K=4, heads=2, dr=16), **k}).cuda()
    with torch.no_grad():
        for p in a.parameters():
            p.add_(noise * torch.randn_like(p))
    return a


def setup(B=6, seed=0, **k):
    return T.problems(seed, B, W.TRAIN, most=32, q=32, **k)


def run(a, env, key, policy=SCRIPT, **k):
    with torch.no_grad():
        return E.research_episode(a, env, k.pop("budget", BUD), key, k.pop("iv", None), policy=policy, **k)


def same(g, h):
    return all(torch.equal(getattr(g, f), getattr(h, f)) for f in G.Graphs.F)


def test_nobody_inside_can_reach_the_judge_and_unbought_rows_change_nothing():
    a, (key, w, env, judge) = small(), setup()
    assert not any(isinstance(v, (W.World, W.Judge)) for v in env.__dict__.values())
    x = run(a, env, key, E.Script("observe", "probe", "revise"))
    env._y[:, 16:], env._X[:, 16:] = (env._y[:, 16:] + 1) % env.k[:, None], 7.0                # what was never bought
    y = run(a, env, key, E.Script("observe", "probe", "revise"))
    assert (x[0].n == 16).all() and same(x[0].graphs, y[0].graphs) and torch.equal(x[2].Z, y[2].Z) and torch.equal(x[0].work, y[0].work)


def test_forecasts_are_made_before_the_outcome():
    """Other answers in the second portion: everything said and decided until it is bought is the same, what follows is not."""
    a, (key, w, env, judge) = small(), setup()
    x = run(a, env, key)
    env._y[:, 8:16] = (env._y[:, 8:16] + 1) % env.k[:, None]
    y = run(a, env, key)
    assert torch.equal(x[1][1].said, y[1][1].said) and x[1][1].seal == y[1][1].seal and torch.equal(x[1][1].logits, y[1][1].logits)
    assert not torch.equal(x[1][1].seen, y[1][1].seen) and not torch.equal(x[1][2].logits, y[1][2].logits)


def test_no_trial_weight_reaches_deployment(monkeypatch):
    """The deployed learner is the same whatever the trials left behind, and it is the one that the exported bytes alone produce."""
    a, (key, w, env, judge) = small(), setup()
    art, tr, s = run(a, env, key)
    r = E.deploy(art, env, BUD, key, judge)
    back, t = SA.unpack([SA.pack(art, b, r.updates) for b in range(6)], art.n)
    assert same(back.graphs, art.graphs) and torch.allclose(E.deploy(back, env, BUD, key, judge).loss, r.loss, atol=1e-5)
    X, y, on = env.rows(art.n)
    for b in range(6):
        ask = SA.fit(SA.pack(art, b, r.updates), X[b][on[b]], y[b][on[b]], env.classes[b], key[b:b + 1])
        l = -ask(judge.X[b]).gather(1, judge.y[b][:, None]).mean()
        assert abs(float(l) - float(r.loss[b])) < 2e-3, (b, float(l), float(r.loss[b]))


def test_everything_is_paid_and_nobody_spends_more_than_there_is():
    a, (key, w, env, judge) = small(), setup(B=16)
    for work in (400.0, 1500.0, 6000.0):
        b = E.Budget(work=work, labels=32, rounds=6, trial=8, final=12)
        for pol in (E.Learned(), E.Chance(), SCRIPT):
            art, tr, s = run(a, env, key, pol, budget=b)
            r = E.deploy(art, env, b, key, judge)
            ok = r.updates > 1
            assert (r.work[ok] <= work * 1.0001).all() and (art.n <= 32).all()
            spent = [t.work for t in tr]
            assert all((q >= p).all() for p, q in zip(spent, spent[1:])) and (spent[0] > 0).all()


def test_neighbours_and_order_of_the_batch_change_nothing():
    a, (key, w, env, judge) = small(), setup(B=8)
    x = run(a, env, key, E.Learned())
    i = torch.tensor([5, 2, 7, 0], device="cuda")
    y = run(a, env.pick(i), key[i], E.Learned())
    assert torch.equal(torch.stack([t.act for t in y[1]]), torch.stack([t.act[i] for t in x[1]])[:len(y[1])]) and same(y[0].graphs, x[0].graphs.pick(i))
    assert torch.allclose(y[2].Z.float(), x[2].Z[i].float(), atol=1e-3) and torch.equal(y[0].n, x[0].n[i])


def test_a_fork_goes_on_as_the_episode_did():
    a, (key, w, env, judge) = small(), setup()
    x = run(a, env, key)
    _, _, s = run(a, env, key, iv=E.Intervention(stop_at=3))
    s = E.State.unpack(s.pack())
    y = run(a, env, key, state=s)
    assert same(x[0].graphs, y[0].graphs) and torch.equal(x[0].work, y[0].work) and torch.equal(x[2].Z, y[2].Z)


def test_hypotheses_with_opposite_mistakes_part():
    """Identical hypotheses, one told that it fails on the first half of the rows, the other on the second: same mean loss, different states. Equal mistakes: equal states."""
    a = small()
    with torch.no_grad():
        Z, En = a.slots[None].repeat(1, 1, 1).clone(), torch.randn(1, 16, 64, device="cuda")
        h = a.where["hypotheses"]
        Z[:, h] = Z[:, h][:, :1]
        feed = torch.zeros(1, 4, 16, WS.FEED, device="cuda")
        feed[..., -1] = 1
        feed[0, 0, :8, 0] = feed[0, 1, 8:, 0] = feed[0, 2, :8, 0] = 2
        t = torch.zeros(1, 4, WS.TRIED, device="cuda")
        o = a.hear(Z, En, torch.ones(1, 16, dtype=torch.bool, device="cuda"), feed, t)[0, h]
    assert not torch.allclose(o[0], o[1], atol=1e-3) and torch.allclose(o[0], o[2], atol=1e-5)


def test_every_part_that_acts_is_trained_by_the_path():
    a, (key, w, env, judge) = small(), setup(B=8)
    art, tr, s = E.research_episode(a, env, BUD, key, policy=SCRIPT, questions=judge.X)
    l, x = T.graphs_and_belief(a, tr, env, BUD, s, judge, key, 8)
    f = T.actions(T.forks(a, env, w, BUD, key, judge, 2, E.Learned()))
    sum(T.WEIGHT[k] * v for k, v in {**l, **f}.items()).backward()
    idle = [n for n, p in a.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    assert all(n.startswith("writer.w.") for n in idle), idle                                   # written starting weights are a channel of their own, not used here


def test_a_decision_said_again_has_the_same_probability():
    a, (key, w, env, judge) = small(), setup()
    _, tr, s = run(a, env, key, E.Script("observe", "probe"))
    h, Z, k = torch.randn(6, 4, 64, device="cuda"), torch.randn(6, a.S, 64, device="cuda"), KE.sub(key, 4)
    for old, st in ((None, None), (s.graphs, s.tried.flatten(0, 1))):
        x = a.writer(h, Z, k, "again", old, st)
        y = a.writer(h, Z, k, "other", old, st, forced=x)
        assert same(x["graphs"], y["graphs"]) and torch.allclose(x["logp"], y["logp"], atol=1e-4) and not x["graphs"].wrong().any()


def test_a_kept_part_is_the_part_that_was_there():
    a, (key, w, env, judge) = small(noise=0.2), setup(B=16)
    seen = []
    real = a.writer.forward

    def spy(h, Z, key, name, old=None, stats=None, **k):
        r = real(h, Z, key, name, old, stats, **k)
        if old is not None:
            seen.append((old, r))
        return r
    a.writer.forward = spy
    run(a, env, key)
    assert seen
    for old, r in seen:
        p, cut = old.pick(r["parent"]), r["cut"]
        m = torch.arange(G.N, device="cuda")[None] < cut[:, None]
        assert all(torch.equal(getattr(p, f)[m], getattr(r["graphs"], f)[m]) for f in ("op", "a", "b", "c", "slot"))
        assert (r["parent"] // 4 == torch.arange(len(cut), device="cuda") // 4).all()
        k = r["keep"]
        assert same(p.pick(k), r["graphs"].pick(k))
    assert any((~r["keep"]).any() for _, r in seen)


def test_the_slope_by_which_rules_are_taught_points_where_the_loss_goes():
    """First-order derivative by log step size against finite differences of the whole deployment (short training, where it should hold)."""
    key, w, env, judge = setup(B=24, seed=3)
    g, b = RV.usual(["sum of parts"]), E.Budget(final=6)
    art = RV.fixed(env, g, b, key, rule=LE.rule(24, lr=0.01, wd=0.5, power=0.5))
    r = E.deploy(art, env, b, key, judge, train=True)
    est = sum((r.pull[k] * r.moved[k]).flatten(1).sum(1) for k in r.pull)
    d = []
    for e in (1.05, 1 / 1.05):
        a2 = RV.fixed(env, g, b, key, rule=LE.rule(24, lr=0.01 * e, wd=0.5, power=0.5))
        d.append(E.deploy(a2, env, b, key, judge).loss)
    fd = (d[0] - d[1]) / (2 * torch.log(torch.tensor(1.05)))
    assert torch.corrcoef(torch.stack([est, fd.float()]))[0, 1] > 0.8 and (est.sign() == fd.sign())[fd.abs() > 0.01].float().mean() > 0.8


def test_the_reference_driver_runs_on_a_real_episode_and_broken_researchers_lose_the_claim():
    a, (key, w, env, judge) = small(noise=0.3), setup(B=12)
    pol = E.Script("observe", "probe", "revise", "observe", "probe", "revise")
    rows = [r for r in CR.pairs(a, env, BUD, key, judge, pol, most=5) if "refused" not in r]
    assert rows and any(r["topology_changed"] for r in rows)
    for r in rows:
        assert r["rows"]["own_none"]["topology"] != "" and len(r["rows"]) == 8
    deaf = small(noise=0.3)
    deaf.hear = lambda Z, *x: Z                                                                 # nothing that a trial says gets in
    real = E._event
    try:
        E._event = lambda *x: None
        with torch.no_grad():
            deaf.writer.kid.weight[:, -WS.TRIED:] = 0
        rows = [r for r in CR.pairs(deaf, env, BUD, key, judge, pol, most=5) if "refused" not in r]
    finally:
        E._event = real
    assert rows and not any(r["topology_changed"] or r["update_changed"] or r["action_changed"] or r["feedback_benefit"] for r in rows)


def test_rivals_pay_from_the_same_purse():
    key, w, env, judge = setup(B=8)
    for work in (30.0, 300.0):
        b = E.Budget(work=work, trial=8, final=12)
        for src, half in (("chance", False), ("usual", False), ("chance", True)):
            a, m = RV.search(env, b, key, src, 32, half)
            assert (E.deploy(a, env, b, key, judge).work <= work * 1.0001).all() and (work < 100 or (m >= 1).all())      # with next to nothing, one candidate goes untried


def test_sealed_families_stay_closed():
    with pytest.raises(PermissionError):
        W.World(KE.keys(0, 2), W.SEALED)


def test_the_contract_stops_the_real_runner_and_reader(tmp_path):
    """In a copy: a missing header, another rubric, another role or a further file stop the check that dispatcher and reader call."""
    subprocess.run(["git", "clone", "-q", "--shared", "--branch", "claude/agentrs-rsi-v2", contract.ROOT, tmp_path / "c"], check=True)
    c = tmp_path / "c"
    assert contract.check(str(c))
    for f, change in (("CLAUDE.md", lambda t: t.split("\n", 1)[1]), ("v3/score.py", lambda t: t.replace("cost", "price", 1)), ("AGENTS.md", lambda t: t.replace("GPU", "CPU"))):
        old = (c / f).read_text()
        (c / f).write_text(change(old))
        with pytest.raises(subprocess.CalledProcessError):
            contract.check(str(c))
        (c / f).write_text(old)
    (c / "v3" / "json.py").write_text("")
    with pytest.raises(subprocess.CalledProcessError):
        contract.check(str(c))
    (c / "v3" / "json.py").unlink()
    subprocess.run(["git", "checkout", "-q", "-b", "claude/great-ptolemy-vzat1v"], cwd=c, check=True)
    with pytest.raises(subprocess.CalledProcessError):
        contract.check(str(c))


def test_what_a_graph_adds_to_the_mixture():
    """Against plain recomputation; a graph that repeats another adds less than one that knows what the others do not."""
    rows = torch.log(torch.rand(3, 4, 50, device="cuda"))
    rows[:, 1] = rows[:, 0]
    b = torch.log_softmax(torch.randn(3, 4, device="cuda"), 1)
    d, w = T.part(rows, b), 0.5 * b.exp() + 0.125
    for k in range(4):
        i = [j for j in range(4) if j != k]
        rest = -torch.log((w[:, i, None] / w[:, i, None].sum(1, keepdim=True) * rows[:, i].exp()).sum(1)).mean(1)
        full = -torch.log((w[..., None] * rows.exp()).sum(1)).mean(1)
        assert torch.allclose(d[:, k], rest - full, atol=1e-5)


def test_the_mixture_is_deployed_afresh_and_paid():
    a, (key, w, env, judge) = small(), setup(B=8)
    art, tr, s = run(a, env, key)
    m = E.deploy_together(E.together(a, s, tr[-1].out.belief), env, BUD, key, judge)
    assert ((m.work <= BUD.work * 1.0001) | (m.updates == 1)).all() and (m.loss <= -(tr[-1].out.belief.exp()[..., None]).log().amax(1)[:, 0] + m.one + 1e-4).all()
    only = torch.full((8, 4), -1e9, device="cuda")
    only[:, 2] = 0
    x = E.deploy_together(E.together(a, s, only), env, BUD, key, judge)
    assert torch.allclose(x.loss, x.one, atol=1e-5)

