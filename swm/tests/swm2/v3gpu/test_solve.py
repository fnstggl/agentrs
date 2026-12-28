"""Children that are solved: closed form against leaving out by hand, written gradients against differences, evidence and purse as in every episode."""
import pytest
import torch

from swm2.v3gpu import episode as E, graph as G, keyed as KE, learn as LE, solve as SO, standalone as SA, teach as T, worlds as W

from test_episode import run, same, setup, small

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the card")
BUD = E.Budget(work=3000.0, labels=32, rounds=6, how="solve", starts=2)
SCRIPT = E.Script("observe", "probe", "revise", "observe", "probe", "revise")


def test_the_closed_form_is_leaving_out_by_hand_and_the_artifact_stands_alone():
    a, (key, w, env, judge) = small(noise=0.2), setup(5)
    art, tr, s = run(a, env, key, SCRIPT, budget=BUD)
    d = E.deploy(art, env, BUD, key, judge)
    raws = [SA.pack(art, b, torch.zeros(env.B)) for b in range(env.B)]
    back, _ = SA.unpack(raws, art.n)
    assert torch.allclose(E.deploy(back, env, BUD, key, judge).loss, d.loss, atol=1e-5)
    X, y, on = env.rows(art.n)
    for b in range(env.B):
        n = int(art.n[b])
        lp = SA.solved(raws[b], X[b, :n], y[b, :n], env.classes[b], key[b:b + 1])(judge.X[b])
        assert abs(float(-lp.gather(1, judge.y[b][:, None]).mean()) - float(d.loss[b])) < 2e-3


def test_gradients_of_means_and_spreads_are_differences(monkeypatch):
    """In double precision and graph by graph: with 32 bits the difference quotient is worse than the derivative."""
    real = SO.starts
    monkeypatch.setattr(SO, "starts", lambda *a, **k: G.Params({n: v.double() for n, v in real(*a, **k).items()}))
    key, w, env, judge = setup(6, 3)
    X, y, on = env.rows(torch.tensor([8, 16, 32, 8, 16, 32], device="cuda"))
    M, k = 36, KE.sub(key, 6)
    g, prob = G.randomly(k, name="solve test"), torch.arange(6, device="cuda").repeat_interleave(6)
    made = {n: 0.3 * v.double() for n, v in G.fresh(k, 4, "means").items()}
    rule = {n: v.double() for n, v in LE.rule(M, "cuda").items()}
    want, parts = judge.y[prob][..., None], [n for n in made if n not in ("O", "Ob")]
    fit = lambda m, r, grad=False: SO.Fit(g, prob, X.double(), y, on, env.classes, k, "t", judge.X.double(), m, r, 2, grad=grad)
    each = lambda said, sc: -said.double().gather(2, want)[..., 0].mean(1) - 0.5 * sc.double()
    leaf = {n: v.clone().requires_grad_() for n, v in made.items()}, {n: v.clone().requires_grad_() for n, v in rule.items()}
    f = fit(*leaf, True)
    L, _ = f.written(f.pull(lambda said, sc: each(said, sc).sum())[1], *leaf, clip=1e9)
    torch.manual_seed(0)
    for at in (0, 1):
        d = torch.autograd.grad(L, [leaf[at][n] for n in parts], retain_graph=True)
        u = [torch.randn_like(v) for v in d]
        if at:
            u = [torch.nn.functional.one_hot(torch.tensor(SO.SCALE, device="cuda"), v.shape[-1]) * v for v in u]
        said = sum((a * b).flatten(1).sum(1) for a, b in zip(d, u))
        q = [[dict(made), dict(rule)] for _ in range(2)]
        for sgn, z in zip((1, -1), q):
            z[at].update({n: z[at][n] + sgn * 1e-5 * b for n, b in zip(parts, u)})
        seen = (each(*(lambda x: (x.said, x.score))(fit(*q[0]))) - each(*(lambda x: (x.said, x.score))(fit(*q[1])))) / 2e-5
        assert float(said.abs().max()) > 0.02 and ((said - seen).abs() < 0.002 + 0.02 * said.abs()).all(), (at, said.tolist(), seen.tolist())


def test_rows_that_were_not_bought_and_neighbours_change_nothing():
    a, (key, w, env, judge) = small(), setup(6)
    art, tr, s = run(a, env, key, SCRIPT, budget=BUD)
    e2 = env.pick(torch.arange(6, device="cuda"))
    later = torch.arange(32, device="cuda")[None] >= art.n[:, None]
    e2._X = torch.where(later[..., None, None], 9.0, e2._X)
    art2, tr2, s2 = run(a, e2, key, SCRIPT, budget=BUD)
    assert same(art.graphs, art2.graphs) and all(torch.equal(art.made[k], art2.made[k]) for k in art.made)
    assert torch.equal(E.deploy(art, env, BUD, key, judge).loss, E.deploy(art2, e2, BUD, key, judge).loss)
    X, y, _ = env.rows(torch.full((6,), 32, device="cuda"))
    n = torch.tensor([8, 9, 16, 20, 31, 32], device="cuda")
    on = torch.arange(32, device="cuda")[None] < n[:, None]
    g, r = G.randomly(key, name="q"), torch.arange(6, device="cuda")
    whole = SO.Fit(g, r, X, y, on, env.classes, key, "t", judge.X)
    for b in range(6):
        i = r[b:b + 1]
        one = SO.Fit(g.pick(i), i * 0, X[i, :n[b]], y[i, :n[b]], on[i, :n[b]], env.classes[i], key[i], "t", judge.X[i])
        assert torch.allclose(one.said[0], whole.said[b], atol=2e-3) and abs(float(one.score[0] - whole.score[b])) < 1e-3


def test_a_solved_episode_is_paid_heard_on_all_rows_and_teaches_every_part():
    a, (key, w, env, judge) = small(), setup(6)
    art, tr, s = E.research_episode(a, env, BUD, key, policy=SCRIPT, questions=judge.X)
    t = next(x for x in tr if hasattr(x, "trial"))
    n = t.n[t.trial.where]
    assert torch.equal(t.trial.feed[..., -1].sum(2), n[:, None].expand(-1, a.K).float())
    m = E.deploy_together(E.together(a, s, tr[-1].out.belief), env, BUD, key, judge)
    assert (m.work <= BUD.work).all() and torch.isfinite(m.loss).all()
    L, x = T.solved(a, tr, env, s, judge, key)
    sum(L.values()).backward()
    for name, p in a.named_parameters():
        if any(q in name for q in ("act.", "value.", "writer.r.", "writer.w.O")):
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert float(a.writer.w["W"].weight.grad.abs().sum()) > 0 and float(a.told.weight.grad.abs().sum()) > 0
