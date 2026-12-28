"""The action "retrieve": graphs out of a memory, by the investigator's own ratings, paid like everything else."""
import pytest
import torch

from swm2.v3gpu import episode as E, graph as G, keyed as KE, teach as T, workspace as WS, worlds as W

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")
BUD = E.Budget(work=1e6, labels=64, rounds=8, how="solve")


def setting(B=6, L=40, seed="memory"):
    torch.manual_seed(1)
    agent = WS.Investigator(d=128, cards=True).cuda()
    torch.nn.init.normal_(agent.rate.weight, std=0.5)                                        # an untrained rating says the same of every graph
    key, w, env, judge = T.problems(seed, B, W.TRAIN)
    return agent, key, env, judge, E.Memory(G.randomly(KE.keys("library", L), name="library").to("cuda"))


@cuda
@torch.no_grad()
def test_takes_the_best_rated_and_never_twice():
    agent, key, env, judge, mem = setting()
    art, tr, s = E.research_episode(agent, env, BUD, key, policy=E.Script("probe", "observe", "retrieve", "probe", begin="retrieve"), memory=mem)
    a, b = tr[0].recalled, tr[3].recalled
    assert (a.said.topk(8, largest=False).indices == a.entry).all()
    left = b.said.scatter(1, a.entry, float("inf"))
    assert (left.topk(4, largest=False).indices == b.entry).all()
    assert (s.had.sum(1) == 12).all() and (s.at.sort(1).values.diff(dim=1) > 0).all()
    for i in range(6):                                                                       # the hypotheses are the entries that the state says
        assert [s.graphs.text(i * 8 + k) for k in range(8)] == [mem.graphs.text(int(s.at[i, k])) for k in range(8)]
    kept = torch.ones(6, 8, dtype=torch.bool, device="cuda").scatter(1, b.place, False)
    loss = tr[1].trial.held                                                                  # with equal belief the four worst of the first trial give way
    if bool((tr[3].out.belief.std(1) < 1e-6).all()):
        assert (loss.masked_fill(~kept, -9).amax(1) <= loss.masked_fill(kept, 9).amin(1) + 1e-5).all()
    assert all(float(v.abs().max()) == 0 for v in s.made.values())


@cuda
@torch.no_grad()
def test_is_paid_and_forbidden_when_too_dear():
    agent, key, env, judge, mem = setting()
    _, tr, s = E.research_episode(agent, env, BUD, key, policy=E.Script("probe", "retrieve", begin="retrieve"), memory=mem)
    more = tr[2].work - tr[1].work
    n = torch.full((6,), 8, device="cuda")
    assert torch.allclose(more, (agent.flops(n) + mem.flops(agent, n)) / E.M, rtol=1e-4)
    poor = E.Budget(work=(tr[1].work + 0.5 * more).tolist() and torch.as_tensor(tr[1].work + 0.5 * more), labels=64, rounds=8, how="solve")
    _, t2, s2 = E.research_episode(agent, env, poor, key, policy=E.Script("probe", "retrieve", begin="retrieve"), memory=mem)
    assert not bool(t2[-1].open[:, E.A["retrieve"]].any()) and int(s2.had.sum()) == 6 * 8


@cuda
@torch.no_grad()
def test_ratings_of_another_change_only_what_is_taken():
    agent, key, env, judge, mem = setting()
    go = lambda f=None: E.research_episode(agent, env, BUD, key, E.Intervention(recall=f), policy=E.Script("probe", begin="retrieve"), memory=mem)
    (_, a, s), (_, b, t), (_, c, u) = go(), go(lambda s, x: x), go(lambda s, x: x.roll(1, 0))
    assert (s.at == t.at).all() and torch.equal(s.Z, t.Z)
    assert torch.equal(a[0].out.h, c[0].out.h) and (u.at == s.at.roll(1, 0)).all() and not (u.at == s.at).all()
    assert (a[0].out.recall == c[0].out.recall).all()


@cuda
@torch.no_grad()
def test_own_pools_and_deployment_from_the_artifact():
    agent, key, env, judge, mem = setting()
    pool = E.Memory(G.randomly(KE.keys("pools", 6 * 20), name="library").to("cuda"), B=6)
    _, tr, s = E.research_episode(agent, env, BUD, key, policy=E.Script("probe", "retrieve", "probe", begin="retrieve"), memory=pool, candidates=pool.graphs, questions=judge.X)
    assert tr[-1].out.cards.shape == (6, 20, 2) and tr[-1].out.recall.shape == (6, 20)
    assert torch.allclose(tr[-1].out.cards[..., 0], tr[-1].out.recall, atol=2e-2)            # the same question asked twice
    for i in range(6):
        assert s.graphs.text(i * 8 + 3) == pool.graphs.text(i * 20 + int(s.at[i, 3]))
    a = E.together(agent, s, tr[-1].out.belief)
    d = E.deploy_together(a, env, BUD, key, judge)
    assert torch.isfinite(d.loss).all() and (d.work > s.work).all()
