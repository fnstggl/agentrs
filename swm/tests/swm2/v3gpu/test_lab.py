"""The research loop where trainings are scarce: every problem spends its own purse, what cannot be paid never counts, proposers see no private number."""
import pytest
import torch

from swm2.v3gpu import graph as G, keyed as KE, lab as LAB, teach as T, worlds as W

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the card")


def world(B=4, n=256):
    key, w, env, _ = T.problems("lab test", B, W.TRAIN, most=n)
    return key, w, env, W.Judge(w, 64), G.randomly(KE.sub(key, 8), name="first")


def test_every_problem_spends_its_own_purse_and_unpaid_graphs_never_count():
    key, w, env, J, first = world()
    plan = LAB.Plan(updates=10, batch=32, final=10, top=2, purse=150.0)
    N = LAB.run(env, 256, key, plan, first, LAB.evolution(), kids=8, rounds=12, J=J)
    used = N.spent - N.start
    assert bool((used <= plan.purse).all()) and bool((used > 0).all())
    off = N.held == LAB.NEVER
    assert bool((N.loss[off] == -LAB.NEVER).all()) and bool(torch.isfinite(N.held).all())
    paid = (~off).sum(1)
    assert int(paid.min()) >= 8 and int(paid.max()) > int(paid.min())                        # cheap graphs buy more trials
    assert not bool(off.gather(1, N.held.topk(2, 1).indices).any())
    d = LAB.deploy(N, J)
    assert torch.isfinite(d.mix).all() and d.each.shape == (4, 2)


def test_a_problem_does_not_depend_on_its_neighbours_and_no_proposer_needs_the_judge():
    key, w, env, J, first = world()
    plan = LAB.Plan(updates=10, batch=32, purse=200.0)
    a = LAB.run(env, 256, key, plan, first, LAB.evolution(), kids=8, rounds=2, J=J)
    i = torch.tensor([2], device="cuda")
    b = LAB.run(env.pick(i), 256, key[i], plan, first.pick(torch.arange(16, 24, device="cuda")), LAB.evolution(), kids=8, rounds=2)
    assert torch.allclose(a.held[2], b.held[0], atol=2e-2)
    assert [a.graphs.text(int(x)) for x in a.at(torch.arange(a.N, device="cuda").expand(4, -1))[2]] == [b.graphs.text(int(x)) for x in b.at(torch.arange(b.N, device="cuda")[None])[0]]


def test_screened_children_are_charged_for_their_solves():
    key, w, env, J, first = world()
    plan = LAB.Plan(updates=10, batch=32, purse=1e9)
    N = LAB.run(env, 256, key, plan, first, LAB.evolution(), kids=8, rounds=1)
    S = LAB.run(env, 256, key, plan, first, LAB.screened(times=4, rows=64), kids=8, rounds=1)
    assert bool((S.spent - S.start > N.spent - N.start).all()) and S.N == N.N == 16


def agent_and_notes(kids=8):
    from swm2.v3gpu import workspace as WS
    torch.manual_seed(0)
    a = WS.Investigator(d=64, blocks=2, heads=1, dr=32, cards=True, notes=True, edit=True).cuda()
    torch.nn.init.normal_(a.gain[2].weight)
    key, w, env, J, first = world()
    plan = LAB.Plan(updates=10, batch=32, purse=1e9)
    return a, key, env, J, first, plan


def test_the_investigator_proposes_pays_for_thinking_and_forecasts_before_it_sees():
    a, key, env, J, first, plan = agent_and_notes()
    run = lambda **k: LAB.run(env, 256, key, plan, first, LAB.scouted(a, times=4, n=32, **k), kids=8, rounds=2, J=J, notes=LAB.Notes(env, 256, key, plan, read=32))
    N = run()
    assert N.N == 24 and [x[0] for x in N.said_before] == [1, 2] and [x[1] for x in N.said_before] == [8, 16] and N.said_before[0][2].shape == (4, 8, 2)
    bare = LAB.run(env, 256, key, plan, first, LAB.evolution(), kids=8, rounds=0, J=J)
    assert bool((N.spent > bare.spent).all())
    # private losses do not reach it: the same proposals without a judge
    J_ = J
    M = LAB.run(env, 256, key, plan, first, LAB.scouted(a, times=4, n=32), kids=8, rounds=2, J=None, notes=LAB.Notes(env, 256, key, plan, read=32))
    assert torch.equal(N.graphs.op, M.graphs.op) and torch.equal(N.parent, M.parent)
    # its own children, forecast or not, are paid for too
    for k in (dict(own=True), dict(own=True, rate=False)):
        O = run(**k)
        assert O.N == 24 and not O.graphs.wrong().any() and bool((O.spent > bare.spent).all()) and bool((O.parent[:, 8:] >= 0).all()) and bool((O.parent[:, 8:16] < 8).all())
    # what it is told matters, and an outcome of the future does not reach the past
    swap = lambda x: {**x, "notes": type(x["notes"])(**{**vars(x["notes"]), "said": x["notes"].said.flip(1)})}
    Q = run(tell=swap)
    assert not torch.equal(N.said_before[0][2], Q.said_before[0][2])


def test_what_is_hidden_changes_nothing():
    a, key, env, J, first, plan = agent_and_notes()
    N = LAB.run(env, 256, key, plan, first, LAB.evolution(), kids=8, rounds=1, notes=LAB.Notes(env, 256, key, plan, read=32))
    x, back, _ = LAB.shown(N, a, 32)
    g, p, c = LAB.children(N, key, 6)
    from types import SimpleNamespace
    kids = SimpleNamespace(whole=a.writer.encode(g)[1].view(4, 6, -1), parent=back.gather(1, p), cut=c, flops=G.Plan(g, torch.arange(4, device="cuda").repeat_interleave(6), 4).flops.view(4, 6))
    say = lambda x, **h: a.study(x["X"], x["y"], x["k"], x["notes"], kids, **h)
    other = {**x, "X": x["X"].flip(1), "y": x["y"].flip(1), "notes": SimpleNamespace(**{**vars(x["notes"]), "said": x["notes"].said.flip(2)})}
    assert torch.allclose(say(x), say(other), atol=1e-3)                                     # the order of the rows says nothing
    wrong = {**x, "notes": SimpleNamespace(**{**vars(x["notes"]), "said": x["notes"].said.flip(1)})}
    assert not torch.allclose(say(x), say(wrong), atol=1e-3) and torch.allclose(say(x, errors=False), say(wrong, errors=False), atol=1e-4)
    held = {**wrong, "X": x["X"] * 2, "notes": SimpleNamespace(**{**vars(wrong["notes"]), "held": x["notes"].held.flip(1)})}
    assert torch.allclose(say(x, rows=False, heard=False), say(held, rows=False, heard=False), atol=1e-4)


def test_a_new_editor_is_chance_and_a_tilted_one_knows_its_probabilities():
    from types import SimpleNamespace
    from swm2.v3gpu import workspace as WS
    torch.manual_seed(0)
    a = WS.Investigator(d=64, blocks=2, heads=1, dr=32, cards=True, notes=True, edit=True).cuda()
    B, n, m = 4, 16, 64
    key = KE.keys("editor", B)
    g = G.randomly(KE.sub(key, n), name="base")
    notes = SimpleNamespace(held=torch.randn(B, n, device="cuda"), on=torch.ones(B, n, dtype=torch.bool, device="cuda"))
    Z, N = torch.randn(B, a.S, 64, device="cuda"), torch.randn(B, n, 64, device="cuda")
    x = WS.propose(a, Z, N, g, notes, key, m)
    assert not x.graphs.wrong().any() and float(x.kl.detach().abs().max()) < 1e-3
    # with zero tilt every word is the word of chance
    k, j = KE.sub(key, m), x.parent.flatten() + torch.arange(B, device="cuda").repeat_interleave(m) * n
    assert set(x.kind.flatten().tolist()) == set(range(len(G.EDITS)))
    for p in a.editor.parameters():
        torch.nn.init.normal_(p, std=0.3)
    y = WS.propose(a, Z, N, g, notes, key, m)
    assert not y.graphs.wrong().any() and bool((y.kl > 0).all()) and float(y.kl.detach().mean()) > 0.5
    y.logp.mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in a.editor.parameters())
    # score-function identity: the mean gradient of the log probability of own words is zero, so a reward that is the same for all teaches nothing
    gr = sum(torch.autograd.grad(WS.propose(a, Z, N, g, notes, KE.mix(key + i), 256).logp.mean(), a.editor.kind.bias)[0] for i in range(8)) / 8
    assert float(gr.abs().max()) < 0.05


def test_the_shared_entry_is_the_same_loop_and_exports_sentences_only():
    from swm2.v3gpu import episode as EP
    key, w, env, _ = T.problems("door", 3, W.TRAIN, most=256)
    J, plan = W.Judge(w, 64), LAB.Plan(updates=12, batch=32, final=12, top=2, purse=1e9)
    first = G.randomly(KE.sub(key, 8), name="first")
    a = LAB.run(env, 256, key, plan, first, LAB.evolution(), kids=8, rounds=2, J=J)
    art, trace, b = EP.research_episode(None, env, plan, key, policy=LAB.evolution(), memory=first, kids=8, rounds=2, J=J)
    assert torch.equal(a.held, b.held) and torch.equal(a.loss, b.loss) and torch.equal(a.spent, b.spent)
    assert all(isinstance(t, str) for t in art.texts) and not any(torch.is_tensor(v) and v.is_floating_point() for k, v in vars(art).items() if k not in ("work", "left"))
    x, y = LAB.deploy(a, J), LAB.fresh(art, env, 256, plan, key, J)
    assert torch.equal(x.mix, y.mix) and torch.equal(x.one, y.one)
    assert [t["round"] for t in trace] == [0, 1, 2] and torch.allclose(sum(t["tried"] for t in trace) + sum(t["decided"] for t in trace[1:]), b.spent.cpu(), rtol=1e-4)
    j = trace[2]["at"].cuda()
    assert torch.equal(b.graphs.pick(j[1]).op, b.pick(torch.arange(16, 24, device="cuda").expand(3, -1)).op[8:16])

    def peeks(notes, t, key, m):
        return notes.loss.sum()
    with pytest.raises(AttributeError):                                                      # the judge's numbers are out of reach
        EP.research_episode(None, env, plan, key, policy=peeks, memory=first, kids=8, rounds=1, J=J)


def test_a_memory_is_chosen_greedily_and_a_whole_purse_pays_for_it():
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../experiments/swm3/v3"))
    import memory as ME
    h = torch.tensor([[0., -1., -9., -2.], [-1., 0., -9., -2.], [-1., -1., 0., -2.]])
    on = torch.ones(4, dtype=torch.bool)
    assert sorted(ME.choose(h, on, 3)) == [0, 1, 2] and 1 not in ME.choose(h, torch.tensor([True, False, True, True]), 3)
    key, w, env, _ = T.problems("purse", 3, W.TRAIN, most=256)
    first = G.randomly(KE.sub(key, 8), name="first")
    a = LAB.run(env, 256, key, LAB.Plan(updates=12, batch=32, purse=1e9), first, LAB.evolution(), kids=8, rounds=2)
    cap = float(a.spent.max()) * 1.0001
    b = LAB.run(env, 256, key, LAB.Plan(updates=12, batch=32, purse=cap, whole=True), first, LAB.evolution(), kids=8)
    c = LAB.run(env, 256, key, LAB.Plan(updates=12, batch=32, purse=cap), first, LAB.evolution(), kids=8)
    assert bool((b.spent <= cap).all()) and float(c.spent.max()) > cap


def test_again_never_writes_a_graph_and_averages_all_trainings():
    key, w, env, _ = T.problems("again test", 2, W.TRAIN, most=256)
    first = G.randomly(KE.sub(key, 6), name="pool")
    plan = LAB.Plan(updates=5, batch=32, purse=1e9)
    N = LAB.run(env, 256, key, plan, first, LAB.again(), kids=4, rounds=3)
    assert N.held.shape == (2, 18) and bool((N.parent[:, 6:] < 6).all()) and bool((N.parent[:, 6:] >= 0).all())
    j = torch.arange(6, 18, device="cuda").expand(2, -1)
    same = lambda a: [G.canon(a.text(i)) for i in range(len(a))]
    assert same(N.pick(j)) == same(N.pick(N.parent.gather(1, j)))
    m, c = LAB.averaged(N, 6)
    assert bool((c.sum(1) == 18).all())
    b, s = 1, int(c[1].argmax())
    mine = [float(N.held[b, i]) for i in range(18) if i == s or int(N.parent[b, i]) == s]
    assert len(mine) == int(c[b, s]) and abs((sum(mine) + float(N.held[b, :6].median())) / (len(mine) + 1) - float(m[b, s])) < 1e-4
    e = LAB.export(N, j=torch.zeros(2, 4, dtype=torch.long, device="cuda"))
    J = W.Judge(w, 128)
    each = LAB.fresh(e, env, 256, plan, key, J).each
    assert e.texts[0] == e.texts[3] and float((each[:, 0] - each[:, 1]).abs().min()) > 0          # the same sentence, other weights
