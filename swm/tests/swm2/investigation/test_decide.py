"""The delayed-value problem must be solvable from what the policy sees, and no more than that."""
import itertools

import numpy as np
import torch

from swm2.investigation import decide as D


def histories(clue=True, B=64):
    """Every sequence of three named actions on the same twins: (names, environment)."""
    for seq in itertools.product(range(6), repeat=3):
        e = D.Twins(np.random.default_rng(3), B, clue)
        for k in seq:
            e.step((e.perm == k).argmax(1))
        yield seq, e


def test_the_view_tells_a_valid_reading_from_an_invalid_one():
    """Histories that look the same must be worth the same to a perfect reader (independent check found this broken: no order of events)."""
    seen = {}
    for seq, e in histories():
        tok, x = e.view()[0], e.exact()
        for i in range(e.B):
            k = np.sort(tok[i].view(f"V{tok.shape[2] * 4}").ravel()).tobytes()                 # as a set of tokens: the network has no other notion of order
            seen.setdefault(k, set()).add(round(float(x[i]), 6))
    assert all(len(v) == 1 for v in seen.values())


def test_twins_differ_in_the_sign_only_and_nothing_hidden_shows():
    e = D.Twins(np.random.default_rng(0), 64)
    t, m, a, am = e.view()
    h = 32
    assert np.array_equal(a[:h], a[h:]) and np.array_equal(am[:h], am[h:]) and not np.array_equal(t[:h], t[h:])
    t[:, 0, 15:17] = 0
    assert np.array_equal(t[:h], t[h:])
    f = D.Twins(np.random.default_rng(0), 64)
    f.y, f.lens = (f.y + 1) % 4, 1 - f.lens
    assert np.array_equal(e.view()[0], f.view()[0])


def test_branches_are_the_returns_of_single_rollouts_and_leave_the_state_alone():
    torch.manual_seed(0)
    net = D.Policy(D.Twins.FT, D.Twins.FA, d=32, blocks=2, depth=1, slots=2, answers=4)
    e = D.Twins(np.random.default_rng(1), 8)
    before = [x.copy() for x in e.view()]
    R, n = D.branches(net, e, 20)
    assert n == e.view()[3].sum() and all(np.array_equal(a, b) for a, b in zip(before, e.view()))
    for a in range(7):
        c = e.clone(np.arange(8))
        c.step(np.full(8, a))
        D.finish(net, c, 20)
        assert np.allclose(R[:, a], -c.loss(net), atol=1e-5)


def test_a_number_on_the_grid_keeps_its_mean():
    import torch

    from swm2.investigation import decide as D
    g = torch.linspace(-7, 0.5, 31)
    x = torch.tensor([[-6.9, -1.148, 0.0], [-0.09, -0.706, 0.49]])
    w = D.two_hot(x, g)
    assert torch.allclose(w.sum(-1), torch.ones(2, 3)) and torch.allclose((w * g).sum(-1), x, atol=1e-5) and (w > 0).sum(-1).max() <= 2


def test_every_credit_rule_and_critic_trains_and_changes_the_network():
    import torch

    from swm2.investigation import decide as D
    for kw, bins in (({}, 0), ({"credit": "critic"}, 0), ({"credit": "critic"}, 11), ({"follow": "policy"}, 11), ({}, 11)):
        torch.manual_seed(0)
        net = D.Policy(D.Twins.FT, D.Twins.FA, answers=4, d=16, bins=bins, by="critic" if bins and "credit" not in kw else "policy")
        old = [p.clone() for p in net.parameters()]
        D.learn(lambda r, B: D.Twins(r, B, True), net, rounds=3, B=8, seed=0, minutes=1, **kw)
        assert any(not torch.equal(a, b) for a, b in zip(old, net.parameters())) and all(torch.isfinite(p).all() for p in net.parameters())


def test_the_critic_decides_where_it_is_asked_to():
    import torch

    from swm2.investigation import decide as D
    torch.manual_seed(1)
    net = D.Policy(D.Twins.FT, D.Twins.FA, answers=4, d=16, bins=11, by="critic").eval()
    e = D.Twins(np.random.default_rng(3), 50, True)
    q, pi, am = D.ask(net, e)
    _, own, _ = D.ask(net, e, by="policy")
    assert (D.pick(pi, am) == np.where(am, q, -1e9).argmax(1)).all() and not (pi == own).all()
    again = D.Policy(**net.cfg)
    again.load_state_dict(net.state_dict())
    assert (D.ask(again.eval(), e)[1] == pi).all()


def test_range_of_returns_travels_with_the_network():
    import torch
    n = D.Policy(5, 5, d=48, bins=31, by="critic", span=(-1.5, 1.0))
    m = D.Policy(**n.cfg)
    assert torch.equal(m.support(), torch.linspace(-1.5, 1.0, 31)) and "span" not in D.Policy(5, 5, d=48, bins=31).cfg
    x = torch.tensor([[-0.213, 0.4]])
    assert torch.allclose((D.two_hot(x, m.support()) * m.support()).sum(-1), x, atol=1e-6)


def test_products_of_action_and_situation():
    """The two ways of joining have the same number of weights, start as the same kind of learner (no preference), and only the product can tell "this action IF this sign" with linear parts"""
    import torch
    from swm2.investigation import decide as D
    e = D.Twins(np.random.default_rng(0), 40)
    v, n, out = [torch.as_tensor(x) for x in e.view()], [], []
    for how in (True, "sum"):
        torch.manual_seed(0)
        net = D.Policy(D.Twins.FT, D.Twins.FA, d=32, answers=4, bins=31, by="critic", bind=how)
        q, pi, _ = net(*v)
        assert torch.allclose(pi[v[3]], torch.zeros(1))
        n.append(sum(p.numel() for p in net.parameters()))
        c = dict(net.cfg)
        again = D.Policy(c.pop("ftok"), c.pop("fact"), **c)
        again.load_state_dict(net.state_dict())
        torch.nn.init.normal_(net.pi.weight)
        again.pi.weight.data.copy_(net.pi.weight)
        assert torch.allclose(net(*v)[1][v[3]], again(*v)[1][v[3]])                         # stored and built again: the same network
        out.append(net(*v)[1][v[3]])
    assert n[0] == n[1] and not torch.allclose(out[0], out[1])
