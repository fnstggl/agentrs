"""The nameless bank on the live path (R000051/F98)"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3"))
from swm2.v3gpu import bank as BK, episode as E                                              # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the card")


@pytest.fixture(scope="module")
def world():
    import banked as B
    g, R, C, y, kind = B.invent(5, 6, exact=True)
    return B, g, R, C, y, kind, torch.arange(len(R), device="cuda")


def test_the_told_answer_is_the_law(world):
    """The world is what the names say: the told change under the donor's own readout foretells the answers outside, the donor's nodes do not"""
    B, g, R, C, y, kind, i = world
    b = B.bench(g, R, i, tables="true")
    b.sold += 6
    told = BK.Grafted(b.tables, b.slots, g["true_nodes"], g["true_change"])
    m, far = kind == 1, b.outside(b.asked)
    L = [BK.deploy(a, b, y, donor=True) for a in (told, told.swapped(torch.zeros_like(told.change)))]
    out, inn = [(v * far).sum(1)[m] / far.sum(1)[m] for v in L], (L[0] * ~far).sum(1)[m] / (~far).sum(1)[m]
    assert out[0].mean() < inn.mean() + 0.1 and out[1].mean() > out[0].mean() + 0.5, (inn, out)
    w = B.bench(g, R, i)                                                                     # exact words: order and sign told rightly give the same quantities up to a common sign
    q = BK.quantities(w.tables, w.slots, g["told_nodes"], g["told_change"], w.asked, far)
    p = BK.quantities(b.tables, b.slots, g["true_nodes"], g["true_change"], b.asked, far)
    s = torch.sign((q * p).sum(1, keepdim=True))
    assert (q * s - p).abs().max() < 1e-3


def test_exact_words_are_found(world):
    B, g, R, C, y, kind, i = world
    b = B.bench(g, R, i)
    art, tr, s = E.research_episode(None, b, None, None, None, policy=BK.Rule(1., 6, fixed=True))
    W, r = g["what"], torch.arange(len(i), device="cuda")
    assert torch.stack([W[r, s.nodes[:, q] // 2] == g["ops"][:, q] for q in (0, 1)]).float().mean() > 0.9
    c = (art.change - 1).clamp(0, 95)
    right = (art.change > 0) & (art.change < 97) & (c // 48 == g["node"]) & (W[r, c % 48 // 4] == g["new"])
    assert right[kind == 1].float().mean() > 0.6 and (art.change[kind == 0] == 0).float().mean() > 0.6
    assert (b.sold == 6).all()


def test_no_label_before_it_is_bought_and_swap_restore(world):
    B, g, R, C, y, kind, i = world
    a, b = B.bench(g, R, i), B.bench(g, (R + 1) % g["k"].cpu().numpy()[:, None, None], i)
    rule = BK.Rule(1., 6, fixed=True)
    (x, t, _), (z, u, _) = BK.episode(rule, a), BK.episode(rule, b)
    assert torch.equal(t[0].forecast, u[0].forecast) and not torch.equal(t[1].forecast, u[1].forecast)
    one = E.deploy(x, a, None, None, None, donor=True)
    zero = torch.zeros_like(x.change)
    assert torch.equal(E.deploy(x.swapped(zero).swapped(x.change), a, None, None, None, donor=True), one)
    j = x.change > 0
    assert (E.deploy(x.swapped(zero), a, None, None, None, donor=True) - one).abs().flatten(1).amax(1)[j].min() > 1e-2


def test_crossed_answers_touch_only_the_belief(world):
    B, g, R, C, y, kind, i = world
    rule = BK.Rule(1., 6, fixed=True)
    own, x = B.bench(g, R, i), B.bench(g, R, i, C)
    s, z = BK.episode(rule, own)[2], BK.episode(rule, x)[2]
    assert torch.equal(own.bought()[1], x.bought()[1]) and not torch.equal(s.belief, z.belief)


def test_the_packet_player_swaps_like_the_twin_test():
    """banked.answered (packet V6) and twins.judged are two programs for the same swap (R000052/F99): same losses on the same twins, and the swap moves something"""
    import banked as B
    import twins as TW
    g, R, y = TW.invent(77, 6)
    rule, blind = dict(keep=.4, prior=.2, trust=1., gain=.02), lambda t, n: TW.seen(BK.units(t), n)[..., 0]
    A, notes = TW.judged(g, R, y, rule, blind)
    one = torch.arange(len(R), device="cuda")
    P, N, note, kept = B.answered(g, R, R, rule, one ^ 1, blind, 4)
    far = B.bench(g, R, one).outside(g["asked"]).float().cpu()
    l = lambda n: ((-P[n].float().clamp(min=-9.2103).gather(2, y.cpu()[..., None])[..., 0]) * far).sum(1) / far.sum(1)
    for mine, his in (("choice", "own"), ("swapped identity", "swapped"), ("trained blind selector", "blind"), ("donor's nodes", "keep")):
        assert (l("fresh: " + mine) - A[his + ", fresh"][:, 0]).abs().max() < 2e-2, mine
    assert notes[:, 0].mean() > 0.4 and (l("fresh: swapped identity") - l("fresh: choice")).abs().max() > 0.05
    H = B.answered(g | dict(tables=g["sharper"]), R, R, rule, one ^ 1, blind, 4, kept)[0]
    assert (H["fresh: held choice"].float().clamp(min=-9.2103).gather(2, y.cpu()[..., None])[..., 0].neg() * far).sum(1).div(far.sum(1)).sub(A["own, sharper, fresh"][:, 0]).abs().max() < 2e-2
