"""The packet's player must give what the policy gives on the same groups at home (experiments/swm3/v3/packet.py)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3"))
from swm2.v3gpu import keyed as KE, relations as RL                                           # noqa: E402
import packet as P                                                                            # noqa: E402
from revise import Reviser, live                                                              # noqa: E402

torch.manual_seed(0)
A = Reviser(d=128, blocks=2, depth=2, heads=4).cuda().eval()
for h in (A.stop[2], A.buy[2]):
    torch.nn.init.normal_(h.weight, std=0.05)
RAW = RL.groups(KE.keys("packet test", 60), RL.PRACTICE)
i = RAW["ok"].nonzero()[:20, 0]
RAW = {f: v[i] for f, v in RAW.items()}
HOME = RL.prepared(dict(RAW))
HOME = RL.Bank(**{f: HOME[f] for f in RL.Bank.F})
KIND = torch.arange(20, device="cuda") % 4
r = torch.arange(20, device="cuda")
at = RL.asked(HOME, KIND)
Y = HOME.y[r, KIND].long()
SEAT = P.seat(RAW["X"][:, :P.F], Y[:, :P.F], RAW["X"][:, P.F:RL.BOUGHT].view(20, 2, 24, RL.D), RAW["X"].gather(1, at[..., None].expand(-1, -1, RL.D)), RAW["donor_X"], RAW["donor_y"], RAW["k"], RAW["d"])
REPLIES = Y[:, P.F:RL.BOUGHT].view(20, 2, 24).cpu().numpy()


def test_what_is_read_off_the_inputs():
    assert torch.equal(SEAT.telling, HOME.telling) and torch.equal(SEAT.column, HOME.column) and torch.equal(SEAT.side, HOME.side) and torch.equal(SEAT.keep, HOME.keep)


def test_same_answers_and_purchases():
    for plan in (None, P.plan_of(SEAT, 3, 2)):
        a, n, _, _ = P.run(A, False, SEAT, REPLIES, plan)
        b, m, _, _ = live(A, HOME, KIND, False, plan)
        assert torch.equal(n, m) and (a - b).abs().max() < 0.05 and (a.exp() - b.exp()).abs().max() < 5e-3


def test_same_controls():
    on = RL.bought(HOME, 4, 1)
    a, _ = P.ordinary(SEAT, REPLIES, P.plan_of(SEAT, 4, 1))
    b = RL.controls(HOME, KIND, on)
    for n in a:
        assert (a[n].exp() - b[n].exp()).abs().max() < 1e-3, n


def test_the_seller_counts():
    s = P.Seller(REPLIES)
    name, all_ = torch.zeros(20, dtype=torch.long, device="cuda"), torch.ones(20, dtype=torch.bool, device="cuda")
    for t in range(6):
        _, y, go = s.buy(name, all_)
        assert go.all() and np.array_equal(y.cpu().numpy(), REPLIES[:, 0, 4 * t:4 * t + 4])
    _, y, go = s.buy(name, all_)
    assert not go.any() and (y == RL.C).all() and torch.equal(s.sold[0].cpu(), torch.tensor([6, 0]))


def test_a_locked_rule_lives_as_it_was_counted():
    from revised import paid, table
    from revise import Host
    T = table(HOME)
    for rule in (dict(learner="maps", most=5, skip=True, sure=0.9), dict(learner="local", most=3, skip=False, sure=2.0), dict(learner="mixture", most=6, skip=True, sure=0.99)):
        want, n = paid(rule, T)
        for kind in range(4):
            k = torch.full((20,), kind, device="cuda")
            at = RL.asked(HOME, k)
            y = HOME.y[r, k].long()
            a, lots = P.follow(rule, HOME, k, Host(y[:, :RL.BOUGHT]), at)
            l = -a.gather(2, y.gather(1, at)[..., None])[..., 0].clamp(min=-9.21).mean(1) + RL.PRICE * lots.sum(1)
            assert torch.equal(lots.sum(1).cpu(), n[:, kind]) and (l.cpu() - want[:, kind]).abs().max() < 2e-3
