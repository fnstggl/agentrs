"""Donor and four recipients that look alike for eight rows."""
import torch

from swm2.v3gpu import keyed as KE, relations as RL


def test_group():
    g = RL.groups(KE.keys("rel test", 200), RL.PRACTICE)
    assert float(g["ok"].float().mean()) > 0.5, float(g["ok"].float().mean())
    g = {k: v[g["ok"]] for k, v in g.items()}
    n, y, k = len(g["k"]), g["y"], g["k"]
    assert (y[:, :, :RL.FIRST] == y[:, :1, :RL.FIRST]).all()                                 # nobody can tell them apart from the first rows
    i = torch.arange(RL.BOUGHT, device="cuda")
    lots = y[:, :, RL.FIRST:RL.BOUGHT].view(n, 4, 2, -1)
    r = torch.arange(n)
    assert (lots[r, :, 1 - g["telling"]] == lots[r, :1, 1 - g["telling"]]).all()             # the placebo says the same to all
    tell = lots[r, :, g["telling"]]
    assert ((tell[:, 0] != tell[:, 1]).float().mean(1) > 0).float().mean() > 0.95 and (tell[:, 1] == tell[:, 3]).all()
    x = g["X"].gather(2, g["column"][:, None, None].expand(-1, g["X"].shape[1], 1))[..., 0] * g["side"][:, None]
    assert (x[:, :RL.FIRST] < 0).all() and (x[:, RL.BOUGHT:RL.BOUGHT + RL.ASKED] < 0).all() and (x[:, RL.BOUGHT + RL.ASKED:] > 0).all()
    assert (y < k[:, None, None]).all()
    rev = y[:, 1, RL.BOUGHT + RL.ASKED:]                                                     # reversed: one name for one name, everywhere outside
    hol = y[:, 0, RL.BOUGHT + RL.ASKED:]
    for b in range(20):
        assert len({(int(a), int(c)) for a, c in zip(hol[b], rev[b])}) <= int(k[b])


def test_bank():
    b = RL.Bank.make("test", 48)
    q = RL.asked(b, torch.zeros(48, dtype=torch.long, device="cuda"))
    l = -b.said.gather(1, q[..., None].expand(-1, -1, 4)).gather(2, b.y[:, 0].long().gather(1, q)[..., None])[..., 0].mean(1)
    even = b.k.float().log()
    assert float(l.mean()) < 0.75 * float(even.mean()), (float(l.mean()), float(even.mean()))
    c = RL.Bank.make("test", 48)
    assert torch.equal(b.y, c.y)
    f = RL.Bank.make("fresh", 48, RL.FRESH)
    assert bool(torch.isfinite(f.said[..., 0]).all())
