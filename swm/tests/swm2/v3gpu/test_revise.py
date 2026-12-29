"""What the revising policy may know (experiments/swm3/v3/revise.py)."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3"))
from swm2.v3gpu import relations as RL                                                       # noqa: E402
from revise import Reviser, live                                                              # noqa: E402

torch.manual_seed(0)
A = Reviser(d=128, blocks=2, depth=2, heads=4).cuda().eval()
for h in (A.stop, A.buy, A.core.surprise):                                                   # heads that start at zero would hide a leak
    l = h[2] if hasattr(h, "__len__") else h
    torch.nn.init.normal_(l.weight, std=0.05)
BANK = RL.Bank.make("revise test", 24)
KIND = torch.arange(24, device="cuda") % 4


def other(b, rows):
    """The same groups with other labels in ``rows`` of everybody"""
    c = b.pick(torch.arange(len(b), device="cuda"))
    y = c.y.clone()
    y[:, :, rows] = (y[:, :, rows] + 1) % c.k[:, None, None].to(torch.uint8)
    c.y = y
    return c


def test_unbought_labels_and_questions_are_not_seen():
    plan = torch.zeros(24, 2, dtype=torch.long, device="cuda")                               # two lots of name 0
    a = live(A, BANK, KIND, False, plan)
    never = torch.arange(RL.FIRST + 2 * RL.LOT, RL.BOUGHT, device="cuda")
    b = live(A, other(BANK, never), KIND, False, plan)
    assert torch.equal(a[0], b[0])                                                           # labels that were not bought change nothing
    c = live(A, other(BANK, torch.arange(RL.BOUGHT, RL.BOUGHT + 2 * RL.ASKED, device="cuda")), KIND, False, plan)
    assert torch.equal(a[0], c[0]) and not torch.equal(a[2], c[2])                           # neither do the answers to the questions, except for the judge
    d = live(A, other(BANK, torch.arange(RL.FIRST, RL.FIRST + RL.LOT, device="cuda")), KIND, False, plan)
    assert not torch.equal(a[0], d[0])                                                       # those that were bought do


def test_own_choice_sees_no_more():
    a = live(A, BANK, KIND, False, None, most=3)
    b = live(A, other(BANK, torch.arange(RL.BOUGHT, RL.BOUGHT + 2 * RL.ASKED, device="cuda")), KIND, False, None, most=3)
    assert torch.equal(a[0], b[0]) and torch.equal(a[3], b[3])


def test_the_blind_twin_is_deaf():
    late = torch.arange(RL.FIRST, RL.BOUGHT, device="cuda")
    for plan in (torch.tensor([[0, 1, 1]], device="cuda").expand(24, -1), None):
        a, b = (live(A, g, KIND, True, plan, most=3) for g in (BANK, other(BANK, late)))
        assert torch.equal(a[0], b[0]) and torch.equal(a[3], b[3])
    first = live(A, other(BANK, torch.arange(RL.FIRST, device="cuda")), KIND, True, None, most=3)
    assert not torch.equal(first[0], live(A, BANK, KIND, True, None, most=3)[0])


def test_no_purchase_no_crossing():
    none = torch.zeros(24, 0, dtype=torch.long, device="cuda")
    s = torch.tensor([1, 2, 0, 0], device="cuda")[KIND]
    assert torch.equal(live(A, BANK, KIND, False, none)[0], live(A, BANK, KIND, False, none, s)[0])
    g, on = BANK, RL.bought(BANK, 0, 0)
    c = BANK.pick(torch.arange(24, device="cuda"))
    y = c.y.clone()
    y[torch.arange(24), KIND, :RL.BOUGHT] = BANK.y[torch.arange(24), s, :RL.BOUGHT]
    c.y = y
    for n, a in RL.controls(g, KIND, on).items():
        assert n == "told" or torch.equal(a, RL.controls(c, KIND, on)[n]), n
