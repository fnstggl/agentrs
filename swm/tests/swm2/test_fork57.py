"""F153 (R000101): nothing said, updated or chosen before the lock may depend on a label nobody has paid for. All unpaid labels are turned over: forecasts, foretold worth, rows, and programs held stay the same to the bit. A meter that shuffles the
whole pool (my old deaf control) is seen by the same test. Needs a card."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../experiments/swm3/v3"))


def path(some, F57, meter=None):
    old, seen = F57.Meter, []

    def keep(Y):
        seen.append((meter or old)(Y))
        return seen[-1]
    F57.Meter = keep
    try:
        R = F57.group(some, 5, (8, 24, 32), None, .1, .5, .002, arms=("ordinary search",), islands=2, wide=128)
    finally:
        F57.Meter = old
    return [R[p["name"], 24, "common state"] for p in some], seen[-1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no card")
def test_unpaid_labels_change_nothing():
    import fork57 as F57
    import physics as PH
    P = [p for p in (PH.problem(z, 5) for z in PH.NAMES) if p["k"] == 3][:2]

    class Shuffled(F57.Meter):
        def __init__(self, Y):
            super().__init__(Y)
            self._Y = Y.gather(1, torch.rand(Y.shape, device="cuda", generator=torch.Generator("cuda").manual_seed(12)).argsort(1))
    same = lambda A, B: all(torch.equal(a[q], b[q]) for a, b in zip(A, B) for q in ("rows", "said", "worth", "held", "more"))
    for meter, honest in ((None, True), (Shuffled, False)):
        A, m = path(P, F57, meter)
        paid = [torch.zeros(512, dtype=torch.bool, device="cuda").scatter(0, a["rows"].cuda(), True) for a in A]
        other = [dict(p, y=torch.where(o, p["y"], (p["y"] + 1) % 3)) for p, o in zip(P, paid)]
        assert same(A, path(other, F57, meter)[0]) == honest
    with pytest.raises(PermissionError):
        F57.Meter(torch.zeros(1, 9, dtype=torch.long, device="cuda")).paid(torch.tensor([[3]], device="cuda"))


if __name__ == "__main__":
    test_unpaid_labels_change_nothing()
    print("unpaid labels change nothing; the shuffled pool is caught")
