"""F152 (R000100): the codes kept while the classes of one problem set are read must never serve another set, even when a tensor comes back under the same identity. Needs a card."""
import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../experiments/swm3/v3"))


def problems(seed, I, B=4):
    g = torch.Generator("cuda").manual_seed(seed)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    c = torch.log_softmax(2 * r(B, 48 + 6, I.C, I.BINS), 2)
    return SimpleNamespace(x=r(B, 48, 2), curves=c[:, :48], y=torch.randint(0, 3, (B, 48), device="cuda", generator=g), z=r(B, 6, 2), asked=c[:, 48:], asked_y=torch.zeros(B, 6, dtype=torch.long, device="cuda"), k=torch.full((B,), 3, device="cuda"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no card")
@torch.no_grad()
def test_one_identity_two_contents():
    import kinds1 as K
    from swm2.v3gpu import inventor as I, maker as MK
    torch.manual_seed(0)
    a, b = problems(1, I), problems(2, I)
    M = MK.Maker(z=8, wide=96, layers=3, rest=32).cuda()
    f = K.codes(M)
    alone = K.said(K.codes(M), b)
    first = K.said(f, a)
    same = a.x
    same.copy_(b.x)                                                                          # the same tensor, the same identity, other contents
    b.x = same
    again = K.said(f, b)
    assert abs(again - alone).max() == 0 and abs(first - alone).max() > .01


if __name__ == "__main__":
    test_one_identity_two_contents()
    print("a returning identity serves nothing stale")
