"""F149 (R000099): two programs of equal score that foretell different things on a row nobody has bought must both stay, through best, found and more; equal functions in two writings count once. Needs a card (little memory)."""
import pytest
import torch

from swm2.v3gpu import formulae as FM

card = pytest.mark.skipif(not torch.cuda.is_available(), reason="no card")


def witness(n=8):
    """Columns 0 and 1 with the same ranks on the n bought rows, turned against each other on all others"""
    g = torch.Generator("cuda").manual_seed(3)
    X = 1 + 4 * torch.rand(1, 128, FM.MOST, device="cuda", generator=g)
    X[0, :n, 1] = X[0, :n, 0]
    X[0, n:, 1] = 6 - X[0, n:, 0]
    y = (X[:, :n, 0] > 3).long()
    return X, y


@card
def test_equal_scores_different_forecasts_stay():
    X, y = witness()
    n, x0, x1, times, one = 8, FM.X0, FM.X0 + 1, FM.B0 + list(FM.BINARY).index("mul"), FM.C0
    start = torch.zeros(1, 4, 23, dtype=torch.long, device="cuda")
    start[0, 0, 0], start[0, 1, 0] = x0, x1
    start[0, 2, :3] = torch.tensor([x0, FM.X0 + 2, times], device="cuda")                    # x0 x2 and x2 x0 are one function
    start[0, 3, :3] = torch.tensor([FM.X0 + 2, x0, times], device="cuda")
    S = FM.Search(X[:, :n], y, 2, torch.tensor([5], device="cuda"), 1, islands=2, wide=32, start=start, probe=X[:, -64:])

    def there(p, s):
        p = [tuple(q[q > 0].tolist()) for q in p[0][s[0] > -1e8]]
        assert (x0,) in p and (x1,) in p
        assert ((x0, FM.X0 + 2, times) in p) + ((FM.X0 + 2, x0, times) in p) <= 1
        return p
    p, s = S.best(S.p, S.s, 32)
    there(p, s)
    v = {tuple(q[q > 0].tolist()): float(e) for q, e in zip(p[0], s[0])}
    assert abs(v[(x0,)] - v[(x1,)]) < 1e-5
    there(*S.found(32))
    S.more(X[:, :n], y)
    there(*S.found(32))
    P, l = S.answer(X[:, n:n + 40], others=X[:, n:], apart=True)
    q = S.found(64)[0][0]
    a, b = ([i for i in range(64) if tuple(q[i][q[i] > 0].tolist()) == (c,)][0] for c in (x0, x1))
    assert float((P[0, a] - P[0, b]).abs().max()) > .5                                       # their disagreement can be bought


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    test_equal_scores_different_forecasts_stay()
    print("twin programs stay apart")
