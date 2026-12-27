"""Linear fits of written update functions, on the real engine with real practice problems, in double precision."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import inside as I  # noqa: E402
from test_parts import researcher, run  # noqa: E402

from swm2.fleet import engine as F  # noqa: E402


def test_a_linear_function_is_reproduced_exactly_and_its_formula_found(monkeypatch):
    """A function that is linear by construction: fits per step and tensor, and the single fit, must give the same training as the function itself."""
    c, P = researcher()
    w, coef = c.bind(P), torch.tensor([0.3, -0.2, 0.0, 0.01, 0.05, 0.002], dtype=torch.float64)

    def linear(x, size, spread, g, mh, vh, a, P, scale, s):
        return I.seen(g, mh, vh, a, P, scale, s) @ coef, s
    whole = run(w)
    monkeypatch.setattr(F, "apply_written", linear)
    true = run(w)
    with I.Linear(2) as L:
        assert torch.equal(run(w), true)                                                     # writing down changes nothing
    fine, S = [I.solve(S, 1e-12) for S in L.sums], torch.stack([S.sum(1) for S in L.sums]).sum(0)
    one = I.solve(S, 1e-12)
    assert torch.allclose(one[:, [0, 1, 3, 4, 5]], coef[[0, 1, 3, 4, 5]].expand(2, -1), atol=1e-6) and I.explained(S, one) > 1 - 1e-9
    for f in (fine, one):
        with I.Linear(2, f):
            assert torch.allclose(run(w), true, atol=1e-6)
    assert not torch.allclose(true, whole, atol=1e-6) and F.apply_written is linear


def test_the_fit_of_a_real_function_is_not_exact_and_cutting_an_input_removes_only_it():
    c, P = researcher(noise=0.3)
    w = c.bind(P)
    with I.Linear(2) as L:
        a = run(w)
    fine = [I.solve(S) for S in L.sums]
    with I.Linear(2, fine):
        b = run(w)
    assert not torch.allclose(a, b, atol=1e-9)
    e = [float(I.explained(S, f)) for S, f in zip(L.sums, fine)]
    assert all(0 < x < 1 for x in e)
    assert torch.equal(run(I.cut(w, [])), a) and not torch.equal(run(I.cut(w, [I.D + h * F.SEES + 1 for h in range(F.HID)])), a)


def test_the_reading():
    import numpy as np
    r, g = lambda v: (v + 1e-4 * np.random.default_rng(int(v * 1e4)).normal(size=(8, 384))).tolist(), {k: 0.82 for k in I.ARMS}
    out = I.read({k: r(v) for k, v in dict(g, **{"no function": 0.85, "linear": 0.823, "one linear": 0.845}).items()})
    assert out["linear"]["reading"] == "keeps more than half" and out["one linear"]["reading"] == "keeps less than half" and abs(out["no function"]["costs"][0] - 0.03) < 1e-3


def test_a_readout_can_live_on_a_nonlinear_memory_and_the_replacement_without_memory_cannot(monkeypatch):
    """R000018/F55: a function writes something nonlinear into its memory and puts out what it finds there one step later. The linear readout is exact; without memory the signal is gone, the
    written function is not called at all, and what it would have done makes no difference."""
    c, P = researcher()
    w = c.bind(P)

    def hidden(x, size, spread, g, mh, vh, a, P, scale, s):
        return 0.5 * s, torch.tanh(3 * g / torch.sqrt(vh)) ** 2 * torch.sign(mh)
    monkeypatch.setattr(F, "apply_written", hidden)
    true = run(w)
    with I.Linear(2) as L:
        run(w)
    said = [i for i, S in enumerate(L.sums) if S[..., 6, 6].sum() > 0]                       # before the first step the memory is empty and nothing is put out
    total = lambda f: sum(float(I.explained(L.sums[i], f[i]) * L.sums[i][..., 6, 6].sum()) for i in said) / sum(float(L.sums[i][..., 6, 6].sum()) for i in said)
    whole, bare = [I.solve(S, 1e-12) for S in L.sums], [I.solve(S, 1e-12, without=(2,)) for S in L.sums]
    with I.Linear(2, whole):
        assert torch.allclose(run(w), true, atol=1e-6)
    assert total(whole) > 1 - 1e-6 and total(bare) < 0.9 and all((k[..., 2] == 0).all() for k in bare)
    with I.Linear(2, bare, stateless=True):
        lost = run(w)
    assert not torch.allclose(lost, true, atol=1e-5)

    def poison(*a):
        raise AssertionError("the written function was called")
    monkeypatch.setattr(F, "apply_written", poison)
    with I.Linear(2, bare, stateless=True):
        assert torch.equal(run(w), lost)


def test_leaving_an_input_out_is_the_fit_without_it():
    S = torch.randn(40, 7, dtype=torch.float64)
    S = (S.T @ S)[None]
    k = [0, 1, 3, 4, 5]
    assert torch.allclose(I.solve(S, 0.0, without=(2,))[0, k], torch.linalg.solve(S[0][k][:, k], S[0][k, 6])) and I.explained(S, I.solve(S, 0.0)) > I.explained(S, I.solve(S, 0.0, without=(2,)))

