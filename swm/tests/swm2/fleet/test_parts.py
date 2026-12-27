"""Switching off parts of a written update function (R000016/F48), on the real engine with real practice problems."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import parts as A  # noqa: E402

from swm2.fleet import engine as F  # noqa: E402
from swm2.fleet import pool as PO  # noqa: E402

def researcher(R=2, noise=0.05):
    c = F.Controller(8, device="cpu", dtype=torch.float64, write=True)
    P = c.fresh(*range(R))
    return c, P + noise * torch.randn(P.shape, generator=torch.Generator().manual_seed(1), dtype=P.dtype)


def run(who, R=2):
    t = F.Targets(PO.Pool("practice", "cpu", torch.float64), [("parts", r) for r in range(R)], ("parts", 0), 2, "short", 0.25)
    with torch.no_grad():
        return F.research(who, t, 0, graph=False)


def test_without_its_function_it_is_the_twelve_numbers_it_writes():
    c, P = researcher()
    w = c.bind(P)

    class Twelve:
        early = w.early

        def __call__(self, x, h=None):
            z, h = w(x, h)
            return z[..., :A.D], h
    a, b, whole = run(A.without(w, "no function")), run(Twelve()), run(w)
    assert torch.allclose(a, b, atol=1e-12) and not torch.allclose(a, whole, atol=1e-6)


def test_a_memory_that_is_off_cannot_matter():
    c, P = researcher()
    w = c.bind(P)
    a = run(A.without(w, "no memory"))
    assert not torch.allclose(a, run(w), atol=1e-7)

    def deaf(x, h=None):                                                                     # and the function no longer listens to it: nothing changes
        z, h = A.without(w, "no memory")(x, h)
        z = z.clone()
        z[..., [A.D + k * F.SEES + 2 for k in range(F.HID)]] = 0.0
        return z, h
    deaf.early = w.early
    assert torch.equal(run(deaf), a)
    silent = A.without(A.without(w, "no function"), "no memory")                             # with nothing added, the memory is worth nothing
    assert torch.equal(run(silent), run(A.without(w, "no function")))


def test_strengths_start_as_the_same_adamw_and_can_be_learned():
    """The form of ledger G25: what a new researcher writes adds nothing, the lesson reaches all three strengths, and the rest of what it writes cannot matter."""
    from learn import form
    c, _ = researcher(noise=0.0)
    P = c.fresh(0, 1)
    with torch.no_grad():
        c.layout.split(P)[-1][..., 12:] = 0.0 if c.layout.split(P)[-1].shape[-1] >= 47 else c.layout.split(P)[-1][..., 12:]
    w, usual = c.bind(P), F.apply_written

    def writes(k):
        def f(x, h=None):
            z, h = w(x, h)
            return torch.cat([z[..., :12], z[..., 12:] * 0 + F.ext_base().to(z) + k], -1), h
        f.early = w.early
        return f

    def twelve(x, h=None):
        z, h = w(x, h)
        return z[..., :12], h
    twelve.early = w.early
    k = torch.zeros(35, dtype=torch.float64, requires_grad=True)
    with form("terms"):
        assert F.apply_written is not usual and torch.allclose(run(writes(k)), run(twelve), atol=1e-12)
        t = F.Targets(PO.Pool("practice", "cpu", torch.float64), [("parts", r) for r in range(2)], ("parts", 0), 2, "short", 0.25)
        g, = torch.autograd.grad(F.research(writes(k), t, 0).sum(), k)
        e = torch.zeros(35, dtype=torch.float64)
        e[1] = 0.4
        assert not torch.allclose(run(writes(e)), run(twelve), atol=1e-6)
    assert (g[:3].abs() > 1e-8).all() and (g[3:] == 0).all() and F.apply_written is usual

