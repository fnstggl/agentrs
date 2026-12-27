"""Watching one course against starting anew for every length: R000014/F41."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import prefixes as X  # noqa: E402
from swm2.fleet import engine as F, pool as PO, recurse as RC  # noqa: E402
from swm2.investigation import rule as R  # noqa: E402

f64 = torch.float64


class Harder:
    """AdamW that takes ten times larger steps when the visible horizon (feature 1: log(T) / 6) is at most 16 steps, and knows nothing else."""
    early = False

    def __init__(self, boost):
        self.small, self.large, self.boost = (R.inverse(lr=x, wd=1e-4).to(f64) for x in (1e-3, 1e-2)) if boost else (R.inverse(lr=1e-3, wd=1e-4).to(f64),) * 2, None, boost
        self.small, self.large = self.small

    def __call__(self, f, h=None):
        short = (f[..., 1:2] < np.log(20) / 6)
        return torch.where(short, self.large, self.small), torch.zeros(1)


def ask():
    c, pool = F.Controller(8, device="cpu", dtype=f64), PO.Pool("practice", "cpu", f64)
    return RC.Pupils(c, c.fresh(("a", 0), ("a", 1)), [("p", 0), ("p", 1)], RC.World(family="short", B=2), pool, 32)


def test_an_editor_that_only_reacts_to_the_horizon_has_no_lead_on_prefixes():
    plain, fake, marks = Harder(False), Harder(True), (8, 16, 32)
    a, b, c, d = X.prefixes(plain, ask(), marks), X.prefixes(fake, ask(), marks), X.restarts(plain, ask, marks), X.restarts(fake, ask, marks)
    assert all(torch.equal(a[m], b[m]) for m in marks)                                       # no difference at any length when the horizon is fixed
    assert all(not torch.equal(c[m], d[m]) for m in (8, 16)) and torch.equal(c[32], d[32])   # the apparent early lead of restarts
    assert all(torch.equal(a[m], c[m]) for m in marks)                                       # a rule without horizon: prefix = restart


def test_watching_does_not_change_the_course():
    who = F.Controller(8, device="cpu", dtype=f64)
    th = who.fresh(("e", 0), ("e", 1)) + 0.05 * torch.randn(2, who.layout.N, generator=torch.Generator().manual_seed(1), dtype=f64)
    a, whole = X.prefixes(who.bind(th), ask(), (8, 16, 32)), RC.course(who.bind(th), ask(), 32)["P"]
    assert torch.equal(a[32], whole) and torch.equal(a[16], RC.course(who.bind(th), ask(), 32, stop=16)["P"])
    assert not torch.equal(a[16], X.restarts(who.bind(th), ask, (16,))[16])                  # a learned editor does see the horizon


def test_the_sentence():
    r = np.random.default_rng(0)
    g = lambda m, s=0.002: m + r.normal(0, s, 16)
    assert X.verdict({8: g(0.004), 16: g(0.005), 32: g(0.002), 64: g(0.0)})["verdict"].startswith("SATURATED")
    for bad in ({16: g(0.0), 64: g(0.0)}, {16: g(0.005), 64: g(0.004)}, {16: g(0.005), 64: g(-0.004)}, {16: g(0.005), 64: g(0.0, 0.01)}):
        assert X.verdict({8: g(0.0), 32: g(0.0), **bad})["verdict"].startswith("OPEN")
