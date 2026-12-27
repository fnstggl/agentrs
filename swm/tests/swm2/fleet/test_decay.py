import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet"))
import decay as Y  # noqa: E402

from swm2.fleet import engine as F  # noqa: E402
from swm2.fleet import pool as PO  # noqa: E402
from swm2.investigation import rule as R  # noqa: E402

F64 = torch.float64


def run(who, n=2):
    t = F.Targets(PO.Pool("practice", "cpu", F64), [("decay", 0)] * n, ("decay", 0), 3, "short", 0.25)
    with torch.no_grad():
        return F.research(who, t, 0, graph=False)


def rows(*x):
    return torch.stack([torch.cat([z.to(F64), torch.tensor(k, dtype=F64)]) for z, *k in x])


def test_strengths_of_zero_are_the_rule_itself_and_plain_decay_is_the_decay_of_the_form(monkeypatch):
    z, d = R.inverse(lr=3e-3, wd=1e-12), 0.05
    a = run(F.fixed(torch.stack([z, R.inverse(lr=3e-3, wd=d)]).to(F64)))
    monkeypatch.setattr(F, "apply_written", Y.added)
    b = run(Y.Terms(rows((z, 0.0, 0.0, 0.0), (z, 0.0, 0.0, d - np.exp(-9.0)))))
    assert torch.allclose(a, b, atol=1e-7) and not torch.allclose(a[:3], a[3:], atol=1e-5)


def test_relative_decay_shrinks_every_tensor_by_the_same_share_whatever_its_size(monkeypatch):
    P, lay = torch.randn(2, 6, dtype=F64) * torch.tensor([[1.0], [100.0]]), None
    x = torch.zeros(2, 1, 3, dtype=F64)
    x[..., 1] = 0.4
    o, _ = Y.added(x, [6], lambda v: v.expand(-1, 6), P * 0, P, torch.ones_like(P), None, P, (P * P).mean(1, keepdim=True).sqrt().expand(-1, 6), None)
    assert torch.allclose(o / P * (P * P).mean(1, keepdim=True).sqrt(), torch.full_like(P, 0.4), rtol=2e-3) and lay is None


def test_the_reading_tells_a_lead_that_is_decay_from_one_that_is_not():
    r = np.random.default_rng(0)
    base = r.uniform(0.7, 0.9, 384)
    n = lambda x, k=1: base[None] + x + r.normal(0, 0.003, (k, 384))
    fam = ["AdamW", "searched", "AdamW + relative decay", "searched + relative decay"]
    dev = np.concatenate([n(0.05), n(0.03), n(0.02), n(0.004)])
    out = Y.read(fam, dev.mean(1, keepdims=True), dev, {"written": n(0.0, 16)})
    assert out["against written"]["reading"] == "THE TERMS EXPLAIN IT" and out["chosen without decay"] == "searched" and out["chosen with decay"] == "searched + relative decay"
    assert Y.read(fam, dev.mean(1, keepdims=True), dev, {"written": n(0.06, 16)})["against written"]["reading"] == "NO LEAD SHOWN, NOTHING TO EXPLAIN"
    dev[3], dev[2] = n(0.026)[0], n(0.04)[0]
    assert Y.read(fam, dev.mean(1, keepdims=True), dev, {"written": n(0.0, 16)})["against written"]["reading"] == "THE TERMS DO NOT EXPLAIN IT"


def test_the_search_finds_a_better_rule_than_it_was_given_and_repeats_itself():
    """Loss = distance to a rule that is not among the first, in directions of very different weight, plus noise that belongs to the round and to the rule."""
    aim = np.array([0.5, -0.4, 0.2, 0.0, 0.3, -0.2, 0.1, 0.0, -0.5, 0.4, 0.0, 0.2, 0.3, 0.1, 0.0])
    weight = np.array([4.0, 1.0, 0.3, 0.1, 1.0, 0.3, 0.1, 1.0, 0.3, 0.1, 1.0, 0.3, 4.0, 10.0, 10.0])
    r = np.random.default_rng(1)
    start = [(aim[:12] + r.normal(0, 0.4, 12), 0.6, 0.2, 0.1) for _ in range(48)]
    true = lambda v: 0.8 + 0.02 * float((weight * (np.asarray(v) - aim) ** 2).sum())
    score = lambda x, k: [true(v) + e for v, e in zip(x, np.random.default_rng(k).normal(0, 0.002, len(x)))]
    best, tries = Y.climb(start, score)
    first = min(true([*z, a, b, c]) for z, a, b, c in start)
    assert true(best) - 0.8 < 0.35 * (first - 0.8) and tries == 48 + 27 * 40 and np.array_equal(best, Y.climb(start, score)[0])


def test_the_winner_follows_from_the_stored_rounds_alone():
    """R000019/F58: a reader that knows only the losses of every round finds the same winner, and another one if the winner's losses are exchanged; the bill keeps repeated entries and scores."""
    import rows as W
    r, h = np.random.default_rng(2), []
    start = [(r.normal(0, 0.3, 12), 0.3, 0.1, 0.0) for _ in range(47)]
    start.append(start[0])                                                                   # one rule entered twice
    best, entries = Y.climb(start, lambda x, k: [0.8 + 0.01 * float((np.asarray(v) ** 2).sum()) + e for v, e in zip(x, np.random.default_rng(k).normal(0, 0.001, len(x)))], rounds=6, history=h)
    d = {"rounds": h[:-1], "entries": h[-1][1], "updates": 7}
    assert W.winner(d["rounds"]) == h[-1][2] == Y.standing(d["rounds"])[0][0] and np.array_equal(d["entries"][h[-1][2]], best)
    assert W.bill(d) == {"different rules": 48 + 5 * 40 - 1, "entries": 48 + 5 * 40, "scores given": 6 * 48, "updates": 7} and entries == 248
    for _, now, x in d["rounds"]:
        if h[-1][2] in now:
            i, j = now.index(h[-1][2]), int(np.argmax(x))
            x[i], x[j] = x[j], x[i]
    assert W.winner(d["rounds"]) != h[-1][2]


def test_rules_that_were_not_judged_are_not_missing_silently():
    r = np.random.default_rng(0)
    rows, near = ["AdamW", "AdamW", "searched", "searched + relative decay"], [[0.9], [0.8], [0.7], [0.6]]
    dev = r.uniform(0.7, 0.9, (4, 384))
    dev[0] = np.nan
    assert Y.picked(rows, near) == {"AdamW": 1, "searched": 2, "searched + relative decay": 3}
    out = Y.read(rows, near, dev, {"w": r.uniform(0.7, 0.9, (8, 384))})
    assert out["AdamW"]["best_in_hindsight"] is None and out["AdamW"]["candidate"] == 1 and out["searched"]["best_in_hindsight"] is not None and np.isfinite(out["against w"]["won back minus half of the lead"]).all()

