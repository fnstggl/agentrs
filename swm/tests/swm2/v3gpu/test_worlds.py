"""Labels follow from the mechanism."""
import hashlib

import torch

from swm2.v3gpu import keyed as KE, worlds as W

OPEN = W.TRAIN + W.DEVELOP


def world(name, n, **kw):
    return W.World(KE.keys(name, n), OPEN, (0.0,) if kw else (0.0, 0.05, 0.1), **kw)


def test_worlds_of_old_records_are_unchanged():
    w = world("frozen worlds", 64)
    J = W.Judge(w, 256)
    assert hashlib.sha256(J.y.cpu().numpy().tobytes() + w.k.cpu().numpy().tobytes()).hexdigest()[:16] == "dbe8e2b78991ac45"


def test_without_ties_equal_scores_have_equal_labels():
    seen = {True: 0.0, False: 0.0}
    for ties in (True, False):
        w = world("ties", 256, ties=ties)
        J = W.Judge(w, 512)
        s = w.score(J.X[..., :4]) - (1e-4 * J.X[:, :, 0, 0] if ties else 0)
        for b in range(256):
            _, i = torch.unique((s[b] * 1e4).round(), return_inverse=True)
            if int(i.max()) < 100:                                                           # a score with few values: how many rows do not have the usual label of their score?
                c = torch.zeros(int(i.max()) + 1, 4, device="cuda").index_put_((i, J.y[b]), torch.ones(512, device="cuda"), accumulate=True)
                seen[ties] += float(512 - c.max(1).values.sum())
    assert seen[True] > 1000 and seen[False] == 0, seen


def test_without_ties_every_class_exists_and_the_rest_is_the_same():
    a, b = world("rest", 256), world("rest", 256, ties=False)
    assert bool((b.k <= a.k).all()) and float((b.k == a.k).float().mean()) > 0.9 and float((b.k < 2).float().mean()) < 0.01
    assert bool((torch.isfinite(b.cut).sum(1) == b.k - 1).all()) and torch.equal(b.classes.sum(1), b.k)
    fin = torch.where(torch.isfinite(b.cut), b.cut, 1e4 + torch.arange(3, device="cuda"))
    assert bool((fin[:, 1:] > fin[:, :-1]).all())
    x = a.examples("x", 64)
    assert torch.equal(x, b.examples("x", 64))
    y = b.answer(b.examples("many", 4096), "many")
    assert bool((y < b.k[:, None]).all())
    sizes = torch.stack([(b.names.argsort(1).gather(1, y) == c).float().mean(1) for c in range(4)], 1)
    assert float((sizes.masked_fill(~b.classes, 1).min(1).values > 0.02).float().mean()) > 0.9, sizes
