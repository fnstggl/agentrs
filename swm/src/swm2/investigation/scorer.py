"""Owner of the private rows. Takes an exported rule, trains new networks from new initial weights with it, and reports their private loss.

Nothing in the investigator imports this module. ``Scorer.score`` refuses to run if the scoring code changed after a freeze.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import torch

from . import lab as L
from . import sources as S

FILES = ("scorer.py", "lab.py", "rule.py", "sources.py")
FRESH = 9000                                                                                 # initial-weight and order streams from here on are for scoring only


def digest():
    d = os.path.dirname(__file__)
    return {f: hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest() for f in FILES}


class Scorer:
    def __init__(self, spec, frozen=None, flip=False):
        if frozen is not None and frozen != digest():
            raise RuntimeError("scoring code differs from the frozen version; private rows stay closed")
        pub, prv = S.build(spec.source, spec.target, spec.norm, spec.seed % 97)
        self.task = L.Task(spec, pub)
        ty = torch.long if pub["kind"] == "seq" else torch.float32
        y = np.array(prv["y"])
        if flip:                                                                             # leak test: other answers must not change anything before scoring
            y = (y + 1) % pub["classes"]
        self.X, self.y = torch.as_tensor(prv["X"], dtype=ty), torch.as_tensor(y)

    def score(self, rules, seeds=2, every=32, first=FRESH):
        """rules [R, D] -> private log loss ratios [R, seeds, T/every] on new initial weights and new minibatches."""
        t = self.task
        z = torch.as_tensor(np.asarray(rules), dtype=torch.float32).reshape(len(rules), -1)
        n = len(z)
        s = L.fresh(t, np.repeat(first + np.arange(seeds), n))
        zz, out = z.repeat(seeds, 1), []
        for _ in range(t.spec.T // every):
            s, _ = L.advance(t, s, zz, every)
            out.append(t.ratio(t.eval_on(s.P, self.X, self.y)))
        return torch.stack(out, 1).reshape(seeds, n, -1).permute(1, 0, 2).numpy()
