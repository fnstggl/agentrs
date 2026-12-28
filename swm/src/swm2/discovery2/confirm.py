"""Independent confirmation: the development functions, unchanged, on worlds, tasks and problems nobody has seen.

``start`` is drawn by ``freeze.draw`` after code, checkpoints, thresholds and analysis are frozen. It moves every list of worlds to indices that did not exist for anybody before.
Splits: ``confirm`` (21 kinds of mechanisms never practised or developed on), ``surprise_confirm`` (3 kinds with a missing primitive), ``confirm`` sources and network architectures for real training.
Limitation, stated here because it belongs to the design: all generators were written by the same person as the learner. These are internal holdouts, not an external validation.
"""
from __future__ import annotations

import contextlib

from . import fix
from . import labs as L
from . import lives as V
from . import packs
from . import probe as B
from . import sustain as Y

NEW = ("confirm", "surprise_confirm")


class _Later:
    """``labs`` with every search for worlds beginning ``start`` later."""

    def __init__(self, start):
        self.start = int(start)

    def __getattr__(self, k):
        return getattr(L, k)

    def usable(self, split, family, n, salt="d2", first=0, limit=60):
        return L.usable(split, family, n, salt, first + self.start, max(limit, 400))                # some kinds are rarely eligible


@contextlib.contextmanager
def later(start):
    """Also lets kinds take part for which nobody wrote down the missing idea: their ``oracle`` arm is then equal to ``without`` and is not analysed."""
    old, ideas = {m: m.L for m in (V, Y, B)}, V.IDEAS
    B.nth.cache_clear()
    try:
        for m in old:
            m.L = _Later(start)
        V.IDEAS = {**{f: [] for q in ("dev", "confirm") for f in L.families(q)}, **ideas}       # "dev": rehearsal
        yield
    finally:
        for m, q in old.items():
            m.L = q
        V.IDEAS = ideas
        B.nth.cache_clear()


def pack(name, start, per, split="confirm"):
    return packs.build(name, split, L.families(split), per, first=start)


def errors(tags, sets, evidence="own", ks=(1, 2, 3, 4, 6, 8, 10, 12)):
    """Neural learners on the same histories. evidence: own | other (the experiments of another world of the same shape) | none is the prediction "nothing moves"."""
    from . import attend, fixed, kernel, nets as N                                            # noqa: F401  (they add their kinds of learners)

    def alter(ev):
        idx = [1 + q if q + 1 < ev.W else 0 for q in range(ev.W)]
        ev.y, ev.U, ev.sig, ev.step, ev.n = ev.y[idx], ev.U[idx], ev.sig[idx], ev.step[idx], ev.n[idx]
    out = {t: N.measure_net(N.get(t), sets, ks, alter=alter if evidence == "other" else None) for t in tags}
    import torch
    for s in sets:                                                                           # the same measure for "nothing moves"
        D = packs.load(s)
        x = []
        for a in range(len(D["family"])):
            ev = N.Ev(D, [a], 1, list(range(D["q"].shape[1])))
            x.append(float(torch.log(N.share(ev.q[:, :, :1].expand(-1, -1, 37, -1), ev).mean(1) + 0.01)))
        out.setdefault("nothing moves", {})[s] = {"x": [[round(v, 4)] * len(ks) for v in x], "ks": list(ks), "fam": D["family"].tolist()}
    return {"arms": out, "evidence": evidence}


def old_build(name, what, start, n, K=32):
    return fix.build(name, what, n, K, split="d2confirm", salt=f"c{start}", nproc=1)


def surprise(start, split, family, pair, tag="base", net=None):
    with later(start):
        return V.surprise(tag, family, pair, net=net, split=split, seed=start % 1000003)


def exam(start, kind="lib", tag=None, net=None, sets=(("confirm", 2), ("surprise_confirm", 4)), shard=(0, 1)):
    with later(start):
        return Y.exam(kind, tag, net, sets=sets, first=0, shard=shard)


def quiet(start, net, sets=(("confirm", 2), ("surprise_confirm", 4)), shard=(0, 1)):
    """The network alone: programs strictly forbidden."""
    from . import growth as W
    from . import hybrid as H
    real, prior = Y.make, H.Prior(net)
    with later(start):
        try:
            Y.make = lambda kind, tag, _: W.Quiet(prior, V.load_library("none"), seed=0)
            return Y.exam("base", None, net, sets=sets, first=0, shard=shard)
        finally:
            Y.make = real


def grown(start, kind, net, sets=(("confirm", 2), ("surprise_confirm", 4)), shard=(0, 1), how="after", tag=None, weights=None):
    """The integrated learner on the network that grows with the evidence. kind: "none" (network alone) or "base" (with programs; how="after": they come before the capacity)."""
    from . import grown as W
    with later(start):
        return W.exam(how, kind, tag, net, weights, sets=sets, first=0, shard=shard)


def grown_surprise(start, split, family, pair, net, how="after"):
    from . import grown as W
    with later(start):
        return W.surprise(how, tag="base", family=family, pair=pair, net=net, split=split, seed=start % 1000003)


def compare(start, kind, names, n, net=None, first=0, split="confirm", **kw):
    """Ways of choosing experiments. Physical worlds are moved by ``start``; puzzles and training problems are numbered from it."""
    if kind == "physical":
        with later(start):
            return B.compare(kind, names, n, net, split, first, **kw)
    return B.compare(kind, names, n, net, split, start + first, **kw)


def improved(start, job, net=None, tag=None, sets=(("confirm", 2), ("surprise_confirm", 4))):
    """The learner with the rules an improver wrote (every replicate of ``job``), next to the learner it started from, on the same worlds and experiments."""
    from . import hybrid as H
    from . import targets as T
    from .rec import result
    from .rules import tup
    from .scholar import HABITS
    raw, real, out = result(job)["rows"], Y.make, {}
    arms = {"start": dict(HABITS)} | {str(r["rep"]): {**HABITS, **{k: tup(v) for k, v in r["raw"].items()}} for r in raw}
    with later(start):
        try:
            for a, hab in arms.items():
                Y.make = lambda kind, tg, prior, hab=hab: H.learner(prior, V.load_library(tag or "base"), hab, {"hypotheses": 4, "tune": 0}, seed=0)
                out[a] = Y.exam("base", None, net, sets=sets, first=0)["rows"]
        finally:
            Y.make = real
    return {"arms": out, "kept": {str(r["rep"]): [(k["slot"], k["program"]) for k in r["kept"]] for r in raw}, "ks": [0] + list(Y.KS), "targets": sorted(T.CONFIRM)}
