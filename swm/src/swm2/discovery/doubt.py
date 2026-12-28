"""Doubt about the own experience (failure F17). A trained learner enters every world with strong expectations. In a world far from its practice they are wrong, and the learner does not notice: in the
Crucible worlds it predicted worse than somebody who assumes that nothing acts. Here the learner speaks with one of several degrees of trust in its own explanation, from full trust to "I know nothing",
and the degree is the one that best predicts runs it has left out. One learner, no training, no information about the world besides its runs.

Technically a ``library.Library`` whose members are the same learner with its coefficients scaled."""
from __future__ import annotations

import numpy as np
import torch

from . import library as LB
from . import neural as N

LEVELS = (1.0, 0.5, 0.25, 0.0)


class Scaled:
    """The learner ``m``, trusting its own explanation only to the degree ``a``."""

    def __init__(self, m, a, memo):
        self.m, self.a, self.memo, self.cfg, self.fast, self.kind = m, a, memo, m.cfg, m.fast, m.kind

    def statistics(self, runs, dt):                                            # the members differ only in trust: one pass over the runs serves all
        if self.memo.get("runs") is not runs["y"]:
            self.memo.update(runs=runs["y"], q=self.m.statistics(runs, dt), settled=None)
        return self.memo["q"]

    def settle_many(self, q, A):
        if self.memo.get("settled") is None or self.memo["A"] is not A:
            self.memo.update(settled=self.m.settle_many(q, A), A=A)
        return self.a * self.memo["settled"]

    def missed_many(self, *z):
        return self.m.missed_many(*z)

    def _less(self, out):
        return [None if b is None else N.Belief((b[0] * self.a, b[1], b[2])) for b in out]

    def adapt(self, *z, **kw):
        return self._less(self.m.adapt(*z, **kw))

    def before(self, *z):
        return self.a * self.m.before(*z)

    def future(self, *z):
        return self.m.future(*z)

    def rollout(self, *z, **kw):
        return self.m.rollout(*z, **kw)

    def loss(self, bt):
        own = self.m.adapt
        self.m.adapt = lambda *z, **kw: self._less(own(*z, **kw))
        try:
            return self.m.loss(bt)
        finally:
            del self.m.adapt

    def parameters(self):
        return self.m.parameters() if self.a == 1.0 else iter(())


class Doubting(LB.Library):
    memo = None

    def evidence(self, *z):
        try:
            return super().evidence(*z)
        finally:
            self.memo.clear()                                                  # the statistics of all runs are large


def doubting(m, levels=LEVELS, lead=0.0):
    """``lead``: by how much (log error on left-out runs) less trust must be better than full trust."""
    memo = {}
    L = Doubting([Scaled(m, a, memo) for a in levels], [f"trust {a}" for a in levels], None, lead=lead)
    L.memo = memo
    L.kind, L.levels = "doubting", levels
    return L


@torch.no_grad()
def study(tag, dataset, leads=(0.0, 0.1), scramble=None, bs=10):
    """The learner with and without doubt on the same evidence: learning curve, long predictions, and the degree of trust after 1, 3, 6 and 10 runs."""
    from .neural_eval import ckpt, data
    torch.set_num_threads(1)
    m, G = N.load(ckpt(tag)["model"]), data(dataset)
    f, c = N.curves(m, G, scramble=scramble, bs=bs)
    out = {"tag": tag, "dataset": dataset, "scramble": scramble, "family": f.tolist(), "plain": {"curve": np.round(c, 5).tolist(), "futures": np.round(N.futures(m, G, bs=bs)[1], 5).tolist()}}
    for lead in leads:
        L = doubting(m, lead=lead)
        z = {"curve": np.round(N.curves(L, G, scramble=scramble, bs=bs)[1], 5).tolist(), "futures": np.round(N.futures(L, G, bs=bs)[1], 5).tolist(), "trust": []}
        for g in G.values():
            for i in range(0, len(g["n"]), bs):
                b = N.batch(g, np.arange(i, min(i + bs, len(g["n"]))))
                e = L.evidence(b["runs"], b["dt"], [1, 3, 6, 10])
                e[:, :, 0] -= lead
                z["trust"] += [[L.levels[j] for j in row] for row in e.argmin(-1).T.tolist()]
        out[f"lead{lead}"] = z
    return out


def claim(job, lead, on="curve"):
    """Per world, positive = doubt helps."""
    from . import records as R
    r = R.load(job)[job]["result"]
    s = (lambda z: np.log(np.asarray(z["curve"])[:, 1:] + 0.01).mean(1)) if on == "curve" else (lambda z: np.log(np.asarray(z["futures"]) + 0.01).mean(1))
    return {"difference": np.round(s(r["plain"]) - s(r[f"lead{lead}"]), 5).tolist(), "cluster": r["family"], "dataset": r["dataset"], "lead": lead}


def strange(dataset, name, n=66):
    """Development worlds far from practice in ways no practice world shows: another clock (one step of time counts as four) and other units at once."""
    import os
    import pickle
    from . import novel as NV
    from . import records as R
    from .neural_eval import data
    G = NV._units(data(dataset))
    G = {k: dict(g, dt=g["dt"] * 4) for k, g in G.items()}
    pickle.dump(G, open(os.path.join(R.ART, f"ep_{name}.pkl"), "wb"), protocol=5)
    return {"dataset": name}


# ---- confirmation: a second freeze, because this mechanism was designed after the first confirmation had shown the failure ------------------------------------
SETS2 = {"crucible": 48, "known": 66}


def freeze(tag, lead):
    import os
    import secrets
    import time
    from . import confirm as CF
    from . import records as R
    from .core import write_json
    p = os.path.join(R.ROOT, "FREEZE2.json")
    if os.path.exists(p):
        raise RuntimeError("already frozen")
    d = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tag": tag, "lead": lead, "levels": list(LEVELS), "code": {m: R.code_digest(m) for m in ("doubt", "library", "neural", "neural_eval", "episodes", "worlds")},
         "checkpoint": CF.file_hash(os.path.join(R.ART, f"N_{tag}.pkl")), "salt": secrets.token_hex(8), "sets": SETS2,
         "rule": "supported if the lower end of the gain is above 0 in Crucible worlds and above -0.05 in worlds of practised laws"}
    write_json(p, d)
    return d


def build2(name):
    """Fresh worlds of the second freeze, from its salt."""
    import json
    import os
    import pickle
    from . import episodes as EP
    from . import records as R
    from . import worlds as W
    d, fams = json.load(open(os.path.join(R.ROOT, "FREEZE2.json"))), {"crucible": W.CRUCIBLE_FAMILIES, "known": W.TRAIN_FAMILIES}[name]
    r = [x for i in range(SETS2[name]) if (x := EP.episode(("confirm", fams[i % len(fams)], i // len(fams), d["salt"], 0), 10, 4)[0]) is not None]
    pickle.dump(EP.groups(r), open(os.path.join(R.ART, f"ep_confirm2_{name}.pkl"), "wb"), protocol=5)
    return {"dataset": f"confirm2_{name}", "worlds": len(r)}
