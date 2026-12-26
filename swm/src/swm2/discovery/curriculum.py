"""Which worlds to practise in, and when. Every plan spends the same number of updates on the same stored worlds; only the order and the shares differ.

uniform     every law equally often (the reference)
staged      laws without hidden state or change first, all laws from 40% of the training on
hard        shares follow the present error of each law
progress    shares follow how fast the error of each law is falling or rising (expected learning progress, H11)
blocked     half of the laws first, then only the other half: measures forgetting
rehearsed   blocked, but a fifth of the second half goes to the laws of the first half
"""
from __future__ import annotations

import numpy as np

from . import worlds as W

SIMPLE = ("power", "screened", "contact", "gyro", "nlperm")
PLANS = ("uniform", "staged", "hard", "progress", "blocked", "rehearsed")


class Plan:
    def __init__(self, name, families, floor=0.25):
        if name not in PLANS:
            raise ValueError(name)
        self.name, self.fams, self.floor = name, list(families), floor
        self.fast, self.slow, self.seen = {f: None for f in families}, {f: None for f in families}, {f: 0 for f in families}

    def shares(self, done):
        """Share of every law at the point ``done`` (0 to 1) of the training."""
        f, n = self.fams, len(self.fams)
        u = np.ones(n) / n
        if self.name == "staged":
            w = np.array([1.0 if (done >= 0.4 or k in SIMPLE) else 0.0 for k in f])
        elif self.name in ("blocked", "rehearsed"):
            first = np.array([k in W.TRAIN_A for k in f], float)
            second = 1 - first
            a, b = first / first.sum(), second / second.sum()
            w = a if done < 0.5 else (b if self.name == "blocked" else 0.8 * b + 0.2 * a)
        elif self.name in ("hard", "progress") and all(v is not None for v in self.slow.values()):
            z = np.array([self.fast[k] if self.name == "hard" else abs(self.fast[k] - self.slow[k]) for k in f])
            z = np.exp((z - z.mean()) / (z.std() + 1e-6))
            w = self.floor * u + (1 - self.floor) * z / z.sum()                              # no law is ever dropped
        else:
            w = u
        return w / w.sum()

    def told(self, families, errors):
        for k, e in zip(families, errors):
            self.seen[k] += 1
            for m, r in ((self.fast, 0.1), (self.slow, 0.02)):
                m[k] = float(e) if m[k] is None else (1 - r) * m[k] + r * float(e)


def compare(prefix="N.train.K.", kind="solve"):
    """Scores of all plans on the same development worlds against ``uniform``, for the laws practised first and second."""
    from . import detect as D
    from . import records as R
    from .neural_jobs import score
    r = {k.split(".")[-1]: v["result"] for k, v in R.load(prefix + kind).items() if "result" in v}
    u = r["uniform"]
    fam = np.array(u["family"])
    first = np.isin(fam, W.TRAIN_A)
    out = {}
    for k, v in r.items():
        if v["family"] != u["family"] or v["valid"] != u["valid"]:
            raise ValueError("records of different worlds")
        s, z = score(v["curve"]), np.log(np.asarray(v["futures"])[:, -1] + 0.01)
        d = score(u["curve"]) - s
        out[k] = {"score": float(s.mean()), "long": float(np.asarray(v["futures"])[:, -1].mean()), "gain": D.boot(d, by=fam), "gain_long": D.boot(np.log(np.asarray(u["futures"])[:, -1] + 0.01) - z, by=fam),
                  "first_half_laws": float(s[first].mean()), "second_half_laws": float(s[~first].mean()), "forgetting": None if "middle" not in v or v["middle"] is None else float((s - score(v["middle"]))[first].mean()),
                  "practised": v.get("practised")}
    return out
