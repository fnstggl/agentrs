"""Is there anything to win by spending an edit's compute differently? (ledger G20, explanation B) An edit of a researcher has 32 steps with 8 problems each. If every division of the same
number of network updates is as good, an improver of researchers has only its update rule to improve, and tuned AdamW is already there. Each way below costs the same number of updates on
average, has its own best AdamW step size (picked on one half of the recipients, scored on the other) and is judged alike, on networks of the usual lengths. 32x8 gets its best step size in hindsight: a
step size picked wrong for half of the recipients would make every other way look better at once (found in test_spend.py).
 steps x problems     8x32, 16x16, 32x8 (as so far), 64x4, 128x2
 shorter lessons      practice networks of half and of a quarter of the usual length, more of them
 the same again       only 4 or 8 different draws of problems, met in turn (less noise between steps, less variety)
 losses on the way    the lesson is not only the independent loss at the end of a training, but also w times the mean logarithm of the losses on kept rows at every checkpoint, which are
                      measured anyway (the recipient sees them). Judging is unchanged
Rule, fixed before the run: ROOM if a way beats 32x8 by at least 0.005 with a simultaneous interval (Bonferroni over all other ways) above 0, for young or for mature recipients.
Development.                                     python spend.py FAMILY young|mature"""
import json
import sys
import time

import numpy as np
import torch
from scipy import stats

G, PARTS, LRS, BASE, ROOM = 16, 2, (1e-3, 3e-3, 5e-3, 1e-2, 2e-2, 4e-2), "32 x 8", 0.005     # 32 recipients, 16 at a time
WAYS = {"8 x 32": dict(M=8, B=32), "16 x 16": dict(M=16, B=16), BASE: dict(M=32, B=8), "64 x 4": dict(M=64, B=4), "128 x 2": dict(M=128, B=2),
        "half length, 32 x 13": dict(M=32, B=13, part=2), "quarter length, 32 x 18": dict(M=32, B=18, part=4), "half length, 64 x 6": dict(M=64, B=6, part=2),
        "4 draws in turn": dict(M=32, B=8, period=4), "8 draws in turn": dict(M=32, B=8, period=8),
        "losses on the way, w = 0.3": dict(M=32, B=8, way=0.3), "losses on the way, w = 1": dict(M=32, B=8, way=1.0), "losses on the way, w = 3": dict(M=32, B=8, way=3.0)}


def folds(L):
    """[step sizes, recipients] losses -> loss at the step size that was best on the other half, and the two step sizes."""
    L, n = np.asarray(L, float), np.shape(L)[1]
    out, p = np.zeros(n), []
    for h in (np.arange(n) % 2 == 0, np.arange(n) % 2 == 1):
        k = int(L[:, ~h].mean(1).argmin())
        out[h] = L[k, h]
        p.append(LRS[k])
    return out, p


def read(loss):
    """``loss``: {way: [step sizes, recipients]}."""
    at, rates = {}, {}
    for k, v in loss.items():
        at[k], rates[k] = folds(v) if k != BASE else (np.asarray(v, float)[(i := int(np.mean(v, 1).argmin()))], [LRS[i]])
    out, m = {}, len(loss) - 1
    for k in loss:
        if k != BASE:
            d = at[BASE] - at[k]
            h = stats.t.ppf(1 - 0.025 / m, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            out[k] = {"better by": round(float(d.mean()), 4), "low": round(float(d.mean() - h), 4), "high": round(float(d.mean() + h), 4), "wins": int((d > 0).sum())}
    room = [k for k, x in out.items() if x["low"] > 0 and x["better by"] >= ROOM]
    return {"loss": {k: round(float(v.mean()), 4) for k, v in at.items()}, "step sizes": rates, "against 32 x 8": out, "units": int(len(at[BASE])), "reading": "ROOM: " + ", ".join(room) if room else "NO ROOM SHOWN"}


if __name__ == "__main__":
    from prepare import olds, world
    from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
    from swm2.investigation import rule as R

    class Turn(RC.Pupils):
        """Meets the same ``period`` draws of problems, start weights and minibatches in turn."""
        period = 0

        def slope(self, P, which, t):
            return super().slope(P, which, t % self.period if self.period else t)

    class OnTheWay(F.Guard):
        """The guard, and in the same teaching term ``w`` times the mean log of the kept loss relative to the start, over all checkpoints."""
        w = 0.0

        def loss(self, K):
            k = torch.stack([torch.where(torch.isfinite(x), x, x.detach() * 0 + K[0].detach()) for x in K[1:]])
            return super().loss(K) + self.w * torch.log(k.clamp(min=1e-6) / K[0].detach()).clamp(-5, 5).mean(0)
    fam, age, t0 = sys.argv[1], sys.argv[2], time.time()
    F.FAST.update(on=True, unroll=8, again=True)
    W = F.FAMILY[fam]
    F.FAMILY.update({f"{fam} / {p}": dict(W, T=tuple(T // p for T in W["T"])) for p in (2, 4)})
    c, pool, near = F.Controller(24), PO.Pool("practice"), PO.Pool("near")
    old, loss, cost = olds(fam, 24, "old dev")[32:], {k: [] for k in WAYS}, {}
    if len(old) < G * PARTS:
        raise SystemExit("not enough mature recipients that no bench uses")

    def edited(way, lr, part):
        who = [("spend", age, part * G + i) for i in range(G)]
        th = c.fresh(*who) if age == "young" else old[part * G:(part + 1) * G]
        w = WAYS[way]
        q = Turn(c, th, who, world(fam if "part" not in w else f"{fam} / {w['part']}", B=w["B"], sub_B=w["B"]), pool, w["M"], tag="spend")
        q.period = w.get("period", 0)
        if "way" in w:
            q.guard = OnTheWay(*q.w.guard)
            q.guard.w = w["way"]
        P = torch.nan_to_num(RC.course(F.fixed(R.inverse(lr=lr, wd=1e-4).cuda()), q, w["M"])["P"])
        cost[way] = cost.get(way, 0) + q.targets
        return np.nan_to_num(RC.evaluate(c.bind(P), near, who, fam, 4, 64, name="spend").mean(1).cpu().numpy(), nan=9.0)
    for way in WAYS:
        for lr in LRS:
            loss[way].append(np.concatenate([edited(way, lr, p) for p in range(PARTS)]).round(5).tolist())
        print(f"{way:26s}", dict(zip(LRS, np.mean(loss[way], 1).round(4).tolist())), "cost per recipient and step size", cost[way] // (len(LRS) * G * PARTS), round(time.time() - t0), "s", flush=True)
        RD.save(f"spend_{fam}_{age}", dict(ways=WAYS, rates=LRS, loss={k: v for k, v in loss.items() if v}, cost=cost, updates=F.MADE[0], complete=False))
    out = read(loss)
    RD.save(f"spend_{fam}_{age}", dict(ways=WAYS, rates=LRS, loss=loss, cost=cost, reading=out, updates=F.MADE[0], complete=True, wall_s=round(time.time() - t0)))
    print(json.dumps(out, indent=1), flush=True)
