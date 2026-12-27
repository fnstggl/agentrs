"""Where could an editor win more than by its update rule? In how the lessons of single practice problems are put together. An edit has 32 steps with 8 problems each; so far their
gradients are averaged. Here fixed ways of combining the same 8 gradients are compared, each with its own best AdamW step size, chosen on one half of the recipients and scored on the
other; ``mean of 64`` has eight times as many problems and is no fair rival but shows what less noise would be worth. Development.
python combine.py FAMILY [young|mature]"""
import json
import os
import sys
import time

import numpy as np
import torch
from scipy import stats

from prepare import FEW, olds, world
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R

G, PARTS, M, LRS = 16, 2, 32, (1e-3, 3e-3, 5e-3, 1e-2, 2e-2, 4e-2)                          # 32 recipients, 16 at a time


def shrink(g):
    """Every number is scaled by how sure its sign is: 1 - variance of the mean / mean squared, not below 0 (James and Stein)."""
    m, v = g.mean(1), g.var(1) / g.shape[1]
    return m * (1 - v / (m * m + 1e-20)).clamp(min=0)


def trimmed(k):
    return lambda g: g.sort(1).values[:, k:g.shape[1] - k].mean(1)


unit = lambda g: g / (g.norm(dim=2, keepdim=True) + 1e-12)
WAYS = {"mean of 8": lambda g: g.mean(1), "every problem at length 1": lambda g: unit(g).mean(1), "median": lambda g: g.median(1).values, "without highest and lowest": trimmed(1), "middle four": trimmed(2),
        "mean of signs": lambda g: g.sign().mean(1), "shrunk by its doubt": shrink, "length 1, then shrunk": lambda g: shrink(unit(g))}


class Single(RC.Pupils):
    """A pupil whose practice problems are kept apart: every problem has its own copy of the weights, so that its gradient is known alone. The same problems and updates."""
    way = staticmethod(WAYS["mean of 8"])

    def grad(self, P, t, graph, which=0):
        n, k = self.w.B, (which, t)
        x = F.Targets(self.pool, self._s(*k), ("shape", self.tag, *k), n, self.w.family, self.w.keep)
        x.guard = self.guard
        self.targets += x.G * F.updates(x.T)
        with torch.enable_grad():
            q = P.detach().repeat_interleave(n, 0).requires_grad_(True)
            l = F.research(self.ctl.bind(q), x, self.w.J, True)
            g = torch.autograd.grad(l.sum() / n, q)[0] * n                                  # the guard limits every network in units of the row's mean loss, as in the usual lesson
        return l.detach().reshape(self.G, n).mean(1), F.clip(self.way(torch.nan_to_num(g).reshape(self.G, n, -1)))


class Many(RC.Pupils):
    """Eight lessons of FEW problems averaged, one after the other: memory only."""

    def slope(self, P, *k):
        x = [super(Many, self).slope(P, *k, j) for j in range(8)]
        return sum(a for a, _ in x) / 8, sum(b for _, b in x) / 8


if __name__ == "__main__":
    fam, age, t0 = sys.argv[1], (sys.argv[2:] or ["young"])[0], time.time()
    F.FAST.update(on=True, unroll=8)
    c, practice, near = F.Controller(24), PO.Pool("practice"), PO.Pool("near")
    names = [("combine", i) for i in range(G * PARTS)]
    start = c.fresh(*names) if age == "young" else olds(fam, 24, "old dev")[-G * PARTS:]
    assert len(start) == G * PARTS
    parts = [slice(i, i + G) for i in range(0, len(names), G)]
    judge = lambda th: torch.cat([RC.evaluate(c.bind(th[p]), near, names[p], fam, 4, 64, name="combine").mean(1) for p in parts]).cpu().numpy()
    a, b = (k(c, start[parts[0]], names[parts[0]], world(fam, B=FEW), practice, M).grad(start[parts[0]], 0, False)[1] for k in (Single, RC.Pupils))
    assert ((a - b).norm(dim=1) / b.norm(dim=1)).max() < 0.02                                # kept apart and averaged = the usual lesson
    before, L = judge(start), {}
    old = f"{RD.RUNS}/combine_{fam}_{age}.json"
    was = json.load(open(old)) if os.path.exists(old) else {"loss": {}}                              # what earlier processes made is carried on by records.save (R000014/F43)
    if was["loss"] and (was["before"] != before.tolist() or was["rates"] != list(LRS)):
        raise SystemExit("the stored ways were measured on other recipients, problems or settings")
    for name in [*WAYS, "mean of 64"]:
        if name in was["loss"]:                                                              # finished before an interruption
            L[name] = was["loss"][name]
            continue
        big, L[name] = name == "mean of 64", []
        for lr in LRS:
            end = []
            for p in parts:
                q = (Many if big else Single)(c, start[p], names[p], world(fam, B=FEW), practice, M)
                q.way = WAYS.get(name)
                end.append(torch.nan_to_num(RC.course(F.fixed(R.inverse(lr=lr, wd=1e-4).cuda()), q, M)["P"]))
            L[name].append(np.minimum(np.nan_to_num(judge(torch.cat(end)), nan=2.0), 2.0))
        print(f"{name:28s}", dict(zip(LRS, np.stack(L[name]).mean(1).round(4).tolist())), round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), "GB", flush=True)
        RD.save(f"combine_{fam}_{age}", dict(before=before.tolist(), rates=LRS, complete=big, loss={k: np.stack(v).tolist() for k, v in L.items()}))
    half, base, n = np.arange(len(names)) % 2, None, len(names)
    for name, x in L.items():
        x, own = np.stack(x), np.zeros(n)
        for h in (0, 1):
            own[half == h] = x[x[:, half != h].mean(1).argmin()][half == h]
        base = own if base is None else base
        d = base - own
        h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / n ** 0.5
        print(f"{name:28s} loss {own.mean():.4f} (before {before.mean():.4f})  better than the mean of 8 by {d.mean():+.4f} [{d.mean() - h:+.4f}, {d.mean() + h:+.4f}]", flush=True)
