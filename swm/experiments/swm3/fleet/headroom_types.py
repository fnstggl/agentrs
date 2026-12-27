"""How much could an editor win by treating different recipients differently? The same candidate rules edit researchers of several types. Best rule per type against the best common rule;
chosen on one half of the recipients, scored on the other, both ways round. This is a lower bound of what adapting can bring: only the candidates are available, one rule per edit.
Development. python headroom_types.py FAMILY CANDIDATES [TYPE ..]"""
import json
import sys
import time

import numpy as np
import torch
from scipy import stats

from prepare import FEW, olds, world
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R, sources as S

fam, n, G = sys.argv[1], int(sys.argv[2]), 16
F.FAST.update(on=True, unroll=8)
practice, near = PO.Pool("practice"), PO.Pool("near")
HARD = dict(F.FAMILY[fam], scale=3.0, mb=4, n=(32, 48))
F.FAMILY["hard"] = HARD
# width, size of the start weights, problems per practice step, steps of the edit, kinds of networks it is to train
TYPES = {"plain": (24, 1.0, FEW, 32, fam), "mature": (24, None, FEW, 32, fam), "small start": (24, 0.3, FEW, 32, fam), "large start": (24, 3.0, FEW, 32, fam), "narrow": (12, 1.0, FEW, 32, fam),
         "wide": (64, 1.0, FEW, 32, fam), "noisy lesson": (24, 1.0, 2, 32, fam), "short edit": (24, 1.0, FEW, 16, fam), "long edit": (24, 1.0, FEW, 64, fam), "hard networks": (24, 1.0, FEW, 32, "hard")}
r, grid = S.rng("headroom types", fam), [3e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 2e-2, 4e-2]
Z = [R.inverse(lr=x, wd=1e-4).numpy() for x in grid] + [R.inverse(lr=x, wd=1e-4, warmup=0.1, cool=1.0).numpy() for x in (5e-3, 1e-2, 2e-2)]
Z += [np.array(json.load(open(f"{RD.RUNS}/opponents_{fam}.json"))["universal"]), np.array(json.load(open(f"{RD.RUNS}/opponents3_{fam}.json"))["searched"])]
known = len(Z)
Z += [np.clip(Z[k] + r.normal(0, s, R.D), -1.25, 1.25) for k in (3, 5, 6, 12) for s in (0.2, 0.4)]
Z = np.stack((Z + [r.uniform(-1, 1, R.D) for _ in range(max(0, n - len(Z)))])[:n])
ci = lambda x: (lambda h: f"{x.mean():+.4f} [{x.mean() - h:+.4f}, {x.mean() + h:+.4f}]")(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5)
keep, t0 = f"headroom_types_{fam}", time.time()
out = {}
for name in sys.argv[3:] or TYPES:
    w, size, few, M, f = TYPES[name]
    c = F.Controller(w)
    rec = olds(fam, 24, "old dev")[32:32 + G] if size is None else size * c.fresh(*[("headroom types", i) for i in range(G)])

    def judge(th):
        return torch.cat([RC.evaluate(c.bind(x), near, [("headroom types", i) for i in range(G)], f, 4, 64, name="headroom types").mean(1) for x in th.split(G)]).cpu().numpy()
    before, L = judge(rec), []
    for lo in range(0, len(Z), 4):
        z = Z[lo:lo + 4]
        q = RC.Pupils(c, rec.repeat(4, 1), [("headroom types", i) for _ in range(4) for i in range(G)], world(f, B=few), practice, M)
        P = RC.course(F.fixed(torch.as_tensor(np.concatenate([z, np.repeat(z[-1:], 4 - len(z), 0)]), dtype=torch.float32, device="cuda").repeat_interleave(G, 0)), q, M)["P"]
        L.append(np.minimum(np.nan_to_num(judge(torch.nan_to_num(P)).reshape(4, G), nan=2.0), 2.0)[:len(z)])
    out[name] = dict(before=before.tolist(), loss=np.concatenate(L).tolist())
    x = np.concatenate(L)
    print(f"{name:14s}before {before.mean():.4f}  AdamW", dict(zip(grid, x[:len(grid)].mean(1).round(3).tolist())), "best", [(int(k), round(float(x[k].mean()), 4)) for k in x.mean(1).argsort()[:3]], round(time.time() - t0), "s", flush=True)
    RD.save(keep, dict(types=out, rules=Z.tolist(), grid=grid))
if len(out) > 1:
    A = np.stack([np.array(v["loss"]) for v in out.values()])                                # [types, rules, recipients]
    B, half = np.stack([np.array(v["before"]) for v in out.values()]), np.arange(G) % 2
    rel = 1 - A / B[:, None]                                                                 # relative loss reduction, the worth of an edit
    for what, ks in (("AdamW only", np.arange(len(grid))), ("all candidates", np.arange(len(Z)))):
        own, common = np.zeros((len(A), G)), np.zeros((len(A), G))
        for h in (0, 1):
            c, t = half != h, half == h
            k = ks[rel[:, ks][:, :, c].mean((0, 2)).argmax()]
            for i in range(len(A)):
                common[i, t], own[i, t] = rel[i, k, t], rel[i, ks[rel[i, ks][:, c].mean(1).argmax()], t]
        print(what, "worth of the common rule", round(float(common.mean()), 4), " of one rule per type", round(float(own.mean()), 4), " gain by adapting", ci((own - common).mean(0)),
              " by type", dict(zip(out, (own - common).mean(1).round(4).tolist())), flush=True)
