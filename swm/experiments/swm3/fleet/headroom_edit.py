"""How much is there to win by editing better? The same candidate rules edit untrained researchers of two forms: those that write the 12 numbers of a rule and those that also write an
update function. The best rule is chosen on one half of the recipients and scored on the other half, both ways round, so the winner is not flattered. Development.
python headroom_edit.py FAMILY WIDTH STEPS CANDIDATES [FORM ..]     FORM: numbers, write"""
import json
import sys
import time

import numpy as np
import torch
from scipy import stats

from prepare import FEW, world
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R, sources as S

fam, width, M, n, G = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), 16
F.FAST.update(on=True, unroll=8)
practice, near = PO.Pool("practice"), PO.Pool("near")
r = S.rng("headroom edit", fam)
grid = [1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 2e-2, 3e-2]
Z = [R.inverse(lr=x, wd=1e-4).numpy() for x in grid] + [np.array(json.load(open(f"{RD.RUNS}/opponents_{fam}.json"))["universal"]), np.array(json.load(open(f"{RD.RUNS}/opponents3_{fam}.json"))["searched"])]
known = len(Z)
Z += [np.clip(Z[k] + r.normal(0, s, R.D), -1.25, 1.25) for k in (3, 4, 5, 7, 8) for s in (0.15, 0.3, 0.45)]
Z = np.stack((Z + [r.uniform(-1, 1, R.D) for _ in range(max(0, n - len(Z)))])[:n])


def ci(x):
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
    return f"{x.mean():+.4f} [{x.mean() - h:+.4f}, {x.mean() + h:+.4f}]"


out = {}
for form in sys.argv[5:] or ("numbers", "write"):
    c, t0, F.FAST["again"] = F.Controller(width, write=form == "write"), time.time(), form == "write"
    rec = c.fresh(*[("headroom edit", i) for i in range(G)])

    def judge(th):
        return torch.cat([RC.evaluate(c.bind(x), near, [("headroom edit", i) for i in range(G)], fam, 4, 64, name="headroom edit").mean(1) for x in th.split(G)]).cpu().numpy()
    before, L = judge(rec), []
    for lo in range(0, len(Z), 4):
        z = Z[lo:lo + 4]
        z = np.concatenate([z, np.repeat(z[-1:], 4 - len(z), 0)])                            # one shape for the compiler
        q = RC.Pupils(c, rec.repeat(4, 1), [("headroom edit", i) for _ in range(4) for i in range(G)], world(fam, B=FEW), practice, M)
        P = RC.course(F.fixed(torch.as_tensor(z, dtype=torch.float32, device="cuda").repeat_interleave(G, 0)), q, M)["P"]
        L.append(np.nan_to_num(judge(torch.nan_to_num(P)).reshape(4, G), nan=2.0)[:len(Z) - lo])
        if lo in (0, 8, 24):
            print(form, lo + 4, "of", len(Z), round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 1), "GB", flush=True)
    L = np.concatenate(L)

    def fair(ks):
        """[G] loss of the rule that is best on the other half."""
        a, b = np.arange(G) % 2 == 0, np.arange(G) % 2 == 1
        x = np.zeros(G)
        for test, choose in ((a, b), (b, a)):
            x[test] = L[ks][:, test][int(L[ks][:, choose].mean(1).argmin())]
        return x
    adam, best = fair(np.arange(len(grid))), fair(np.arange(len(Z)))
    out[form] = dict(before=before.tolist(), loss=L.tolist(), rules=Z.tolist())
    print(f"{form}: before {before.mean():.4f}  tuned AdamW {adam.mean():.4f}  best of {len(Z)} rules {best.mean():.4f}  headroom {ci(adam - best)}  as share of the start {ci((adam - best) / before)}", flush=True)
    print("   AdamW", dict(zip(grid, L[:len(grid)].mean(1).round(4).tolist())), "  known rules", L[len(grid):known].mean(1).round(4).tolist(), "  best five", [(int(k), round(float(L[k].mean()), 4)) for k in L.mean(1).argsort()[:5]], flush=True)
    RD.save(f"headroom_edit_{fam}_{width}_{M}", out)
