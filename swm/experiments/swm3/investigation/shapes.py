"""Does an outcome of real training depend on which other rules were trained next to it? (R000026/F74)

All 256 rules of a target are trained as one stack of networks. Were outcomes shifted by a rule's place in the stack or by its size, a list of rules could win by numerical accident. Here targets
of the examination are trained again: same stack, stack in another order, in stacks of 16 and one by one, and compared with the stored outcomes."""
import numpy as np

import tryouts as Y
from swm2.investigation import episodes as E
from swm2.investigation import meta as M
from swm2.investigation import trials as T


def check(kinds=(*T.HOME, *T.AWAY), each=2, exam_seed=2000, alone=24, first=0):
    R, bank, every, out = T.rules(), E.Bank("train"), np.arange(T.C), {}
    for kind in kinds:
        stored, _ = Y.load(kind, exam_seed)
        for k in range(first, first + each):
            t, r = T.Target(kind, (exam_seed, k), bank if kind == "table" else None), E.S.rng("shapes", kind, k)
            p, some = r.permutation(T.C), np.sort(r.permutation(T.C)[:alone])
            runs = {"same stack": t.experiment(R, every, 0)[0], "other order": np.empty(T.C), "stacks of 16": np.empty(T.C)}
            runs["other order"][p] = t.experiment(R, p, 0)[0]
            for q in np.split(p, 16):
                runs["stacks of 16"][q] = t.experiment(R, q, 0)[0]
            one = np.array([t.experiment(R, np.array([c]), 0)[0][0] for c in some])
            good = stored[k] < np.median(stored[k])                                          # rules that do not blow up decide every comparison
            d = {a: v - stored[k] for a, v in runs.items()} | {"alone": np.where(np.isin(every, some), 0, np.nan)}
            d["alone"][some] = one - stored[k][some]
            out[f"{kind} {k}"] = {a: {"largest": float(np.nanmax(np.abs(v))), "largest among the better half": float(np.nanmax(np.abs(v[good]))), "mean": float(np.nanmean(v)),
                                      "mean among the better half": float(np.nanmean(v[good]))} for a, v in d.items()}
            out[f"{kind} {k}"]["spread of the better half"] = float(stored[k][good].std())
            print(kind, k, {a: (f"{x['largest among the better half']:.1e}", f"{x['mean among the better half']:.1e}") for a, x in out[f"{kind} {k}"].items() if isinstance(x, dict)}, flush=True)
    M.save("shapes", {"exam_seed": exam_seed, "alone": alone, "targets": out})
    return out
