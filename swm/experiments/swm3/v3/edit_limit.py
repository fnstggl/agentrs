"""How much could one change of the ensemble be worth on one problem (F83)? python edit_limit.py NAME CHOICE [rows=32]
Ensemble: the library with leave-one-out weights. A change gives one graph of the library a share of 10, 25 or 50% (it replaces that much of the others); it is picked with 128 private rows and judged on 128 others, so this
is the limit for any investigator that changes one member and knows its worth as well as 128 further labels tell. "by its own rows": picked by the leave-one-out probabilities of the mixture instead. "free weights": weights fitted to the 128 private rows."""
import json
import sys

import torch

from swm2.v3gpu import contract, records as RD, solve as SO, worlds as W
from evidence import pair
from panel import outcomes, stack
from read import Library

if __name__ == "__main__":
    contract.check()
    name, lib, n, res = sys.argv[1], Library(sys.argv[2]), 32, {}
    print("card", RD.cap(5), "GB", flush=True)
    for part, fams in (("known", W.TRAIN), ("new", W.DEVELOP)):
        D = outcomes(lib, n, "evidence 1", 512, fams, 256, block=8)
        own, a, b = D.own.float(), D.said[..., :128].float(), D.said[..., 128:].float()
        w = torch.log_softmax(SO.SURE * n * own.mean(2), 1)
        mix = lambda x: torch.logsumexp(w[..., None] + x, 1)
        r = {"ensemble": -mix(b).mean(1), "best single by private rows": -b.mean(2).gather(1, a.mean(2).argmax(1)[:, None])[:, 0]}
        f = torch.log_softmax(torch.zeros_like(w), 1)
        r["free weights on private rows"] = -torch.logsumexp(stack(a, w, 100, 0.0)[..., None] + b, 1).mean(1)
        for h in (0.1, 0.25, 0.5):
            t = torch.tensor(h).log(), torch.tensor(1 - h).log()
            gain = lambda x: torch.logaddexp(t[1] + mix(x)[:, None], t[0] + x)               # [problems, graphs, rows]
            j = {"known": gain(a).mean(2).argmax(1), "by its own rows": gain(own).mean(2).argmax(1)}
            g = gain(b).mean(2)
            for k, i in j.items():
                r[f"one graph gets {h}, {k}"] = -g.gather(1, i[:, None])[:, 0]
        res[part] = dict(loss={k: round(float(v.mean()), 4) for k, v in r.items()}, gain={k: pair(r["ensemble"], v) for k, v in r.items() if k != "ensemble"})
        print(part, json.dumps(res[part]), flush=True)
    RD.save(f"v3_edit_limit_{name}", dict(choice=sys.argv[2], rows=n, results=res, complete=True))
