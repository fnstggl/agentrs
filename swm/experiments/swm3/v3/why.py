"""PRIVILEGED DIAGNOSTIC: what keeps the right graph from learning? python why.py NAME 0 ATLAS [pieces=2 starts=8 updates=600]
The hand-written graphs of reach.py and the best found graph of each problem under other learning rules, one change at a time. floor: the loss that label noise alone forces (computed from the hidden mechanism). practice=1: the same rules on
practised mechanisms, for the 16 best graphs of each problem in the atlas (is a rule better for everybody, or only for what I wrote by hand?). Nothing here reaches a learner or a claim."""
import json
import math
import sys
import time

import torch

from swm2.v3gpu import contract, graph as G, lab as LAB, records as RD, teach as T, worlds as W
from reach import HAND

RULES = {"as it is (lr .01, decay .5)": {}, "decay .1": dict(wd=0.1), "decay .02": dict(wd=0.02), "decay 0": dict(wd=0.0), "lr .003": dict(lr=0.003), "lr .03": dict(lr=0.03), "lr .03, decay .1": dict(lr=0.03, wd=0.1), "lr .03, decay .02": dict(lr=0.03, wd=0.02),
         "lr .1, decay .02": dict(lr=0.1, wd=0.02), "start x2, decay .02": dict(scale=2.0, wd=0.02), "start x3, decay .02": dict(scale=3.0, wd=0.02)}


def floor(w, J):
    """Mean loss of the true mechanism with the true share of noise"""
    true = w.names.gather(1, (w.score(J.X[..., :W.CH])[..., None] > w.cut[:, None]).sum(2))
    p = torch.where(true == J.y, 1 - w.noise[:, None] + (w.noise / w.k)[:, None], (w.noise / w.k)[:, None])
    return -p.clamp(min=1e-9).log().mean(1)


if __name__ == "__main__":
    contract.check()
    name, atlas, kw = sys.argv[1], sys.argv[3], dict(a.split("=", 1) for a in sys.argv[4:])
    pieces, E, u, practice, t0 = int(kw.get("pieces", 2)), int(kw.get("starts", 8)), int(kw.get("updates", 600)), bool(int(kw.get("practice", 0))), time.time()
    print("card", RD.cap(float(kw.get("gb", 5))), "GB", flush=True)
    texts = RD.load(f"v3_atlas_{atlas}_graphs")
    found, rows, part = G.parse(texts).to("cuda"), [], "practice" if practice else "new"
    for q in range(pieces):
        d = RD.load(f"v3_atlas_{atlas}_{part}_{q}")
        key, w, env, _ = T.problems(f"atlas 0 {part} {q}", len(d["held"]), W.TRAIN if practice else W.DEVELOP, most=2048)
        assert torch.equal(w.fam.cpu(), d["fam"])
        P, J = w.B, W.Judge(w, 512)
        fl = floor(w, J)
        if practice:
            g, S = found.pick(d["held"].topk(16, 1).indices.cuda()[:, :, None].expand(-1, -1, E).flatten()), 16
        else:
            both, S = G.Graphs.cat([G.parse([t for b in range(P) for t in HAND[w.name(b)]]).to("cuda"), found.pick(d["held"].argmax(1).cuda())]), 3
            g = both.pick(torch.stack([torch.arange(P) * 2, torch.arange(P) * 2 + 1, torch.arange(P) + 2 * P], 1).cuda()[:, :, None].expand(-1, -1, E).flatten())
        N, prob, out = LAB.Notes(env, 2048, key, LAB.Plan(updates=u, batch=128)), torch.arange(P, device="cuda").repeat_interleave(S * E), {}
        for r, v in RULES.items():
            h, l = torch.zeros(len(g), device="cuda"), torch.zeros(len(g), device="cuda")
            for i, c in LAB.train(g, prob, N.X, N.y, N.w, env.classes, key, "trial 0", u, 128, rule=v):
                h[i] = LAB.said_by(c, N.Xh).gather(2, N.yh[prob[i]][..., None])[..., 0].mean(1).nan_to_num(-9.0)
                l[i] = -LAB.said_by(c, J.X).gather(2, J.y[prob[i]][..., None])[..., 0].mean(1).nan_to_num(-9.0)
            h, l = h.view(P, S, E), l.view(P, S, E)
            out[r] = dict(typical=l.median(2).values.cpu(), chosen=l.gather(2, h.argmax(2)[..., None])[..., 0].cpu(), best=l.flatten(1).gather(1, h.flatten(1).argmax(1)[:, None])[:, 0].cpu())
        print("piece", q, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
        for b in range(P):
            rows.append(dict(family=w.name(b), floor=round(float(fl[b]), 4), even=round(math.log(int(env.k[b])), 4), **{f"{r}, {k}": v[k][b].tolist() for r, v in out.items() for k in v}))
    m, res = lambda v: round(sum(v) / max(1, len(v)), 3), {}
    for f in ("all",) + tuple(W.TRAIN if practice else W.DEVELOP):
        x = [r for r in rows if f in ("all", r["family"])]
        if not x:
            continue
        cols = lambda r, k: m([y[f"{r}, {k}"] for y in x]) if k == "best" else [m([y[f"{r}, {k}"][i] for y in x]) for i in range(len(x[0][f"{r}, {k}"]))]
        res[f] = dict(n=len(x), floor=m([y["floor"] for y in x]), even=m([y["even"] for y in x]), rules={r: dict(best=cols(r, "best")) | ({} if practice else dict(typical=cols(r, "typical"), chosen=cols(r, "chosen"))) for r in RULES})
        print(f, res[f]["n"], "floor", res[f]["floor"], "even", res[f]["even"], flush=True)
        for r, v in res[f]["rules"].items():
            print("   ", r.ljust(30), json.dumps(v), flush=True)
    RD.save(f"v3_why_{name}", dict(atlas=atlas, part=part, starts=E, updates=u, by_family=res, complete=True))
