"""How much could ANY reader still win on the same paid rows? For operations of the practised kind the experience's own distribution is the right prior, so ever longer lists approach the best possible reading.
python ceiling.py NAME [seed=44 problems=64 most=16777216 trusts=.35,.5,.7,1]      practice problems only (the rivals' tuning set), chance rows, the common decoder (inventor.decode)
The list is drawn piece by piece from the same distribution; 2048 functions are kept as an unbiased draw by weight (ordinary.drawn; the first run kept the LIKELIEST 2048, a lucky tail when labels are few). Loss at 24 and 48 labels for every length of the list and every trust"""
import json
import math
import sys
import time

import torch

from swm2.v3gpu import contract, inventor as I, records as RD
import evidence
import invent as V
import ordinary as O

contract.check()
name, kw = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
print("card", RD.cap(float(kw.get("gb", 5))), "GB", flush=True)
B, most, TR, AT, t0, piece = int(kw.get("problems", 64)), int(kw.get("most", 2 ** 24)), [float(x) for x in kw.get("trusts", ".35,.5,.7,1").split(",")], (8, 24, 48), time.time(), 65536
D = V.seen_by(V.problems(int(kw.get("seed", 44)), kw.get("kind", "waves"), int(kw.get("stored", 128)), 256))
D = type(D)(**{k: v[:B] for k, v in vars(D).items()})
b, KEEP, S = O.rows(D, torch.arange(48, device="cuda").expand(B, -1)), 2048, len(TR) * len(AT)
g = torch.Generator("cuda").manual_seed(17)
keys, top, said, res, n = torch.full((B, S, KEEP + 1), -torch.inf, device="cuda"), torch.full((B, S, KEEP + 1), -torch.inf, device="cuda"), torch.zeros(B, S, KEEP + 1, 256, dtype=torch.half, device="cuda"), {}, 0
loss = lambda p: -p.mean(1)
with torch.no_grad():
    while n < most:
        lib = O.Lib(piece, torch.Generator("cuda").manual_seed(910000 + n // piece))
        E = O.proof(lib, piece, b).cumsum(2)[:, :, [m - 1 for m in AT]]                      # [B, piece, 3]
        E = (E[:, :, None] * torch.tensor(TR, device="cuda")[None, None, :, None]).flatten(2).transpose(1, 2)      # [B, S, piece]
        key, h = (E + O.gumbel(E.shape, g)).topk(min(KEEP + 1, piece), 2)
        v = E.gather(2, h)
        for s in range(S):
            q = O.true(I.decode(lib.own(D.z, h[:, s]), D.asked, D.k), D.asked_y)             # [B, 256, Q]
            k, j = torch.cat([keys[:, s], key[:, s]], 1).topk(KEEP + 1, 1)
            w = torch.cat([top[:, s], v[:, s]], 1)
            said[:, s] = torch.cat([said[:, s], q.half()], 1).gather(1, j[..., None].expand(-1, -1, 256))
            keys[:, s], top[:, s] = k, w.gather(1, j)
        n += piece
        if math.log2(n).is_integer():
            res[n] = {}
            for s in range(S):
                a = top[:, s, :KEEP]
                a = a - torch.log(-torch.expm1(-torch.exp(a - keys[:, s, KEEP:])))
                l = loss(torch.logsumexp(said[:, s, :KEEP].float() + torch.log_softmax(a, 1)[..., None], 1))
                res[n][f"trust {TR[s // len(AT)]}, {AT[s % len(AT)]}"] = l
                eff = 1 / torch.softmax(a, 1).square().sum(1)
                res[n][f"effective functions, trust {TR[s // len(AT)]}, {AT[s % len(AT)]}"] = eff
            print(n, round(time.time() - t0), "s", {k: round(float(v.mean()), 3) for k, v in res[n].items() if k.startswith("trust")}, "effective", {k[21:]: round(float(v.median()), 1) for k, v in res[n].items() if k.startswith("eff")}, flush=True)
    p = O.process(D, b, .8, 1., AT)
    gp = {m: loss(p[m].gather(2, D.asked_y[..., None])[..., 0]) for m in AT}
    mix = {}
first, last = min(res), max(res)
over = {}
for m in AT:
    best = {k: min(TR, key=lambda t: float(res[k][f"trust {t}, {m}"].mean())) for k in (first, last)}
    a, z = (res[k][f"trust {best[k]}, {m}"] for k in (first, last))
    over[f"{last} over {first}, {m}"], over[f"{last} over process, {m}"] = evidence.pair(a, z, 16), evidence.pair(gp[m], z, 16)
    print(m, "best trust", best, "process", round(float(gp[m].mean()), 3), over[f"{last} over {first}, {m}"], over[f"{last} over process, {m}"], flush=True)
RD.save(f"v3_ceiling_{name}", dict(problems=B, trusts=TR, loss={n: {k: round(float(v.mean()), 4) for k, v in r.items()} for n, r in res.items()}, process={m: round(float(v.mean()), 4) for m, v in gp.items()}, over=over, complete=True))
