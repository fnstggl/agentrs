"""PRIVILEGED DIAGNOSTIC: does the right graph learn if it may start often enough? python hits.py NAME 0 ATLAS [pieces=2 starts=256 sizes=2 learn=2.0.1.1.0.1]
The hand-written graphs of reach.py and the best found graph of each new problem of the atlas, from ``starts`` random starts of two sizes (as usual, three times as large), 150 updates under the tuned rule. Of the first 1, 8, 64, .. starts
the one with the best held score is trained again FROM THE SAME RANDOM START for 1000 updates on the rows that train, private judge. Nothing here reaches a learner or a claim."""
import json
import sys
import time

import torch

from swm2.v3gpu import contract, graph as G, keyed as KE, lab as LAB, learn as LE, records as RD, teach as T, worlds as W
from reach import HAND
from why import floor

if __name__ == "__main__":
    contract.check()
    name, atlas, kw = sys.argv[1], sys.argv[3], dict(a.split("=", 1) for a in sys.argv[4:])
    pieces, E, t0, S = int(kw.get("pieces", 2)), int(kw.get("starts", 256)), time.time(), 3
    many, sizes = [e for e in (1, 8, 64, 256, 1024) if e <= E], {"usual size": 1, "three times": 3}
    sizes = dict(list(sizes.items())[:int(kw.get("sizes", 2))])
    print("card", RD.cap(float(kw.get("gb", 5))), "GB", flush=True)
    found, rows = G.parse(RD.load(f"v3_atlas_{atlas}_graphs")).to("cuda"), []
    for q in range(pieces):
        d = RD.load(f"v3_atlas_{atlas}_new_{q}")
        key, w, env, _ = T.problems(f"atlas 0 new {q}", len(d["held"]), W.DEVELOP, most=2048)
        assert torch.equal(w.fam.cpu(), d["fam"])
        P, J, N = w.B, W.Judge(w, 512), LAB.Notes(env, 2048, key, LAB.Plan())
        both = G.Graphs.cat([G.parse([t for b in range(P) for t in HAND[w.name(b)]]).to("cuda"), found.pick(d["held"].argmax(1).cuda())])
        which = torch.stack([torch.arange(P) * 2, torch.arange(P) * 2 + 1, torch.arange(P) + 2 * P], 1).cuda()
        fl, out = floor(w, J), {}
        for size, step in sizes.items():
            own = list(LAB.learning(kw.get("learn", "2.0.1.1.0.1")))
            genes = torch.tensor(own[:2] + [step] + own[3:], device="cuda")
            h = torch.zeros(P * S * E, device="cuda")

            def train(i, updates, phase):
                b, s = i // (S * E), i // E % S
                r = LAB.ruled(genes.expand(len(i), -1))
                c = LE.start(both.pick(which[b, s]), b, P, env.classes, KE.mix(key[b] + 7919 * (i % (S * E)) + 17), r, "lab")
                c.learn(N.X, N.y, N.w, r, updates, batch=128, key=KE.mix(key + phase))
                return c, b
            for i in torch.arange(P * S * E, device="cuda").split(1536):
                c, b = train(i, 150, 1)
                h[i] = LAB.said_by(c, N.Xh, 128).gather(2, N.yh[b][..., None])[..., 0].mean(1).nan_to_num(-30.0)
            h = h.view(P, S, E)
            for e in many:
                k = h[..., :e].argmax(2)
                i = (torch.arange(P * S, device="cuda") * E + k.flatten())
                c, b = train(i, 1000, 2)
                l = -LAB.said_by(c, J.X, 128).gather(2, J.y[b][..., None])[..., 0].mean(1).nan_to_num(-30.0)
                out[f"{size}, {e}"] = l.view(P, S).cpu()
        print("piece", q, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
        rows += [dict(family=w.name(b), floor=float(fl[b]), **{k: v[b].tolist() for k, v in out.items()}) for b in range(P)]
    m, res = lambda v: round(sum(v) / max(1, len(v)), 3), {}
    for f in ("all",) + tuple(W.DEVELOP):
        x = [r for r in rows if f in ("all", r["family"])]
        res[f] = dict(n=len(x), floor=m([r["floor"] for r in x]), **{k: dict(zip(("hand 1", "hand 2", "found"), (m([r[k][i] for r in x]) for i in range(3)))) for k in rows[0] if "," in k})
        print(f, len(x), "floor", res[f]["floor"], flush=True)
        for k, v in res[f].items():
            if "," in k:
                print("   ", k.ljust(20), json.dumps(v), flush=True)
    RD.save(f"v3_hits_{name}", dict(atlas=atlas, starts=E, learn=kw.get("learn", "2.0.1.1.0.1"), by_family=res, complete=True))
