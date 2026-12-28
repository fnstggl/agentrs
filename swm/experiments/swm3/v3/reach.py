"""PRIVILEGED DIAGNOSTIC: is the right graph missing, or does it not learn? python reach.py NAME 0 ATLAS [pieces=4 starts=16 updates=150,600,2400]
On the new problems of an atlas (atlas.py: 768 graphs, each trained once with 150 updates) further graphs are trained: solutions written by hand by Claude from the known text of the DEVELOPMENT mechanisms, and the best found graph of each problem.
Every graph from ``starts`` starting points. The hand-written graphs never reach a learner, a memory or a claim; sealed mechanisms are not touched. Reported a family: private loss of a typical start (median), of the start with the best
held score, of the best found graph under the same treatment, of the best of 768 in the atlas."""
import json
import sys
import time

import torch

from swm2.v3gpu import contract, graph as G, lab as LAB, records as RD, teach as T, worlds as W

one = lambda *n: json.dumps(dict(nodes=[list(x) for x in n], rounds=1))
HAND = {
    "twohop": [one(("flat", "x", 0), ("pos", 0), ("lin", "x", 0), ("add", "n2", "n1"), ("match", "n0", "n3"), ("read", "n4", "x"), ("lin", "n5", 1), ("lin", "x", 2), ("match", "n6", "n7"), ("read", "n8", "x"), ("mean", "n9"), ("lin", "n10", 3)),
               one(("flat", "x", 0), ("lin", "x", 0), ("match", "n0", "n1"), ("read", "n2", "x"), ("lin", "n3", 1), ("lin", "x", 2), ("match", "n4", "n5"), ("read", "n6", "x"), ("mean", "n7"))],
    "select": [one(("const", 0), ("lin", "x", 0), ("match", "n0", "n1"), ("read", "n2", "x"), ("mean", "n3")),
               one(("const", 0), ("lin", "x", 0), ("match", "n0", "n1"), ("read", "n2", "x"), ("mean", "n3"), ("lin", "n4", 1), ("tanh", "n5"))],
    "order": [one(("const", 0), ("lin", "x", 0), ("match", "n0", "n1"), ("pos", 0), ("read", "n2", "n3"), ("const", 1), ("match", "n5", "n1"), ("read", "n6", "n3"), ("lin", "n7", 1), ("add", "n4", "n8"), ("mean", "n9")),
              one(("const", 0), ("lin", "x", 0), ("match", "n0", "n1"), ("pos", 0), ("read", "n2", "n3"), ("lin", "x", 1), ("match", "n0", "n5"), ("read", "n6", "n3"), ("lin", "n7", 2), ("add", "n4", "n8"), ("mean", "n9"))],
    "waves": [one(("flat", "x", 0), ("sin", "n0")), one(("flat", "x", 0), ("sin", "n0"), ("lin", "n1", 0), ("tanh", "n2"))]}

if __name__ == "__main__":
    contract.check()
    name, atlas, kw = sys.argv[1], sys.argv[3], dict(a.split("=", 1) for a in sys.argv[4:])
    pieces, E, ups, t0 = int(kw.get("pieces", 4)), int(kw.get("starts", 16)), [int(u) for u in kw.get("updates", "150,600,2400").split(",")], time.time()
    print("card", RD.cap(float(kw.get("gb", 5))), "GB", flush=True)
    texts = RD.load(f"v3_atlas_{atlas}_graphs")
    found, rows = G.parse(texts).to("cuda"), []
    for q in range(pieces):
        d = RD.load(f"v3_atlas_{atlas}_new_{q}")
        key, w, env, _ = T.problems(f"atlas 0 new {q}", len(d["held"]), W.DEVELOP, most=2048)
        assert torch.equal(w.fam.cpu(), d["fam"])
        P, J, best = w.B, W.Judge(w, 512), d["held"].argmax(1).cuda()
        hand = G.parse([t for b in range(P) for t in HAND[w.name(b)]]).to("cuda")
        both = G.Graphs.cat([hand, found.pick(best)])
        which = torch.stack([torch.arange(P) * 2, torch.arange(P) * 2 + 1, torch.arange(P) + 2 * P], 1).cuda()          # [P, 3]
        g = both.pick(which[:, :, None].expand(-1, -1, E).flatten())
        none = torch.full((P, 3 * E), -1, device="cuda")
        atl = d["loss"].gather(1, d["held"].argmax(1)[:, None])[:, 0]
        out = {}
        for u in ups:
            N = LAB.Notes(env, 2048, key, LAB.Plan(updates=u, batch=128, chunk=1536))
            LAB.attempt(N, g, none, none * 0, 0, J)
            h, l = N.held.view(P, 3, E), N.loss.view(P, 3, E)
            out[u] = dict(typical=l.median(2).values.cpu(), chosen=l.gather(2, h.argmax(2)[..., None])[..., 0].cpu())
            print("piece", q, "updates", u, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
        for b in range(P):
            rows.append(dict(family=w.name(b), even=round(float(torch.log(env.k[b].float())), 4), noise=round(float(w.noise[b]), 2), atlas=round(float(atl[b]), 4),
                             **{f"{k} {u}": [round(float(x), 4) for x in v[b]] for u, o in out.items() for k, v in o.items()}))
    res = {}
    for f in W.DEVELOP:
        r = [x for x in rows if x["family"] == f]
        m = lambda v: round(sum(v) / max(1, len(v)), 3)
        res[f] = dict(n=len(r), even=m([x["even"] for x in r]), atlas=m([x["atlas"] for x in r]), **{k: dict(zip(("hand 1", "hand 2", "found"), (m([x[k][i] for x in r]) for i in range(3)))) for k in (f"{a} {u}" for u in ups for a in ("typical", "chosen"))})
        print(f, json.dumps(res[f]), flush=True)
    RD.save(f"v3_reach_{name}", dict(atlas=atlas, starts=E, updates=ups, by_family=res, rows=rows, complete=True))
