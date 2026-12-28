"""Outcomes of trained children: every graph of a list on many problems. python trained.py NAME SEED CHOICE [rows=128 updates=150 judged=256 practice=3072 m=24 B=8]
A trial trains on seven eighths of the rows and is scored on the rest (that is what an investigator sees). A deployment is a fresh learner with other starting weights, trained on all rows and judged on private ones.
  judged     the problems of evidence.py, known and new mechanisms, with all graphs of the library and the usual shapes: held score of the trial, private answers of the deployment, solve score
  practice   problems of known mechanisms with ``m`` graphs each: half of the library, a quarter of such graphs partly rewritten, the rest by chance. Losses only,
             of the learner of the trial.
Written in pieces; an interrupted run goes on."""
import json
import os
import sys
import time

import torch

from swm2.v3gpu import contract, graph as G, keyed as KE, learn as LE, records as RD, rivals as RV, solve as SO, teach as T, worlds as W
from read import Library


def both(g, prob, env, J, key, n, ups, name, rule=None, once=False):
    """Trial and deployment of the graphs g [N] of the problems ``prob`` -> held score [N] of the trial, private log probabilities [N, q] of the deployment, solve score [N], operations of one training [N].
    ``once``: no deployment; the private rows judge the learner of the trial."""
    B, N = env.B, len(g)
    X, y, on = env.rows(torch.full((B,), n, device="cuda"))
    back = (KE.uniform(key, "held back", n).argsort(1).argsort(1) < n // 8).float()
    out = []
    for what, w in (("trial", 1.0 - back), ("deployment", torch.ones_like(back))):
        r = LE.rule(N, "cuda", **{**RV.RULE, **(rule or {})})
        c = LE.start(g, prob, B, env.classes, KE.sub(KE.mix(key + KE.phase((name, what))), N // B), r, what)
        c.learn(X, y, w, r, ups)
        if what == "trial":
            out.append(-(c.nll(X, y) * back[prob]).sum(1) / (n // 8))
            if once:
                out += [-c.nll(J.X, J.y), c.work]
                break
        else:
            out += [-c.nll(J.X, J.y), c.work]
    s = []
    for j in torch.arange(N, device="cuda").split(512):
        s.append(SO.Fit(g.pick(j), prob[j], X, y, on, env.classes, KE.sub(KE.mix(key + KE.phase((name, "solve"))), N // B)[j], "solve", J.X[:, :0]).score)
    return out[0], out[1], torch.cat(s), out[2]


if __name__ == "__main__":
    contract.check()
    name, seed, lib, kw = sys.argv[1], int(sys.argv[2]), Library(sys.argv[3]), {k: int(v) for k, v in (a.split("=", 1) for a in sys.argv[4:])}
    n, ups, judged, practice, m, B = (kw.get(k, v) for k, v in (("rows", 128), ("updates", 150), ("judged", 256), ("practice", 3072), ("m", 24), ("B", 8)))
    print("card", RD.cap(6), "GB", flush=True)
    us, texts = RV.usual().to("cuda"), [G.canon(lib.graphs.text(i)) for i in range(len(lib.graphs))]
    new = [i for i in range(len(us)) if G.canon(us.text(i)) not in texts]
    g = G.Graphs.cat([lib.graphs, us.pick(torch.tensor(new, device="cuda"))])
    M, half = len(g), f"v3_{name}_half"
    st = RD.load(half) if os.path.exists(f"{RD.RUNS}/{half}.pt") else dict(judged={}, practice=[], at=[0, 0])
    t0 = time.time()
    for part, fams in (("known", W.TRAIN), ("new", W.DEVELOP)):
        for i in range(judged // 128):
            key, w, env, _ = T.problems(f"evidence 1 {i}", 128, fams, most=max(128, n))
            J = W.Judge(w, 256)
            for a in range(0, 128, B):
                tag = f"{part} {i * 128 + a}"
                if tag in st["judged"]:
                    continue
                j = torch.arange(a, a + B, device="cuda")
                e = env.pick(j)
                jd = type("J", (), dict(X=J.X[j], y=J.y[j]))
                h, p, s, k = both(g.pick(torch.arange(M, device="cuda").repeat(B)), torch.arange(B, device="cuda").repeat_interleave(M), e, jd, key[j], n, ups, "judged")
                st["judged"][tag] = dict(held=h.view(B, M).cpu(), said=p.view(B, M, -1).half().cpu(), score=s.view(B, M).cpu(), work=k.view(B, M)[0].cpu(), fam=w.fam[j].cpu(), k=env.k[j].cpu())
                if a % 32 == 32 - B:
                    RD.keep(half, st)
                    v = [st["judged"][x] for x in st["judged"] if x.startswith(part)]
                    print(tag, "mean", round(float(torch.cat([-x["said"].float().mean(2) for x in v]).mean()), 4), round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    PB = 48
    while len(st["practice"]) * PB < practice:
        b = len(st["practice"])
        key, w, env, judge = T.problems(f"trained {seed} {b}", PB, W.TRAIN, q=128, most=max(128, n))
        c = lib.draw(key, m)
        h, p, s, k = both(c, torch.arange(PB, device="cuda").repeat_interleave(m), env, judge, key, n, ups, "practice", once=True)
        st["practice"].append(dict(graphs={f: getattr(c, f).cpu() for f in G.Graphs.F}, held=h.view(PB, m).cpu(), loss=-p.mean(1).view(PB, m).cpu(), score=s.view(PB, m).cpu(), seed=f"trained {seed} {b}"))
        if b % 8 == 7:
            RD.keep(half, st)
            print("practice", (b + 1) * PB, "problems", round(time.time() - t0), "s", flush=True)
    RD.keep(f"v3_trained_{name}", dict(judged=st["judged"], practice=st["practice"], graphs=[g.text(i) for i in range(M)], rows=n, updates=ups, m=m, PB=PB))
    RD.save(f"v3_trained_{name}", dict(choice=sys.argv[3], rows=n, updates=ups, judged=judged, practice=practice, m=m, graphs=M, seconds=round(time.time() - t0), complete=True))
    os.remove(f"{RD.RUNS}/{half}.pt")
