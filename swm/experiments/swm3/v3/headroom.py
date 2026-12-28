"""How much a better choice of structure could bring, by number of labelled rows: python headroom.py NAME SEED [m=128 B=24 batches=4]
Every problem (known and new mechanisms) trains the nine usual shapes and ``m`` chance graphs of the language, each a fresh learner under the ordinary rule. Chosen by a third of its own rows (what a
searcher can do), by the answers to other independent rows (an upper bound nobody can reach, half of the judge's rows; judged on the other half), or mixed by the likelihood of the held-back rows."""
import json
import sys

import torch

from swm2.v3gpu import contract, episode as E, graph as G, keyed as KE, learn as LE, records as RD, rivals as RV, teach as T, worlds as W

if __name__ == "__main__":
    contract.check()
    name, seed, kw = sys.argv[1], int(sys.argv[2]), dict(a.split("=", 1) for a in sys.argv[3:])
    m, B, batches = int(kw.get("m", 128)), int(kw.get("B", 24)), int(kw.get("batches", 4))
    print("card", RD.cap(6), "GB", flush=True)
    out, u = [], len(RV.USUAL)
    for part, fam in (("known", W.TRAIN), ("new", W.DEVELOP)):
        for n in (8, 16, 32, 64, 128):
            rows = []
            for i in range(batches):
                key, w, env, _ = T.problems(f"headroom {seed} {part} {i}", B, fam)
                J = W.Judge(w, 512, "headroom judge")
                nn = torch.full((B,), n, device=env.dev)
                X, y, on = env.rows(nn)
                us, ch = RV.usual().to(env.dev), G.randomly(KE.sub(key, m), name="search")
                g = G.Graphs.cat([G.Graphs.cat([us, ch.pick(torch.arange(b * m, (b + 1) * m, device=env.dev))]) for b in range(B)])
                M = u + m
                prob = torch.arange(B, device=env.dev).repeat_interleave(M)
                back = (KE.uniform(key, "held back", X.shape[1]).masked_fill(~on, 2.0).argsort(1).argsort(1) < max(2, n // 3)) & on
                r, plan = LE.rule(len(g), env.dev, **RV.RULE), G.Plan(g, prob, B)
                lost = []
                with torch.no_grad():
                    for keep in (on & ~back, on):
                        c = LE.start(g, prob, B, env.classes, KE.sub(key, M), r, "headroom", plan=plan)
                        c.learn(X, y, keep.float(), r, 96)
                        lost.append(c)
                    held = torch.nan_to_num((lost[0].nll(X, y) * back[prob]).sum(1) / back[prob].sum(1), nan=9.0).view(B, M)
                    lp = torch.nan_to_num(lost[1].logp(J.X), nan=-9.0)
                    ask = -lp.gather(2, J.y[prob][..., None])[..., 0].view(B, M, -1).clamp(max=9)
                    judge, other = ask[..., :256].mean(2), ask[..., 256:].mean(2)
                    mix = torch.log_softmax(-held * back.sum(1)[:, None], 1)
                    P = torch.logsumexp(mix[..., None] - ask[..., :256], 1)
                pick = lambda s: judge.gather(1, s.argmin(1, keepdim=True))[:, 0]
                rows.append(dict(chance=torch.log(env.k.float()), dense=judge[:, 0], linear=judge[:, u - 1], usual=pick(held.clone().index_fill_(1, torch.arange(u, M, device=env.dev), 99)), chosen=pick(held), mixed=-P.mean(1),
                                 **{"best usual": pick(other.clone().index_fill_(1, torch.arange(u, M, device=env.dev), 99)), "best": pick(other), "mean chance graph": judge[:, u:].clamp(max=3).mean(1)}, fam=w.fam.float()))
            d = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
            row = dict(part=part, n=n, problems=len(d["fam"]), **{k: round(float(v.mean()), 4) for k, v in d.items() if k != "fam"},
                       families={f: {k: round(float(d[k][d["fam"] == j].mean()), 3) for k in ("chance", "dense", "chosen", "best")} for j, f in enumerate(fam) if (d["fam"] == j).any()})
            out.append(row)
            print(json.dumps(row), flush=True)
    RD.save(f"v3_headroom_{name}", dict(rows=out, m=m, complete=True))
