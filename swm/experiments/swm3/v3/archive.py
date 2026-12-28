"""Search on practice problems, written down once: python archive.py NAME SEED [shards=100 B=32 m=48 again=24 turns=2 top=24]
For every problem ``m`` chance graphs of the language, then ``turns`` times ``again`` chance rewrites of parts of the best quarter: each a fresh learner under the ordinary rule at 32 and at 128 rows, scored
on 256 other rows of the practice problem. Nothing written by Claude is among the candidates. All fits are charged (``work``): what learns from this archive has paid for it."""
import os
import sys
import time

import torch

from swm2.v3gpu import contract, episode as E, graph as G, keyed as KE, learn as LE, records as RD, rivals as RV, teach as T, worlds as W

SIZES = (32, 128)


def losses(env, J, g, key, updates=96):
    """[B, m, sizes] private losses of fresh learners, and their work"""
    B, m = env.B, len(g) // env.B
    prob, out, work = torch.arange(B, device=env.dev).repeat_interleave(m), [], 0.0
    plan = G.Plan(g, prob, B)
    r = LE.rule(len(g), env.dev, **RV.RULE)
    for n in SIZES:
        X, y, on = env.rows(torch.full((B,), n, device=env.dev))
        c = LE.start(g, prob, B, env.classes, KE.sub(key, m), r, "archive", plan=plan)
        c.learn(X, y, on.float(), r, updates)
        out.append(torch.nan_to_num(J.loss(c.logp(J.X), prob), nan=9.0).view(B, m))
        work += float(c.work.sum()) / E.M
    return torch.stack(out, -1), work


@torch.no_grad()
def shard(seed, B, m, again, turns, top):
    key, w, env, J = T.problems(seed, B, W.TRAIN, q=256)
    g = G.randomly(KE.sub(key, m), name="archive")
    l, work = losses(env, J, g, key)
    M = m
    for t in range(turns):
        good = (l.mean(-1)).argsort(1)[:, :max(again // 4, 1)].repeat(1, 4)[:, :again]
        base = g.pick((torch.arange(B, device=env.dev)[:, None] * M + good).flatten())
        k = KE.sub(key, again)
        cut = (KE.uniform(k, ("cut", t)) * (base.op > 0).sum(1)).long()
        h = G.randomly(k, name=f"again {t}", base=base, cut=cut)
        l2, w2 = losses(env, J, h, KE.mix(key + KE.phase(("again", t))))
        a = lambda f, g_, n_: getattr(g_, f).view(B, n_, -1)
        g = G.Graphs(**{f: torch.cat([a(f, g, M), a(f, h, again)], 1).flatten(0, 1).view(B * (M + again), *getattr(g, f).shape[1:]) for f in G.Graphs.F})
        l, M, work = torch.cat([l, l2], 1), M + again, work + w2
    keep = torch.cat([l[..., 0].argsort(1)[:, :top // 2], l[..., 1].argsort(1)[:, :top // 2]], 1)      # the best at either size (some twice)
    i = (torch.arange(B, device=env.dev)[:, None] * M + keep).flatten()
    return dict(seed=seed, fam=w.fam.cpu(), graphs={f: getattr(g.pick(i), f).to(torch.int16).cpu() for f in G.Graphs.F}, loss=l.gather(1, keep[..., None].expand(-1, -1, 2)).cpu(), first=l[:, :m].mean(1).cpu(), best_first=l[:, :m].amin(1).cpu(), work=work)


if __name__ == "__main__":
    contract.check()
    name, seed, kw = sys.argv[1], int(sys.argv[2]), {k: int(v) for k, v in (a.split("=", 1) for a in sys.argv[3:])}
    shards, B, m, again, turns, top = (kw.get(k, v) for k, v in (("shards", 100), ("B", 32), ("m", 48), ("again", 24), ("turns", 2), ("top", 24)))
    print("card", RD.cap(6), "GB", flush=True)
    t0, work, best = time.time(), 0.0, []
    for i in range(shards):
        f = f"v3_archive_{name}_{seed}_{i}"
        if not os.path.exists(f"{RD.RUNS}/{f}.pt"):
            RD.keep(f, shard(f"archive {name} {seed} {i}", B, m, again, turns, top))
        d = RD.load(f)
        work += d["work"]
        best.append(torch.stack([d["first"].mean(0), d["best_first"].mean(0), d["loss"].amin(1).mean(0)]))
        if i % 10 == 9 or i < 2:
            print(i + 1, "mean of chance, best of chance, best after rewriting (32 rows, 128 rows)", [[round(float(x), 3) for x in v] for v in torch.stack(best).mean(0)], round(time.time() - t0), "s", flush=True)
    RD.save(f"v3_archive_{name}", dict(seed=seed, shards=shards, B=B, problems=shards * B, fits=shards * B * (m + again * turns) * len(SIZES), work=work, table=torch.stack(best).mean(0).tolist(), complete=True))
