"""The strongest fixed set of graphs: what a prior alone can do when children are solved.
python portfolio.py NAME SEED ARCHIVE [pool=640 practice=192 size=64]
Candidates: usual shapes, and graphs that a long search had found best on single practice problems. On other practice problems all are solved with ordinary starts at 8, 32 and 128 rows, and sets are built greedily: next comes
the graph that lowers the mean private loss of the mixture most (weights by leave-one-out scores, as everywhere). One set for all numbers of rows ("one for all") and one for each. Judged on the problems of
evidence.py (known and new mechanisms) beside the first 8 or 64 chance graphs."""
import json
import random
import sys
from types import SimpleNamespace

import torch

from swm2.v3gpu import contract, episode as E, graph as G, keyed as KE, records as RD, rivals as RV, solve as SO, teach as T, worlds as W
from train import Archive
from evidence import pair

ROWS, SIZES = (8, 32, 128), (1, 4, 8, 16, 32, 64)


@torch.no_grad()
def table(g, env, judge, key, n, block=48):
    """Every graph on every problem -> log probability of the truth [B, M, q], leave-one-out score [B, M]."""
    B, M, dev = env.B, len(g), env.dev
    X, y, on = env.rows(torch.full((B,), n, device=dev))
    a, s = [], []
    for j in torch.arange(M, device=dev).split(block):
        m, prob = len(j), torch.arange(B, device=dev).repeat_interleave(len(j))
        f = SO.Fit(g.pick(j.repeat(B)), prob, X, y, on, env.classes, KE.sub(KE.mix(key + KE.phase(("portfolio", int(j[0])))), m), "portfolio", judge.X)
        a.append(f.said.gather(2, judge.y[prob][..., None])[..., 0].view(B, m, -1))
        s.append(f.score.view(B, m))
    return torch.cat(a, 1), torch.cat(s, 1)


def mixed(a, s, n):
    return -torch.logsumexp(torch.log_softmax(SO.SURE * n * s, 1)[..., None] + a, 1).mean(1)


def greedy(tabs, size):
    """``tabs``: [(a, s, n)]. Sets that serve all of them: the order in which graphs are taken, and the mean loss after each."""
    M, got, out = tabs[0][0].shape[1], [], []
    state = [(torch.full_like(a[:, 0], -1e9), torch.full_like(s[:, 0], -1e9)) for a, s, _ in tabs]
    for _ in range(size):
        cost = 0
        for (a, s, n), (num, den) in zip(tabs, state):
            w = SO.SURE * n * s
            top = torch.logaddexp(num[:, None], w[..., None] + a) - torch.logaddexp(den[:, None], w)[..., None]
            cost = cost - top.mean((0, 2)) / len(tabs)
        if got:
            cost[torch.tensor(got, device=cost.device)] = 1e9
        k = int(cost.argmin())
        got.append(k)
        out.append(float(cost[k]))
        state = [(torch.logaddexp(num, SO.SURE * n * s[:, k, None] + a[:, k]), torch.logaddexp(den, SO.SURE * n * s[:, k])) for (a, s, n), (num, den) in zip(tabs, state)]
    return got, out


if __name__ == "__main__":
    contract.check()
    name, seed, arch, kw = sys.argv[1], int(sys.argv[2]), sys.argv[3], {k: int(v) for k, v in (a.split("=", 1) for a in sys.argv[4:])}
    pool, practice, size = (kw.get(k, v) for k, v in (("pool", 640), ("practice", 192), ("size", 64)))
    print("card", RD.cap(8), "GB", flush=True)
    A, u = Archive(arch), RV.usual().to("cuda")
    i = torch.tensor(random.Random(seed).sample(range(len(A.key)), pool - len(u)), device="cuda")
    best = A.loss[i].mean(2).argmin(1) if A.loss.dim() == 3 else A.loss[i].argmin(1)
    g = G.Graphs.cat([u, G.Graphs(**{f: v[i * A.m + best].long() for f, v in A.graphs.items()})])
    tabs = {}
    for n in ROWS:
        rows = []
        for b in range(practice // 24):
            key, w, env, _ = T.problems(f"portfolio {seed} {n} {b}", 24, W.TRAIN)
            rows.append(table(g, env, W.Judge(w, 128), key, n))
        tabs[n] = (torch.cat([r[0] for r in rows]), torch.cat([r[1] for r in rows]), n)
        print(n, "rows: best single", round(float(-tabs[n][0].mean((0, 2)).max()), 4), "all together", round(float(mixed(*tabs[n]).mean()), 4), flush=True)
    sets = {"one for all": greedy([tabs[n] for n in ROWS], size), **{f"for {n}": greedy([tabs[n]], size) for n in ROWS}}
    for k, (_, c) in sets.items():
        print(k, {m: round(c[m - 1], 4) for m in SIZES if m <= size}, flush=True)
    res = {}
    for part, fam in (("known", W.TRAIN), ("new", W.DEVELOP)):
        for n in ROWS:
            r = {}
            for b in range(8):
                key, w, env, _ = T.problems(f"evidence 1 {b // 4}", 128, fam)       # the first 256 problems that evidence.py measures on, 32 at a time
                j = torch.arange(32, device="cuda") + 32 * (b % 4)
                e, J = env.pick(j), W.Judge(w, 256)
                J = SimpleNamespace(X=J.X[j], y=J.y[j])
                for k, (order, _) in sets.items():
                    if k in ("one for all", f"for {n}"):
                        a, s = table(g.pick(torch.tensor(order, device="cuda")), e, J, key[j], n)
                        for m in SIZES:
                            r.setdefault(f"{k.replace(str(n), 'these rows')}, {m}", []).append(mixed(a[:, :m], s[:, :m], n))
                kc = KE.sub(KE.mix(key[j] + KE.phase("chance portfolio")), 64)
                X, y, on = e.rows(torch.full((32,), n, device="cuda"))
                p = torch.arange(32, device="cuda").repeat_interleave(64)
                f = SO.Fit(G.randomly(kc, name="search"), p, X, y, on, e.classes, kc, "chance", J.X)
                a, s = f.said.gather(2, J.y[p][..., None])[..., 0].view(32, 64, -1), f.score.view(32, 64)
                for m in (8, 64):
                    r.setdefault(f"chance, {m}", []).append(mixed(a[:, :m], s[:, :m], n))
            r = {k: torch.cat(v) for k, v in r.items()}
            res[f"{part} {n}"] = dict(loss={k: round(float(v.mean()), 4) for k, v in r.items()}, lead={f"set of {m} against {m} by chance": pair(r[f"chance, {m}"], r[f"one for all, {m}"]) for m in (8, 64)})
            print(part, n, json.dumps(res[f"{part} {n}"]), flush=True)
    RD.save(f"v3_portfolio_{name}", dict(archive=arch, pool=pool, practice=practice, sets={k: dict(practice_loss=[round(x, 5) for x in c], graphs=[g.text(j) for j in o]) for k, (o, c) in sets.items()}, results=res, complete=True))
