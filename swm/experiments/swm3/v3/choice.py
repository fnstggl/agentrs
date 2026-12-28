"""What choosing ONE graph for a problem by its evidence could be worth (F82), before any investigator is asked.
python choice.py NAME SEED PORTFOLIO [practice=1056 judged=512 most=192]
One library of graphs for all problems. Every graph is solved twice on every problem with independent starts: what is chosen by the first is judged by the second, so luck of the starts is not counted.
Choices: the graph with the lowest mean loss over practice problems (the best fixed ranking); the one that is best on practice problems of the same mechanism (what knowing the mechanism would give); lowest leave-one-out score of the
first solution (pays the whole library); lowest private loss of the first solution (nobody can know it: the limit); by chance. "additive": best forecast of the form problem + graph, which cannot choose better than the fixed ranking."""
import json
import sys
from types import SimpleNamespace

import torch

from swm2.v3gpu import contract, graph as G, keyed as KE, records as RD, solve as SO, teach as T, worlds as W
from evidence import pair

ROWS = (8, 32, 128)


def library(name, most):
    """Different graphs of all four sets of ``portfolio.py``, in turn from each, best first. The first is the best single one for all numbers of rows."""
    sets, out, seen = [v["graphs"] for v in json.load(open(f"{RD.RUNS}/v3_portfolio_{name}.json"))["sets"].values()], [], set()
    for i in range(max(map(len, sets))):
        for s in sets:
            if i < len(s) and G.canon(s[i]) not in seen and len(out) < most:
                seen.add(G.canon(s[i]))
                out.append(s[i])
    return G.parse(out).to("cuda"), out


@torch.no_grad()
def table(g, env, J, key, n, name, E=4, chunk=2048):
    """[B, M] private losses and leave-one-out scores of all graphs on all problems on the first n rows, with starts that belong to ``name``."""
    B, M, a, s = env.B, len(g), [], []
    X, y, on = env.rows(torch.full((B,), n, device=env.dev))
    per = max(1, chunk // B * 160 // max(160, n + J.X.shape[1]))
    for j in torch.arange(M, device=env.dev).split(per):
        p = torch.arange(B, device=env.dev).repeat_interleave(len(j))
        f = SO.Fit(g.pick(j.repeat(B)), p, X, y, on, env.classes, KE.sub(KE.mix(key + KE.phase((name, int(j[0])))), len(j)), name, J.X, E=E)
        a.append(-f.said.gather(2, J.y[p][..., None])[..., 0].mean(1).view(B, -1))
        s.append(f.score.view(B, -1))
    return torch.cat(a, 1), torch.cat(s, 1)


def problems(name, count, fam, q, size=32):
    for b in range(count // 128 + (count % 128 > 0)):
        key, w, env, _ = T.problems(f"{name} {b}", 128, fam)
        J = W.Judge(w, q)
        for j in torch.arange(min(128, count - 128 * b), device="cuda").split(size):
            yield key[j], env.pick(j), SimpleNamespace(X=J.X[j], y=J.y[j]), w.fam[j]


if __name__ == "__main__":
    contract.check()
    name, seed, port, kw = sys.argv[1], int(sys.argv[2]), sys.argv[3], {k: int(v) for k, v in (a.split("=", 1) for a in sys.argv[4:])}
    practice, judged, most = (kw.get(k, v) for k, v in (("practice", 1056), ("judged", 512), ("most", 192)))
    print("card", RD.cap(6), "GB", flush=True)
    g, texts = library(port, most)
    M, res, rank, tabs = len(g), {}, {}, {}
    print(M, "graphs", flush=True)
    for n in ROWS:
        t = [(table(g, e, J, k, n, "first")[0], f) for k, e, J, f in problems(f"choice {seed}", practice, W.TRAIN, 128)]
        a, fam = torch.cat([x[0] for x in t]), torch.cat([x[1] for x in t])
        d = a - a.mean(1, keepdim=True)
        rank[n] = d.mean(0), torch.stack([d[fam == j].mean(0) for j in range(len(W.TRAIN))])
        half = [torch.stack([d[(fam == j) & (torch.arange(len(d), device="cuda") % 2 == h)].mean(0) for j in range(len(W.TRAIN))]) for h in (0, 1)]
        res[f"practice {n}"] = dict(spread_between_problems=round(float(a.mean(1).std()), 4), spread_of_graphs=round(float(d.mean(0).std()), 4), spread_within=round(float((d - d.mean(0)).std()), 4),
                                    best={f: texts[int(rank[n][1][j].argmin())] for j, f in enumerate(W.TRAIN)}, by_mechanism_gain=round(float(sum((half[1][j, d.mean(0).argmin()] - half[1][j, half[0][j].argmin()]) * float((fam == j).float().mean()) for j in range(len(W.TRAIN)))), 4))
        print(n, json.dumps({k: v for k, v in res[f"practice {n}"].items() if k != "best"}), flush=True)
    for part, fams in (("known", W.TRAIN), ("new", W.DEVELOP)):
        for n in ROWS:
            r, tab = {}, []
            for k, e, J, f in problems("evidence 1", judged, fams, 256):
                (a, s), (b, s2) = table(g, e, J, k, n, "first"), table(g, e, J, k, n, "second")
                tab.append(torch.stack([a, b, s]))
                at = lambda j: b.gather(1, j[:, None])[:, 0]
                pick = {"fixed": rank[n][0].argmin().expand(len(k)), "leave-one-out of the whole library": s.argmax(1), "limit": a.argmin(1), "by chance": KE.integers(k, "chance", M)}
                if part == "known":
                    pick["knowing the mechanism"] = rank[n][1][f].argmin(1)
                for q in (8, 32):                                                            # the best q of the fixed ranking are paid, one is kept
                    j = rank[n][0].argsort()[:q]
                    pick[f"leave-one-out of the {q} best fixed"] = j[s[:, j].argmax(1)]
                for c, j in pick.items():
                    r.setdefault(c, []).append(at(j))
            tabs[f"{part} {n}"] = torch.cat(tab, 1).cpu()                                    # losses of the first and of the second starts, scores of the first: [3, problems, graphs]
            r = {k: torch.cat(v) for k, v in r.items()}
            res[f"{part} {n}"] = dict(loss={k: round(float(v.mean()), 4) for k, v in r.items()}, gain={k: pair(r["fixed"], v) for k, v in r.items() if k != "fixed"})
            print(part, n, json.dumps(res[f"{part} {n}"]), flush=True)
    RD.keep(f"v3_choice_{name}", dict(tables=tabs, ranking={n: v[0].cpu() for n, v in rank.items()}, by_mechanism={n: v[1].cpu() for n, v in rank.items()}, library=texts))
    RD.save(f"v3_choice_{name}", dict(portfolio=port, practice=practice, judged=judged, library=texts, ranking={n: [round(float(x), 5) for x in v[0]] for n, v in rank.items()}, results=res, complete=True))
