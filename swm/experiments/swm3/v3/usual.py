"""The strongest conventional rival where trainings are scarce: a portfolio of dense networks, small transformers, forests and boosting. python usual.py NAME SEED [tune=32 wide=0 parts=new,known problems=64 most=6 final=4]
SEED: that of the arena whose targets are used (the same problems, rows and judge as ``arena SEED``). The order of the portfolio is greedy on practice problems of its own (as a memory of graphs is made). On a target: the first ``most``
of that order are trained on three quarters of the rows, the held quarter scores each at four lengths of training, the ``final`` best (configuration and length) are trained again on all rows; mixture; private judge. Also reported: the best
single one, the best fixed one (first of the order), and all operations of the networks (trees run on the processor and are reported in seconds)."""
import json
import os
import random
import sys
import time

import torch

from swm2.v3gpu import contract, conventional as CO, keyed as KE, records as RD, teach as T, worlds as W
from evidence import pair

NETS = [dict(kind="dense", width=w, depth=d, drop=p, lr=r, wd=v, steps=s) for w, d, p, r, v, s in ((64, 2, 0.0, 3e-3, 0.0, 1500), (256, 2, 0.0, 1e-3, 0.1, 1500), (256, 3, 0.2, 1e-3, 0.1, 2000), (512, 2, 0.4, 1e-3, 0.5, 2000), (128, 4, 0.1, 2e-3, 0.1, 2000))]
NETS += [dict(kind="transformer", width=w, depth=d, drop=p, lr=r, wd=v, steps=s) for w, d, p, r, v, s in ((32, 2, 0.0, 3e-3, 0.1, 2000), (64, 2, 0.1, 2e-3, 0.1, 2000), (64, 4, 0.1, 1e-3, 0.3, 2000), (32, 4, 0.0, 3e-3, 0.3, 3000), (128, 2, 0.2, 1e-3, 0.3, 2000))]
TREES = [dict(kind="forest"), dict(kind="forest", max_features=0.5), dict(kind="extra", max_features=0.7), dict(kind="boost"), dict(kind="boost", learning_rate=0.04, max_iter=250, max_leaf_nodes=8)]
ALL, MARKS = NETS + TREES, (0.25, 0.5, 0.75, 1.0)


def wide(m):
    """``m`` further networks drawn by chance over size, step, length and above all regularisation (the ten written by hand overfit)"""
    r, out = random.Random(0), []
    while len(out) < m:
        k = r.choice(("dense", "transformer", "transformer"))
        out.append(dict(kind=k, width=r.choice((64, 128, 256, 512) if k == "dense" else (16, 32, 64, 128)), depth=r.choice((1, 2, 3) if k == "dense" else (1, 2, 3, 4)), drop=r.choice((0.0, 0.1, 0.3, 0.5)), lr=r.choice((1e-3, 3e-3, 1e-2)), wd=r.choice((0.1, 1.0, 3.0, 10.0)), steps=r.choice((400, 800, 1600))))
    return out
word = lambda c: " ".join(str(v) if k == "kind" else f"{k} {v}" for k, v in c.items())


def trained(c, key, env, X, y, on, Z, held=None, prob=None, steps=None):
    """One configuration on the problems ``prob`` -> log probabilities on the lists of rows Z [each P, q, classes 4], held scores [M, 4], millions of operations, seconds of the processor"""
    P = env.B
    prob = torch.arange(P, device="cuda") if prob is None else prob
    if c["kind"] in ("dense", "transformer"):
        net = CO.Net(KE.mix(key[prob] + KE.phase(word(c))), 4, c["kind"], c["width"], c["depth"], c["drop"])
        s, w = CO.fit(net, X, y, on, env.classes, prob, steps or c["steps"], lr=c["lr"], wd=c["wd"], seed=int(key[0]) % 2 ** 31, held=held)
        return [CO.logp(net, z, env.classes, prob) for z in Z], s, w, 0.0
    t, out = time.time(), []
    for b in prob.tolist():
        i = on[b].nonzero()[:, 0]
        both = torch.cat([z[b] for z in Z]).flatten(1).cpu().numpy()
        out.append(torch.tensor(CO.trees(c["kind"], X[b, i].flatten(1).cpu().numpy(), y[b, i].cpu().numpy(), int(env.k[b]), both, **{k: v for k, v in c.items() if k != "kind"}), dtype=torch.float32, device="cuda"))
    L, off = [], 0
    for z in Z:
        L.append(torch.stack([o[off:off + z.shape[1]] for o in out]))
        off += z.shape[1]
    s = None if held is None else L[0].gather(2, held[1][prob][..., None])[..., 0].mean(1)[:, None].expand(-1, 4)
    return L, s, 0.0, time.time() - t


def problems(label, P, fams):
    key, w, env, _ = T.problems(label, P, fams, most=2048)
    X, y, _ = env.rows(torch.full((P,), 2048, device="cuda"))
    u = KE.uniform(key, "held back", 2048).argsort(1).argsort(1) < 512                       # the same quarter that lab.Notes holds back
    at = u.float().argsort(dim=1, descending=True, stable=True)[:, :512]
    X = X[..., :4]
    return key, w, env, X, y, ~u, (X.gather(1, at[..., None, None].expand(-1, -1, 8, 4)), y.gather(1, at)), W.Judge(w, 1024)


if __name__ == "__main__":
    contract.check()
    name, seed, kw = sys.argv[1], int(sys.argv[2]), dict(a.split("=", 1) for a in sys.argv[3:])
    P, most, final, t0 = 16, int(kw.get("most", 6)), int(kw.get("final", 4)), time.time()
    print("card", RD.cap(float(kw.get("gb", 6))), "GB", flush=True)
    ALL = ALL + wide(int(kw.get("wide", 0)))
    f = f"v3_usual_{name}_order"
    if os.path.exists(f"{RD.RUNS}/{f}.pt"):
        d = RD.load(f)
    else:
        S = []
        for q in range(int(kw.get("tune", 32)) // P):
            key, w, env, X, y, on, H, J = problems(f"usual tune {q}", P, W.TRAIN)
            S.append(torch.stack([trained(c, key, env, X, y, on, [H[0]], H)[1].max(1).values for c in ALL], 1))
            print("tuned on", (q + 1) * P, round(time.time() - t0), "s", flush=True)
        S, best, order = torch.cat(S), None, []
        for _ in range(min(16, len(ALL))):                                                                        # greedy: what raises the best score of the set most; afterwards the best average
            b = torch.full((len(S),), -3.0, device="cuda") if best is None else best
            g = (torch.maximum(S, b[:, None]) - b[:, None]).mean(0) + 1e-4 * S.mean(0)
            g[order] = -9.0
            order.append(int(g.argmax()))
            best = torch.maximum(b, S[:, order[-1]])
        d = dict(order=order, mean=[round(float(v), 4) for v in S.mean(0)])
        RD.keep(f, d)
    for j in d["order"]:
        print("portfolio" if j < 15 else "portfolio, drawn by chance:", word(ALL[j]), "held on practice", d["mean"][j], flush=True)
    use, res = [ALL[j] for j in d["order"][:most]], {}
    for part in kw.get("parts", "new,known").split(","):
        L, fam = {k: [] for k in ("four", "one", "fixed", "work", "seconds")}, []
        for q in range(int(kw.get("problems", 64)) // P):
            key, w, env, X, y, on, H, J = problems(f"arena {seed} {part} {q}", P, W.TRAIN if part == "known" else W.DEVELOP)
            fam += [w.name(b) for b in range(P)]
            JX, work, sec, sc = J.X[..., :4], torch.zeros(P, device="cuda"), 0.0, []
            for c in use:
                _, s, o, t = trained(c, key, env, X, y, on, [H[0]], H)
                sc.append(s)
                work, sec = work + o, sec + t
            sc = torch.stack(sc, 1)                                                          # [P, most, 4]
            tree = torch.tensor([c["kind"] not in ("dense", "transformer") for c in use], device="cuda")
            sc = torch.where(tree[None, :, None] & (torch.arange(4, device="cuda") < 3), -1e9, sc)
            pick, every, A = sc.flatten(1).topk(final, 1).indices, torch.ones_like(on), torch.zeros(P, final, 1024, device="cuda")
            first = sc[:, 0].argmax(1)
            F1 = torch.zeros(P, 1024, device="cuda")
            for a, c in enumerate(use):
                for m in range(4):                                                           # the same configuration and length for several problems is trained together
                    n, own = [(b, r) for b in range(P) for r in range(final) if int(pick[b, r]) == a * 4 + m], [b for b in range(P) if a == 0 and int(first[b]) == m]
                    ps = sorted({b for b, _ in n} | set(own))
                    if not ps:
                        continue
                    pr = torch.tensor(ps, device="cuda")
                    z, _, o, t = trained(c, KE.mix(key + 5), env, X, y, every, [JX], prob=pr, steps=None if bool(tree[a]) else round(c["steps"] * MARKS[m]))
                    l = z[0].gather(2, J.y[pr][..., None])[..., 0]
                    for b, r in n:
                        A[b, r] = l[ps.index(b)]
                    for b in own:
                        F1[b] = l[ps.index(b)]
                    work[pr], sec = work[pr] + o, sec + t
            for k, v in (("four", -(torch.logsumexp(A, 1) - torch.log(torch.tensor(float(final)))).mean(1)), ("one", -A[:, 0].mean(1)), ("fixed", -F1.mean(1)), ("work", work), ("seconds", torch.full((P,), sec / P))):
                L[k].append(v.cpu())
            print(part, q, {k: round(float(L[k][-1].mean()), 4) for k in L}, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
        V = {k: torch.cat(v) for k, v in L.items()}
        res[part] = dict(loss={k: round(float(v.mean()), 4) for k, v in V.items()}, by_problem={k: [round(float(x), 4) for x in V[k]] for k in ("four", "one", "fixed")}, families=fam, by_family={x: round(float(V["four"][[i for i, z in enumerate(fam) if z == x]].mean()), 4) for x in sorted(set(fam))})
        other = f"{RD.RUNS}/v3_arena_{kw.get('against', '')}.json"
        if os.path.exists(other):
            r = json.load(open(other))["results"][part]
            assert r["families"] == fam
            res[part]["ahead_of"] = {a: pair(torch.tensor(v), V["four"], 8) for a, v in r["by_problem"].items()}
        print(part, json.dumps({k: v for k, v in res[part].items() if k not in ("by_problem", "families")}), flush=True)
    RD.save(f"v3_usual_{name}", dict(seed=seed, portfolio=[word(c) for c in use], most=most, final=final, results=res, complete=True))
