"""Usual ways to use many graphs at once, beside the mixture of their answers. python joint.py NAME SEED CHOICE [problems=512]
sum     one solve with the mean of the graphs' kernels (features of all graphs side by side); "scored": kernels weighted by exp(share x half the rows x leave-one-out score) with share chosen on practice; both mixed with the mixture."""
import json
import sys

import torch

from swm2.v3gpu import contract, keyed as KE, records as RD, solve as SO, teach as T, worlds as W
from evidence import pair
from read import Library


def kernel(H, n, on):
    """[G, n + q, D] features -> [G, n + q, n] as in ``solve.solve``"""
    F, m = H[:, :n], on[..., None].float()
    mu = (F * m).sum(1, keepdim=True) / m.sum(1, keepdim=True)
    var = ((F - mu) ** 2 * m).sum(1, keepdim=True) / m.sum(1, keepdim=True)
    s = (var + 1e-4 * mu ** 2 + 1e-6).sqrt()
    size = (var / s ** 2).sum(2, keepdim=True).clamp(min=1e-3).sqrt()
    A = ((H - mu) / s).clamp(-6, 6) / size
    B = A[:, :n]
    lin = A @ B.transpose(1, 2)
    d2 = ((A ** 2).sum(2)[:, :, None] + (B ** 2).sum(2)[:, None] - 2 * lin).clamp(min=0)
    return 0.5 * (lin + torch.exp(-0.5 * d2))


def ridge(K, y, t, classes, n):
    """K [P, n + q, n] -> (score [P], log probability of the truth [P, q]); the same grid of ridges and sharpnesses, mixed by leave-one-out scores"""
    k = classes.sum(1)[:, None, None].float()
    Y = torch.nn.functional.one_hot(y, 4).float() - classes[:, None] / k
    say = lambda z: torch.log(torch.softmax(z.masked_fill(~classes[:, None], -1e9), -1) * (1 - SO.EPS) + SO.EPS * classes[:, None] / k + 1e-30)
    own, new = [], []
    for lam in SO.LAM:
        V = torch.cholesky_inverse(torch.linalg.cholesky(K[:, :n] + lam * torch.eye(n, device=K.device)))
        a = V @ Y
        z, q = Y - a / torch.diagonal(V, dim1=1, dim2=2)[..., None], K[:, n:] @ a
        for tau in SO.TAU:
            own.append(say(z * tau).gather(2, y[..., None])[..., 0])
            new.append(say(q * tau).gather(2, t[..., None])[..., 0])
    own, new = torch.stack(own, 1), torch.stack(new, 1)
    w = torch.log_softmax(SO.SURE * own.sum(2), 1)[..., None]
    return torch.logsumexp(w + own, 1).mean(1), torch.logsumexp(w + new, 1)


SHARES = (0.0, 0.1, 0.25, 0.5, 1.0)


@torch.no_grad()
def cell(lib, sets, n, name, count, fams, B=16, q=256):
    r = {}
    for b in range(count // 128):
        key, w, env, _ = T.problems(f"{name} {b}", 128, fams)
        J = W.Judge(w, q)
        X, y, on = env.rows(torch.full((128,), n, device="cuda"))
        for p in range(0, 128, B):
            i = torch.arange(p, p + B, device="cuda")
            Ks, sc, an = [], [], []
            for g in torch.arange(len(lib.graphs), device="cuda").split(40):
                pr = i.repeat_interleave(len(g))
                f = SO.Fit(lib.graphs.pick(g.repeat(B)), pr, X, y, on, env.classes, KE.sub(KE.mix(key[i] + KE.phase(("joint", int(g[0])))), len(g)), "joint", J.X)
                Ks.append(kernel(f.H, n, on[pr]).view(B, len(g), n + q, n))
                sc.append(f.score.view(B, -1))
                an.append(f.said.gather(2, J.y[pr][..., None])[..., 0].view(B, len(g), -1))
            K, s, a = torch.cat(Ks, 1), torch.cat(sc, 1), torch.cat(an, 1)
            for m, j in sets.items():
                j = torch.tensor(j, device="cuda")
                lw = SO.SURE * n * s[:, j]
                x = torch.logsumexp(torch.log_softmax(lw, 1)[..., None] + a[:, j], 1)
                r.setdefault(f"mixture of {m}", []).append(-x.mean(1))
                for h in SHARES:
                    v = torch.softmax(h * lw, 1)
                    s1, x1 = ridge(torch.einsum("bg,bgij->bij", v, K[:, j]), y[i], J.y[i], env.classes[i], n)
                    r.setdefault(f"sum of {m}, share {h}", []).append(-x1.mean(1))
                    r.setdefault(f"half sum of {m}, share {h}, half mixture", []).append(-(torch.logaddexp(x, x1) - 0.6931472).mean(1))
    return {k: torch.cat(v) for k, v in r.items()}


if __name__ == "__main__":
    contract.check()
    name, seed, lib, kw = sys.argv[1], int(sys.argv[2]), Library(sys.argv[3]), {k: int(v) for k, v in (a.split("=", 1) for a in sys.argv[4:])}
    print("card", RD.cap(7), "GB", flush=True)
    from swm2.v3gpu import graph as G
    texts = [G.canon(lib.graphs.text(i)) for i in range(len(lib.graphs))]
    order = [texts.index(G.canon(t)) for t in json.load(open(f"{RD.RUNS}/v3_portfolio_port0b.json"))["sets"]["one for all"]["graphs"] if G.canon(t) in texts]
    sets, res = {8: order[:8], 64: order[:64], len(texts): list(range(len(texts)))}, {}
    for n in (32, 128, 8):
        r = cell(lib, sets, n, f"joint practice {seed}", 256, W.TRAIN)
        m = {k: float(v.mean()) for k, v in r.items()}
        best = {f"{kind} {s}": min((k for k in m if k.startswith(f"{kind} of {s},")), key=m.get) for kind in ("sum", "half sum") for s in sets}
        print(n, "practice", {k: (v, round(m[v], 4)) for k, v in best.items()}, {k: round(v, 4) for k, v in m.items() if k.startswith("mixture")}, flush=True)
        for part, fams in (("known", W.TRAIN), ("new", W.DEVELOP)):
            r = cell(lib, sets, n, "evidence 1", kw.get("problems", 512), fams)
            ref = r[f"mixture of {len(texts)}"]
            res[f"{part} {n}"] = {k: [round(float(r[v].mean()), 4), v, pair(ref, r[v])] for k, v in {**best, **{f"mixture {s}": f"mixture of {s}" for s in sets}}.items()}
            print(part, n, json.dumps(res[f"{part} {n}"]), flush=True)
    RD.save(f"v3_joint_{name}", dict(choice=sys.argv[3], results=res, complete=True))
