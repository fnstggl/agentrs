"""PRIVILEGED diagnosis, no arm of any comparison: is it my graph language, or is the right form itself hard to fit? python form.py NAME [pieces=2 starts=64 rows=2048 updates=1000]
The formula of the mechanism (select, order, waves), written in plain torch with free numbers and a soft choice, fitted by Adam to the same rows with a linear softmax reader, with and without a share of random answers.
Starts: by chance (the best of ``starts`` and the best four by held rows), or at the true numbers plus noise of size s times their own size: how wide is the valley around the truth?"""
import json
import sys
import time

import torch

from swm2.v3gpu import contract, records as RD, teach as T, worlds as W
from why import floor


def score(name, p, x):
    """x [P, n, L, 4], p: tensors [P, R, ..] -> [P, R, n]"""
    if name == "waves":
        return torch.sin(torch.einsum("pnlc,prlc->prn", x, p["f"]) + p["shift"][..., None])
    pick = lambda c: torch.softmax(torch.einsum("pnlc,prc->prnl", x, p[c]), -1)
    if name == "select":
        return torch.einsum("prnl,pnlc,prc->prn", pick("a"), x, p["b"])
    place = torch.arange(x.shape[2], device=x.device, dtype=torch.float) / x.shape[2]
    return ((pick("a") - pick("b")) * place).sum(-1)


def fit(name, start, X, y, k, updates, lr, share, H, Z, seed=0):
    """Many fits side by side: start tensors [P, R, ..], ``lr`` [R], ``share`` [R] (0 or 1: may answers be random?). -> held scores [P, R], log answers on Z [P, R, m, 4]"""
    P, R = next(iter(start.values())).shape[:2]
    g = torch.Generator("cuda").manual_seed(seed)
    p = [v.clone() for v in start.values()] + [0.1 * torch.randn(P, 1, 2, 4, device="cuda", generator=g).repeat(1, R, 1, 1), torch.zeros(P, R, device="cuda"), torch.full((P, R), -2.94, device="cuda")]
    p = [v.requires_grad_(True) for v in p]
    M_, V = [torch.zeros_like(v) for v in p], [torch.zeros_like(v) for v in p]
    off = (torch.arange(4, device="cuda")[None] >= k[:, None])[:, None, None]
    at = torch.arange(P, device="cuda")[:, None]

    def said(x):
        o, size, e = p[-3:]
        s = score(name, dict(zip(start, p)), x) * torch.exp(size)[..., None]
        z = (torch.stack([torch.ones_like(s), s], -1) @ o).masked_fill(off, -1e9)
        q = (torch.sigmoid(e) * share)[..., None, None]
        return torch.log(((1 - q) * torch.softmax(z, -1) + q * (~off) / k[:, None, None, None]).clamp(min=1e-9))
    for t in range(updates):
        i = torch.randint(0, X.shape[1], (P, 128), device="cuda", generator=g)
        l = -said(X[at, i]).gather(3, y[at, i][:, None, :, None].expand(-1, R, -1, -1)).mean((2, 3)).sum()
        d = torch.autograd.grad(l, p)
        with torch.no_grad():
            for v, m, u, q in zip(p, M_, V, d):                                              # Adam, a step size for every fit
                m.lerp_(q, 0.1)
                u.lerp_(q * q, 0.001)
                v -= lr.view(1, R, *(1,) * (v.dim() - 2)) * (1 - 0.9 * t / updates) * (m / (1 - 0.9 ** (t + 1))) / ((u / (1 - 0.999 ** (t + 1))).sqrt() + 1e-8)
    with torch.no_grad():
        return said(H[0]).gather(3, H[1][:, None, :, None].expand(-1, R, -1, -1)).mean((2, 3)).nan_to_num(-9), torch.cat([said(z) for z in Z.split(256, 1)], 2)


if __name__ == "__main__":
    contract.check()
    name, kw = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
    num = lambda k, v: type(v)(float(kw.get(k, v)))
    n, R, ups, t0, out = num("rows", 2048), num("starts", 64), [int(u) for u in kw.get("updates", "1000,3000").split(",")], time.time(), {}
    print("card", RD.cap(num("gb", 2)), "GB", flush=True)
    for q in range(num("pieces", 2)):
        key, w, env, _ = T.problems(f"atlas 0 new {q}", 16, W.DEVELOP, most=n)
        X, y, _ = env.rows(torch.full((16,), n, device="cuda"))
        J = W.Judge(w, 1024)
        fl = floor(w, J)
        for m in ("select", "order", "waves"):
            b = torch.tensor([i for i in range(16) if w.name(i) == m], device="cuda")
            if not len(b):
                continue
            x, t, k = X[b][..., :4], y[b], env.k[b]
            H, cut = (x[:, -n // 4:], t[:, -n // 4:]), n - n // 4
            true = dict(a=w.th["c1"][b], b=w.th["c2"][b]) if m != "waves" else dict(f=w.th["freq"][b].view(-1, 1, 1) * w.th["f1"][b], shift=torch.zeros(len(b), device="cuda"))
            g = torch.Generator("cuda").manual_seed(q)
            noise = {a: torch.randn(len(b), R, *v.shape[1:], device="cuda", generator=g) for a, v in true.items()}
            size = {a: v.reshape(len(v), -1).pow(2).mean(1).sqrt().clamp(min=0.3).view(-1, 1, *(1,) * (v.dim() - 1)) for a, v in true.items()}
            sharp = lambda a: 8.0 if m == "order" or (m == "select" and a == "a") else 1.0     # the truth is a hard choice: large numbers
            starts = {"chance": {a: noise[a] * (0.4 if m == "waves" else 1.0) for a in true}}
            for s in (0.0, 0.3, 1.0):
                starts[f"truth + {s}"] = {a: (v[:, None] + s * size[a] * noise[a]) * sharp(a) for a, v in true.items()}
            words, rates = list(starts), (0.01, 0.03, 0.1)
            every = {a: torch.cat([starts[c][a] for c in words], 1) for a in true}          # [P, words * R, ..], then times step sizes, then times readers
            many = {a: v.repeat(1, 2 * len(rates), *(1,) * (v.dim() - 2)) for a, v in every.items()}
            one = len(words) * R
            lr = torch.tensor(rates, device="cuda").repeat_interleave(one).repeat(2)
            share = torch.tensor([0.0, 1.0], device="cuda").repeat_interleave(one * len(rates))
            for u in ups:
                h, a = fit(m, many, x[:, :cut], t[:, :cut], k, u, lr, share, H, J.X[b][..., :4])
                a = a.gather(3, J.y[b][:, None, :, None].expand(-1, a.shape[1], -1, -1))[..., 0]
                h, a = h.view(len(b), 2, len(rates), len(words), R), a.view(len(b), 2, len(rates), len(words), R, -1)
                for r_ in range(2):
                    for c, word in enumerate(words):
                        z = h[:, r_, :, c].max(2).values.mean(0).argmax()                     # one step size for all problems of the mechanism, by held rows
                        hh, aa = h[:, r_, z, c], a[:, r_, z, c]
                        top = hh.topk(4, 1).indices
                        aa = aa.gather(1, top[..., None].expand(-1, -1, aa.shape[2]))
                        r = out.setdefault(m, {}).setdefault(f"{word}, {u} updates" + (", share" if r_ else ""), {"best": [], "four": [], "typical start (held)": [], "starts within .05 of the best": []})
                        r["best"] += (-aa[:, 0].mean(1)).tolist()
                        r["four"] += (-(torch.logsumexp(aa, 1) - 1.3863).mean(1)).tolist()
                        r["typical start (held)"] += (-hh.median(1).values).tolist()
                        r["starts within .05 of the best"] += (hh > hh.max(1, keepdim=True).values - 0.05).float().mean(1).tolist()
            out[m].setdefault("floor", []).extend(fl[b].tolist())
            print(q, m, len(b), round(time.time() - t0), "s", flush=True)
    mean = lambda v: round(sum(v) / len(v), 3)
    table = {m: {k: mean(v) if isinstance(v, list) else {a: mean(c) for a, c in v.items()} for k, v in r.items()} for m, r in out.items()}
    for m, r in table.items():
        print(m, len(out[m]["floor"]), "floor", r["floor"])
        for k, v in r.items():
            if k != "floor":
                print("   ", k.ljust(36), v, flush=True)
    RD.save(f"v3_form_{name}", dict(privileged=True, starts=R, rows=n, table=table, by_problem=out, complete=True))
