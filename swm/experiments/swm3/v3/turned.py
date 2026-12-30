"""Practice only (R000094/F143): is it STRUCTURE beyond mean and covariance that a maker of operations brings into a deployed graph? Its drawn tables against the same tables turned: T -> mean + Q (T - mean), Q dense, orthogonal, Q 1 = 1, so every cell
keeps its mean and every pair of cells its covariance, and what is left beyond them is mixed away. Everything else is equal: places and inner operation are GIVEN (the stored word; so this says nothing about finding them), one scorer of tables, the same
rows bought, the same uniform numbers, one neutral belief that ranks, one graph locked at 16 labels, its readout fitted on paid rows only.
    turned.py run PREFIX SOURCES OUT [draws=32768]      turned.py read PREFIX OUT"""
import math
import os
import sys
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import torch

import nested as NS
import ordinary as O
import parts as PA
import twins as TW
from twins import evidence
from swm2.v3gpu import compose as CO, contract, episode as E, forge as FO, inventor as I, records as RD, tables as TB

ARMS = ("maker", "maker turned", "maker, rows exchanged", "maker, turned back", "covariance", "waves")


def hadamard(x):
    """[K, n] -> H x, K a power of two"""
    h, K = 1, len(x)
    while h < K:
        x = x.view(-1, 2, h, x.shape[-1])
        x = torch.cat([x[:, :1] + x[:, 1:], x[:, :1] - x[:, 1:]], 1).view(K, -1)
        h *= 2
    return x


def turn(T, seed, back=False):
    """mean + Q (T - mean) with Q = H P D H / K: the first row of H is all ones, P and D leave it alone, so Q 1 = 1 and Q'Q = 1"""
    K, g = len(T), torch.Generator("cuda").manual_seed(seed)
    s = torch.where(torch.rand(K, 1, device="cuda", generator=g, dtype=torch.float64) < .5, -1., 1.)
    p = torch.cat([torch.zeros(1, dtype=torch.long, device="cuda"), 1 + torch.randperm(K - 1, device="cuda", generator=g)])
    s[0], out = 1., []
    for c in T.split(512, 1):
        c = c.double()
        m = c.mean(0, keepdim=True)
        x = hadamard(c - m)
        x = (x[p.argsort()] * s) if back else (x * s)[p]
        out.append((m + hadamard(x) / K).float())
    return torch.cat(out, 1)


def moments(T):
    T = T.double()
    m = T.mean(0)
    return m, (T - m).T @ (T - m) / len(T)


def scored(T, x, y, curves, k, chunk=8192):
    """Log probability of labels y [n] for every table T [K, 4225] read at x [n, 2]; without labels: of every class [K, n, C]"""
    u = ((x.clamp(-4, 4) + 4) * 8)
    i = u.long().clamp(max=63)
    w, at, out = u - i, i[:, 0] * 65 + i[:, 1], []
    for t in T.split(chunk):
        v = (1 - w[:, 0]) * (1 - w[:, 1]) * t[:, at] + w[:, 0] * (1 - w[:, 1]) * t[:, at + 65] + (1 - w[:, 0]) * w[:, 1] * t[:, at + 1] + w[:, 0] * w[:, 1] * t[:, at + 66]
        p = I.decode(v[None], curves[None], k[None])[0]
        out.append(p if y is None else p.gather(2, y[None, :, None].expand(len(t), -1, 1))[..., 0])
    return torch.cat(out)


@torch.no_grad()
def run(z, y, prv, some, lib, sources, K, seed, say):
    W, columns, count, memory, _ = NS.problems(z, y, some)
    B, s, out, G = 2 * len(some), CO.Shop(**W), {}, FO.grid()[0].view(-1, 2)
    s.columns, s.count = columns, count
    view, b, facts = s.view(), torch.arange(B, device="cuda")[:, None], {}
    place = torch.cat([torch.as_tensor(prv["node"][some])[:, None], torch.as_tensor(prv["place"][some])], 1).cuda().repeat_interleave(2, 0)
    word = torch.as_tensor(prv["inner"][some]).cuda().repeat_interleave(2)
    inner = memory["after 16"][0][torch.arange(B, device="cuda"), word]
    assert inner.shape == (B, 65, 65) and bool(memory["after 16"][1][torch.arange(B, device="cuda"), word].all()), "no such word in the memory"
    history = np.repeat(z["history"][some], 2)
    X = torch.cat([s.open[:, :24], s.asked], 1)
    col = lambda c: X.gather(2, place[:, c][:, None, None].expand(-1, X.shape[1], 1))[..., 0]
    x = torch.stack([TB.table(inner, col(1), col(2)).clamp(-4, 4), col(3)], 2)              # what the outer operation reads
    curves = torch.cat([view["open"][:, :, :24], view["asked"]], 2)[torch.arange(B, device="cuda"), place[:, 0]].float()
    lab, outside = W["labels"][:, :24], s.outside(s.asked)
    f = {n: s.fitted(s.open[:, :n - 8], W["labels"][:, :n - 8], donor_rows=512) for n in (16, 32)}
    said, graphs = {}, {}
    for h in sorted(set(history.tolist())):
        g, mine = torch.Generator("cuda").manual_seed(seed + h), np.nonzero(history == h)[0].tolist()
        u = torch.rand(B // 2, 64, device="cuda", generator=g, dtype=torch.float64).repeat_interleave(2, 0)      # which 64 are taken from a belief: the same numbers for every arm and both twins

        def drawn(src, D):
            of = src.serve(torch.full((1,), h if len(src.S if isinstance(src, TW.Makers) else src.m) > 1 else 0, device="cuda"))
            return torch.cat([of(torch.randn(1, 256, D, device="cuda", generator=g), G[None, None].expand(1, 256, -1, -1))[0].float() for _ in range(K // 256)])
        T = {"maker": drawn(sources["maker own"], sources["maker own"].z + 1), "covariance": drawn(sources["covariance own"], sources["covariance own"].D)}
        T["waves"] = torch.cat([I.Waves(1024, g)(G[None].expand(1024, -1, -1)).float() for _ in range(K // 1024)])
        T["maker turned"], perm = turn(T["maker"], seed + 77 + h), torch.randperm(K, device="cuda", generator=g)
        T["maker, turned back"], T["maker, rows exchanged"] = turn(T["maker turned"], seed + 77 + h, back=True), T["maker"][perm]
        (m0, C0), (m1, C1), (m2, C2) = moments(T["maker"]), moments(T["maker turned"]), moments(T["covariance"])
        cut = {a: moments(T[a].clamp(-4, 4)) for a in ("maker", "maker turned")}
        kurt = lambda t: float((((t - t.mean(0)) / t.std(0)) ** 4).mean()) - 3
        facts[h] = dict(mean=float((m0 - m1).abs().max()), covariance=float((C0 - C1).abs().max()), size=float(C0.diagonal().mean()), clipped_mean=float((cut["maker"][0] - cut["maker turned"][0]).abs().max()),
                        clipped_covariance=float((cut["maker"][1] - cut["maker turned"][1]).abs().max()), beyond=[round(float((T[a].abs() > 4).float().mean()), 6) for a in ("maker", "maker turned")], back=float((T["maker"] - T["maker, turned back"]).abs().max()),
                        learned_covariance=float((C0 - C2).pow(2).mean().sqrt()), tails={a: round(kurt(T[a][::4]), 3) for a in ("maker", "maker turned", "covariance")})
        say("  kind", h, {k: (v if isinstance(v, (list, dict)) else float(f"{v:.3g}")) for k, v in facts[h].items()})
        assert facts[h]["mean"] < 1e-5 and facts[h]["covariance"] < 1e-5, "the turn has changed a moment"
        for j in mine:
            for a in ARMS:
                l = scored(T[a], x[j, :24], lab[j], curves[j, :24], W["k"][j])
                if a == "maker, rows exchanged":                                             # their numbers are carried along
                    l = l[perm.argsort()]
                for n in (8, 16, 32):
                    w = torch.log_softmax(l[:, :n - 8].sum(1), 0)
                    p = 0.
                    for i in torch.arange(K, device="cuda").split(8192):
                        tt = T[a][perm.argsort()[i]] if a == "maker, rows exchanged" else T[a][i]
                        p = p + torch.einsum("k,knc->nc", w[i].exp(), scored(tt, x[j, 24:] if n > 8 else x[j], None, curves[j, 24:] if n > 8 else curves[j], W["k"][j]).exp())
                    if n == 8:                                                               # said of the rows BEFORE they are bought
                        out.setdefault((a, "rows said before"), {})[j], p = p[:8].cpu(), p[24:]
                    said.setdefault((a, n), {})[j] = p.clamp(min=1e-12).log()
                    out.setdefault((a, f"effective@{n}"), {})[j] = float(1 / (w.exp() ** 2).sum())
                    if n == 16:
                        i = torch.searchsorted(w.exp().double().cumsum(0), u[j] * w.exp().double().sum()).clamp(max=K - 1)
                        graphs.setdefault(a, {})[j] = T[a][perm.argsort()[i] if a == "maker, rows exchanged" else i].view(64, 65, 65)
        del T
        torch.cuda.empty_cache()
    st = lambda d: torch.stack([d[j] for j in range(B)])
    said, graphs = {k: st(v) for k, v in said.items()}, {k: st(v) for k, v in graphs.items()}
    pooled = torch.logsumexp(torch.stack([said[a, 16] for a in ("maker", "maker turned", "covariance")]), 0) - math.log(3)
    for a in ARMS:
        art = lambda i: CO.Composed(inner, graphs[a][torch.arange(B, device="cuda"), i], place, W["tables"], W["slots"])
        F_ = torch.stack([E.deploy(art(torch.full((B,), i, device="cuda")), f[16], None, None, None, donor=False) for i in range(64)], 1)
        score = ((pooled.exp()[:, None] * F_.clamp(min=math.log(1e-4))).sum(3) * outside[:, None]).sum(2)
        best = score.argmax(1)
        for n in (16, 32):
            out[a, f"graph@{n}"] = E.deploy(art(best), f[n], None, None, None, donor=False).exp().cpu()
        out[a, "candidates@16"], out[a, "choice"], out[a, "outer"] = F_.exp().half().cpu(), best.cpu(), graphs[a][torch.arange(B, device="cuda"), best].half().cpu()
        for n in (8, 16, 32):
            out[a, f"belief@{n}"] = said[a, n].exp().half().cpu()
        say("  graphs of", a)
    return dict(out={k: ({j: v[j] for j in range(B)} if isinstance(v, dict) else v) for k, v in out.items()}, facts=facts, history=history, outside=outside.cpu(), x=x.half().cpu(), work=dict(tables=K * len(ARMS), cells=K * 4225, graphs_fitted=66 * len(ARMS)))


def read(R, z, prv, some, say):
    yq, away, h = prv["yq"][some].reshape(-1, 256).astype(int), np.repeat(prv["away"][some], 2, 0), R["history"]
    H = sorted(set(h.tolist()))
    lost = lambda p: -(np.log(np.maximum(np.take_along_axis(p.numpy().astype(np.float64), yq.reshape(len(yq), *(1,) * (p.ndim - 3), 256, 1), p.ndim - 1)[..., 0], 1e-4)) * away.reshape(len(yq), *(1,) * (p.ndim - 3), 256)).sum(-1) / away.sum(1).reshape(-1, *(1,) * (p.ndim - 3))
    by, L = lambda v: torch.tensor([v[h == q].mean() for q in H]), {}
    for a in ARMS:
        for q in ("belief@8", "belief@16", "belief@32", "graph@16", "graph@32"):
            L[a, q] = lost(R["out"][a, q])
        L[a, "best of 64@16"] = lost(R["out"][a, "candidates@16"].float()).min(1)
        say(f"{a:24s}", {q: round(float(L[a, q].mean()), 4) for q in ("belief@8", "belief@16", "belief@32", "graph@16", "graph@32", "best of 64@16")}, "effective", {n: round(float(np.median([R["out"][a, f"effective@{n}"][j] for j in range(len(h))]))) for n in (16, 32)})
    for a, c in (("maker", "maker turned"), ("maker", "covariance"), ("maker turned", "covariance"), ("maker", "waves"), ("maker", "maker, rows exchanged"), ("maker", "maker, turned back")):
        for q in ("graph@16", "graph@32", "best of 64@16", "belief@8", "belief@16", "belief@32"):
            say(f"  {a} better than {c}, {q}:", evidence.pair(by(L[c, q]), by(L[a, q]), len(H)), "kinds", int((by(L[c, q]) > by(L[a, q])).sum()), "of", len(H), *([] if "," not in c else ["largest change", float(np.abs(L[c, q] - L[a, q]).max())]))


if __name__ == "__main__":
    contract.check()
    what, prefix, *a = sys.argv[1:]
    a, kw = [q for q in a if "=" not in q], dict(q.split("=", 1) for q in a if "=" in q)
    say, t0 = (lambda *q: print(*q, flush=True)), time.time()
    z, prv = np.load(prefix + "_public.npz", allow_pickle=False), np.load(prefix + "_private.npz", allow_pickle=False)
    some = np.nonzero(prv["strange"] == 0)[0]                                                # a stranger's inner operation is in no memory
    if what == "run":
        say("card", RD.cap(float(kw.get("gb", 8))), "GB")
        y = np.load(prefix + "_replies.npz", allow_pickle=False)["replies"]
        src = TW.sources_of(prefix + "_past.npz", len(z["banks"]), kw, say, a[0])
        torch.save(run(z, y, prv, some, O.Lib(PA.N, torch.Generator("cuda").manual_seed(4300)), src, int(kw.get("draws", 32768)), 4242, say), a[1])
        say("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")
        a = a[1:]
    read(torch.load(a[0], weights_only=False), z, prv, some, say)
