"""Do NEW problems make better operations than equally long replay of the first four? (R000056/F104, R000057/F105, round 39) python growing.py NAME [streams=64 seed=101 batch=8 trust=.6 tests=8]
World and learner: swm2.v3gpu.streams. A stream = one independent training. After four problems (words found and ripened) its state is forked; every fork gets the same number of explain calls, batches, updates and looks at kept-back rows:
  new      problems 5 to 8, then 9 to 16               replay   the first four again (and again three times), explained anew with the present words
  rows     the first four with 1024 NEW rows each time: as many new labels as ``new``, no new problem
  four     frozen after four          rough   before any ripening          true   the operations themselves (ceiling)
Exam: fresh problems of the stream (new readouts, columns, classes; nobody says which columns belong together) and foreign ones (operations of another stream). From the first n of the same rows:
  words    mixture over the sets of two words on pairs of columns, by the rows left out          all      those and every set of one to four plain columns, by evidence: what is deployed
  held     at 32 and 128 rows: sets and weights as after 8 rows, only the readouts fitted again          crossed  sets and weights chosen on another problem's labels          given    the two pairs said, diagnostic only
  plain    the plain columns alone          nets     twelve small networks          ordinary the better of plain, nets and their even blend for every n, chosen on practice streams (``ordinary=``)
Units are streams; positive = the first is better."""
import json
import math
import sys
import time

import numpy as np
import torch

from swm2.v3gpu import contract, records as RD, streams as ST
from evidence import pair
import donornets as DN

T, P, AT = 4, 4, (8, 32, 128)
BANKS = ("rough", "four", "new 8", "new 16", "replay 8", "replay 16", "rows 8", "rows 16", "true")
fit = lambda X, y, k, Q: DN.nets(X[:, :ST.ROWS], y[:, :ST.ROWS], k, Q)
dup = lambda W, n: [p.view(-1, T, *p.shape[1:]).repeat_interleave(n, 0).flatten(0, 1) for p in W]


def likeness(W, seed, streams):
    """[S, 4]: the best correlation of any word (either order of its inputs) with each operation; for the host"""
    x = np.random.default_rng(7).normal(size=(2, 4000))
    z, S = torch.as_tensor(np.stack([x.T, x[::-1].T]), dtype=torch.float32, device="cuda"), len(streams)
    v = torch.stack([ST.unit(ST.say(W, z[i].expand(S * T, -1, -1))).view(S, T, -1) for i in (0, 1)], 1)
    o = torch.stack([torch.stack([ST.unit(torch.as_tensor(f(*x), dtype=torch.float32, device="cuda")) for f in ST.operations(seed, s)]) for s in streams])
    return (torch.einsum("sutn,son->sout", v, o).abs() / 4000).flatten(2).amax(2).cpu()


def right(c, columns):
    """Were both pairs found? c [.., 2, 2]"""
    a, b = c.sort(-1).values, columns.view(*columns.shape[:-1], 2, 2).sort(-1).values
    return (a == b).flatten(-2).all(-1) | (a == b.flip(-2)).flatten(-2).all(-1)


def explained(W, A):
    n = A.X.shape[1]
    w, c, _ = ST.explain(dup(W, n), T, A.X.flatten(0, 1), A.y.flatten(0, 1), A.k.flatten(), A.d.flatten())
    return w.view(A.S, n, 2), c.view(A.S, n, 2, 2)


def grown(seed, streams, clock):
    """-> the banks of these streams, what was seen on the way"""
    S, tic = len(streams), time.time()
    def lap(w):
        nonlocal tic
        torch.cuda.synchronize()
        clock[w] = clock.get(w, 0) + time.time() - tic
        tic = time.time()
    A, N = ST.Problems(seed, streams, P, 0, n=4 * ST.ROWS), ST.Problems(seed, streams, 12, 1, n=ST.ROWS)
    first, seen = A.rows(0, ST.ROWS), {}
    lap("host")
    X, y, k, d = (getattr(first, f).flatten(0, 1) for f in ("X", "y", "k", "d"))
    cols = ST.relevant(X, y, k, d, fit)
    W, c, _ = ST.alone(X, y, k, cols)
    W, (w, c), _ = ST.joined(W, X, y, k, c, P)
    banks, kin0 = {"rough": ST.baked(W)}, (w.view(S, P, 2), c.view(S, P, 2, 2), first.X, first.y, first.k)
    seen["first right"] = right(kin0[1], A.columns).float().mean(1).cpu()
    lap("first four")
    W, log = ST.ripen(W, T, kin0, seed=seed)
    banks["four"], seen["kept four"] = ST.baked(W), log.cpu()
    lap("ripen four")
    for arm in ("new", "replay", "rows"):
        W, kin = banks["four"], kin0
        for stage, more in ((8, 1), (16, 2)):
            for j in range(more):
                i = (0 if stage == 8 else 1) + j
                B = first if arm == "replay" else A.rows((i + 1) * ST.ROWS, (i + 2) * ST.ROWS) if arm == "rows" else None
                if arm == "new":
                    B = object.__new__(ST.Problems)
                    B.__dict__.update(N.__dict__)
                    for f in ("X", "y", "d", "k", "columns", "q", "two"):
                        setattr(B, f, getattr(N, f)[:, 4 * i:4 * i + 4])
                w, c = explained(W, B)
                seen.setdefault(f"{arm} right", []).append(right(c, B.columns).float().mean(1).cpu())
                kin = tuple(torch.cat([a, b], 1) for a, b in zip(kin, (w, c, B.X, B.y, B.k)))
            W, log = ST.ripen(W, T, kin, seed=seed + stage)
            W = ST.baked(W)
            banks[f"{arm} {stage}"] = W
            seen.setdefault(f"{arm} kept", []).append(log.cpu())
        lap(arm)
    return banks, {q: torch.stack(v) if isinstance(v, list) else v for q, v in seen.items()}


@torch.no_grad()
def exam(banks, seed, streams, E, foreign, trust, chunk=4):
    """-> {(bank, reading, n): [S, tests] mean loss}, {(bank, n): pairs found}"""
    M, S, n0 = E.S * E.P, E.S, max(AT)
    X, y, k, d, cc = (getattr(E, f).flatten(0, 1) for f in ("X", "y", "k", "d", "columns"))
    ask, truth = slice(ST.ROWS, None), y[:, ST.ROWS:]
    out, hit = {}, {}
    def put(key, i, lp):
        out.setdefault(key, torch.zeros(M))[i.cpu()] = -lp.gather(2, truth[i][..., None])[..., 0].mean(1).float().cpu()
    ops = [ST.operations(seed, s) for s in streams]
    pairs = ST.PAIRS.cuda()
    code = lambda p: p.sort(-1).values[..., 0] * ST.D + p.sort(-1).values[..., 1]
    for i in torch.arange(M, device="cuda").split(chunk):
        m = len(i)
        rows = torch.cat([X[i, :n0], X[i][:, ask]], 1)
        R, none = ST.raw(rows, d[i])
        far = i // E.P * E.P + (i + 1) % E.P                                                 # the next problem of the stream
        def tell(Z, sets, yy, n):
            """Forecasts of the chosen sets, readouts fitted on the first n rows; Z [m, N, rows(, D)]"""
            r = torch.arange(m, device="cuda")[:, None]
            z = torch.stack([Z[r, sets[..., 0]], Z[r, sets[..., 1]]], -1) if Z.dim() == 3 else Z[r, sets]
            K = z.shape[1]
            up = lambda v: v.repeat_interleave(K, 0)
            z = z.flatten(0, 1)
            return torch.cat([ST.foretell(z[j, :n], up(yy[:, :n])[j], up(k[i])[j], z[j, n0:]) for j in torch.arange(m * K, device="cuda").split(128)]).view(m, K, -1, ST.C)
        plain = {}
        for n in AT:
            l = ST.scored(R[:, :, :n], y[i, :n], k[i]).masked_fill(none, 1e9)
            v, j = l.topk(64, 1, largest=False)
            plain[n] = (j, -trust * n * v - (~none).sum(1).float().log()[:, None])
        raws = {n: tell(R, plain[n][0], y[i], n) for n in AT}
        rawheld = {n: tell(R, plain[8][0], y[i], n) for n in AT[1:]}
        for n in AT:
            put(("plain", "", n), i, ST.mixed(raws[n], plain[n][1]))
        for b, W in banks.items():
            if b == "true":
                if foreign:
                    continue
                V = ST.values([ops[int(j) // E.P] for j in i], T, rows)
            else:
                V = ST.values([p.view(S, T, *p.shape[1:])[i // E.P].flatten(0, 1) for p in W], T, rows)
            bad = (pairs[None] >= d[i][:, None, None]).any(2).repeat(1, T)
            q = code(pairs)[None]
            told = bad | ~((q == code(cc[i][:, :2])[:, None]) | (q == code(cc[i][:, 2:])[:, None])).repeat(1, T)
            keep = {}
            for n in AT if b != "rough" else (32,):
                best = 24 if n < 128 else 8
                sets, l, size = ST.search(V[..., :n], y[i, :n], k[i], bad, best)
                w = -trust * n * l - size[:, None]
                keep[n] = (sets, w)
                f = tell(V, sets, y[i], n)
                put((b, "words", n), i, ST.mixed(f, w))
                put((b, "all", n), i, ST.mixed(torch.cat([f, raws[n]], 1), torch.cat([w, plain[n][1]], 1)))
                c = pairs[sets[:, 0] % len(pairs)]
                hit.setdefault((b, n), torch.zeros(M))[i.cpu()] = right(c, cc[i]).float().cpu()
                if n > 8 and b in ("four", "new 16", "replay 16"):
                    f = tell(V, keep[8][0], y[i], n)
                    put((b, "held", n), i, ST.mixed(torch.cat([f, rawheld[n]], 1), torch.cat([keep[8][1], plain[8][1]], 1)))
                if n == 32 and b != "rough":
                    sets, l, size = ST.search(V[..., :n], y[i, :n], k[i], told, 8, 16)
                    f = tell(V, sets, y[i], n)
                    put((b, "given", n), i, ST.mixed(f, -trust * n * l))
                    if b in ("four", "new 16", "replay 16"):
                        sets, l, size = ST.search(V[..., :n], y[far, :n], k[far], bad, 24)
                        f = tell(V, sets, y[i], n)
                        put((b, "crossed", n), i, ST.mixed(f, -trust * n * l))
    for n in AT:
        f = torch.cat([torch.logsumexp(torch.stack([DN.nets(X[i, :n], y[i, :n], k[i], X[i][:, ask], width=64, starts=4, steps=200, lr=lr, wd=.05, drop=.2, batch=min(n, 128), seed=j) for j, lr in enumerate((3e-3, 6e-3, 1e-2))]), 0) - math.log(3) for i in torch.arange(M, device="cuda").split(64)])
        put(("nets", "", n), torch.arange(M, device="cuda"), f)
    return {q: v.view(S, E.P) for q, v in out.items()}, {q: v.view(S, E.P) for q, v in hit.items()}


def table(L, foreign=False):
    for q in sorted({q[:2] for q in L}, key=lambda q: (q[1], q[0])):
        print(f"    {q[0]:10s}{q[1]:9s}", [round(float(L[(*q, n)].mean()), 4) if (*q, n) in L else None for n in AT], flush=True)


if __name__ == "__main__":
    contract.check()
    name, kw, t0 = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 4))), "GB", flush=True)
    n, seed, batch, trust, tests = int(kw.get("streams", 64)), int(kw.get("seed", 101)), int(kw.get("batch", 8)), float(kw.get("trust", .6)), int(kw.get("tests", 8))
    clock, L, H, F, seen, like, two = {}, {}, {}, {}, {}, {}, []
    add = lambda D, d: [D.setdefault(q, []).append(v) for q, v in d.items()]
    for a in range(0, n, batch):
        streams = range(a, min(n, a + batch))
        banks, s = grown(seed, streams, clock)
        add(seen, {q: v if v.dim() == 1 else v.movedim(-1, 0) for q, v in s.items()})
        add(like, {b: likeness(W, seed, streams) for b, W in banks.items()})
        banks["true"] = None
        torch.cuda.synchronize()
        t = time.time()
        E = ST.Problems(seed, streams, tests, 2)
        l, h = exam(banks, seed, streams, E, False, trust)
        add(L, l), add(H, h), two.append(E.two.cpu())
        U = ST.Problems(seed, streams, 4, 3, foreign=True)
        add(F, exam({b: banks[b] for b in ("four", "new 16", "replay 16")}, seed, streams, U, True, trust)[0])
        clock["exam"] = clock.get("exam", 0) + time.time() - t
        print("streams", a + len(streams), round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", {q: round(v) for q, v in clock.items()}, flush=True)
    L, H, F, seen, like, two = *({q: torch.cat(v) for q, v in D.items()} for D in (L, H, F, seen, like)), torch.cat(two)
    print(f"{'loss, own problems':19s}", AT), table(L)
    print("foreign problems", AT), table(F)
    print("both pairs found by the leading set", {f"{b} {m}": round(float(v.mean()), 3) for (b, m), v in H.items()})
    print("likeness to the operations", {b: round(float(v.mean()), 4) for b, v in like.items()})
    print("explained rightly on the way", {q: v.mean(0).tolist() if v.dim() > 1 else round(float(v.mean()), 3) for q, v in seen.items() if "right" in q}, flush=True)
    by = lambda b, w, m, D=L: D[(b, w, m)].mean(1)
    res = {}
    for w in ("all", "words"):
        for m in AT:
            res[f"{w} {m}: new over replay"] = pair(by("replay 16", w, m), by("new 16", w, m))
        g = lambda m: by("replay 16", w, m) - by("new 16", w, m)
        res[f"{w}: that lead at 32 over at 8"] = pair(torch.zeros(len(two)), g(32) - g(8))
        res[f"{w}: that lead at 128 over at 32"] = pair(torch.zeros(len(two)), g(128) - g(32))
        for a, b in (("new 16", "rows 16"), ("rows 16", "replay 16"), ("new 8", "replay 8"), ("new 16", "new 8"), ("replay 16", "four"), ("new 16", "four"), ("true", "new 16")):
            for m in (32, 128):
                res[f"{w} {m}: {a} over {b}"] = pair(by(b, w, m), by(a, w, m))
    for b in ("four", "replay 16", "new 16"):
        for m in (32, 128):
            res[f"{b} {m}: chosen anew over held"] = pair(by(b, "held", m), by(b, "all", m))
        res[f"{b} 32: own evidence over crossed"] = pair(by(b, "crossed", 32), by(b, "words", 32))
        res[f"{b} 32: pairs given over found"] = pair(by(b, "words", 32), by(b, "given", 32))
        for m in AT:
            res[f"{b} {m}: over plain columns"] = pair(L[("plain", "", m)].mean(1), by(b, "all", m))
            res[f"{b} {m}: over nets"] = pair(L[("nets", "", m)].mean(1), by(b, "all", m))
        res[f"foreign, {b} 32: over plain columns"] = pair(F[("plain", "", 32)].mean(1), F[(b, "all", 32)].mean(1))
    res["given 32: new over replay"] = pair(by("replay 16", "given", 32), by("new 16", "given", 32))
    res["foreign 32: new over replay"] = pair(by("replay 16", "all", 32, F), by("new 16", "all", 32, F))
    res["likeness: new over replay"] = pair(-like["replay 16"].mean(1), -like["new 16"].mean(1))
    for q, v in res.items():
        print("      ", f"{q:44s}", v, flush=True)
    m = lambda q: res[q]
    verdict = dict(new_beats_replay=m("all 32: new over replay")[1] > 0, grows_with_rows=m("all: that lead at 32 over at 8")[1] > 0, keeps_8=m("all 8: new over replay")[1] > -.01, chosen_anew=m("new 16 32: chosen anew over held")[1] > 0,
                   problems_not_rows=m("all 32: new 16 over rows 16")[1] > 0)
    print(verdict, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    key = lambda D: {" | ".join(map(str, q)): round(float(v.mean()), 4) for q, v in D.items()}
    RD.save(f"v3_growing_{name}", dict(streams=n, seed=seed, trust=trust, tests=tests, loss=key(L), foreign=key(F), pairs_found=key(H), likeness={b: round(float(v.mean()), 4) for b, v in like.items()}, results=res, verdict=verdict, seconds={q: round(v) for q, v in clock.items()}, labels=dict(first=P * ST.ROWS, new=12 * ST.ROWS, replay=0, rows=12 * ST.ROWS)))
    torch.save(dict(L=L, H=H, F=F, seen=seen, like=like, two=two), f"{RD.RUNS}/v3_growing_{name}_losses.pt")
