"""Do NEW problems make better operations than equally long replay of the first four? (R000056/F104, R000057/F105, round 39) python growing.py NAME practice|LOCK seed=.. [streams=64 batch=32 tests=8]      LOCK: record of a practice run, whose trust and ordinary rival are used
World and learner: swm2.v3gpu.streams. A stream = one independent training. After four problems (words found and ripened) its state is forked; every fork gets the same number of explain calls, batches, updates and looks at kept-back rows:
  new      problems 5 to 8, then 9 to 16               replay   the first four again (and again three times), explained anew with the present words
  rows     the first four with 1024 NEW rows each time: as many new labels as ``new``, no new problem
  four     frozen after four          rough   before any ripening          true   the operations themselves (ceiling)
Exam: fresh problems of the stream (new readouts, columns, classes; nobody says which columns belong together) and foreign ones (operations of another stream). From the first n of the same rows:
  words    mixture over the sets of two words on pairs of columns, by the rows left out          all      those and every set of one to four plain columns, by evidence          deployed  that with twelve tempered networks
  held     at 32 and 128 rows: sets and weights as after 8 rows, only the readouts fitted again          weighed again  those 64 sets, weights from all rows: a runner-up may take the lead          crossed  chosen on another problem's labels
  given    the two pairs said, diagnostic only          second score / both scores  the same 64 sets weighed by small networks on kept-back parts of the same rows (R000058/F106)
  .., share fixed   held, weighed again, searched with the plain columns' forecasts and their whole share the same for all three          one ..   ONE binding with its readout, no averaging: held, weighed again, searched, crossed, drawn blindly (R000059/F107)
  ordinary plain columns and twelve small networks, tempered and blended for every number of rows as was best on practice streams (deployed: on the same grid)
Growth from 8 to 32 rows and harm at 8 are read on ``words``: at 8 rows the blend may leave the operations out altogether, and then a lead that grows would mean nothing.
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
NAMES = ("angle", "wave", "bump", "larger", "length", "smaller size", "product", "cosine")   # streams.KNOWN
THREE = ("four", "replay 16", "new 16")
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


TAUS, BLENDS = (.1, .2, .35, .5, .75, 1.), (0., .25, .5, .75, 1.)


@torch.no_grad()
def exam(banks, seed, streams, E, foreign, trusts, locked, chunk=8):
    """-> {(bank, reading, n): [S, tests] mean loss}, {(bank, note, n): [S, tests]}. ``trusts``: one when locked, several on practice streams"""
    M, S, n0 = E.S * E.P, E.S, max(AT)
    X, y, k, d, cc = (getattr(E, f).flatten(0, 1) for f in ("X", "y", "k", "d", "columns"))
    ask, truth = slice(ST.ROWS, None), y[:, ST.ROWS:]
    out, note = {}, {}
    def put(key, i, lp):
        out.setdefault(key, torch.zeros(M))[i.cpu()] = -lp.gather(2, truth[i][..., None])[..., 0].mean(1).float().cpu()
    def say(key, i, v):
        note.setdefault(key, torch.zeros(M))[i.cpu()] = v.float().cpu()
    ops, main = [ST.operations(seed, s) for s in streams], trusts[0]
    pairs = ST.PAIRS.cuda()
    code = lambda p: p.sort(-1).values[..., 0] * ST.D + p.sort(-1).values[..., 1]
    nets, plain_ = {}, {}
    for n in AT:
        nets[n] = torch.cat([torch.logsumexp(torch.stack([DN.nets(X[i, :n], y[i, :n], k[i], X[i][:, ask], width=64, starts=4, steps=200, lr=lr, wd=.05, drop=.2, batch=min(n, 128), seed=j) for j, lr in enumerate((3e-3, 6e-3, 1e-2))]), 0) - math.log(3)
                             for i in torch.arange(M, device="cuda").split(64)])
    for i in torch.arange(M, device="cuda").split(chunk):
        m, r = len(i), torch.arange(len(i), device="cuda")[:, None]
        rows = torch.cat([X[i, :n0], X[i][:, ask]], 1)
        R, none = ST.raw(rows, d[i])
        far = i // E.P * E.P + (i + 1) % E.P                                                 # the next problem of the stream
        chosen = lambda Z, sets: torch.stack([Z[r, sets[..., 0]], Z[r, sets[..., 1]]], -1) if Z.dim() == 3 else Z[r, sets]
        def tell(Z, sets, n):
            """Forecasts of the chosen sets, readouts fitted on the first n rows; Z [m, N, rows(, D)]"""
            z = chosen(Z, sets)
            K = z.shape[1]
            z, a, b = z.flatten(0, 1), y[i, :n].repeat_interleave(K, 0), k[i].repeat_interleave(K, 0)
            return torch.cat([ST.foretell(z[j, :n], a[j], b[j], z[j, n0:]) for j in torch.arange(m * K, device="cuda").split(2 ** 24 // (n * 512))]).view(m, K, -1, ST.C)
        def blended(who, b, w_, n, i, p):
            """With the tempered networks, the same grid for the ordinary rival and for the learner"""
            for a, w in [(a, w) for a in TAUS for w in BLENDS] if locked is None else [locked[who][str(n)]]:
                q = torch.log_softmax((nets[n][i] * a).masked_fill(torch.arange(ST.C, device="cuda")[None, None] >= k[i][:, None, None], -1e9), 2)
                put((b, w_ if locked else f"{w_}|{a} {w}", n), i, torch.logaddexp(p + math.log(max(w, 1e-9)), q + math.log(max(1 - w, 1e-9))))
        many = (~none).sum(1).float().log()[:, None]
        plain, raws, at8 = {}, {}, None
        for n in AT:
            v, j = ST.scored(R[:, :, :n], y[i, :n], k[i]).masked_fill(none, 1e9).topk(64, 1, largest=False)
            plain[n], raws[n] = (j, -n * v), tell(R, j, n)
            for t in trusts:
                p = ST.mixed(raws[n], t * plain[n][1])
                put(("plain", f"@{t}", n), i, p)
                if t == main:
                    blended("ordinary", "ordinary", "", n, i, p)
        rawheld = {n: tell(R, plain[8][0], n) for n in AT[1:]}
        rawnew = {n: -n * ST.scored(chosen(R, plain[8][0])[:, :, :n], y[i, :n], k[i]).masked_fill(none[r, plain[8][0]], 1e9) for n in AT[1:]}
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
            whole = lambda f, e, size, g, h, t: ST.mixed(torch.cat([f, g], 1), torch.cat([t * e - size[:, None], t * h - many], 1))
            old = None
            for n in AT if b != "rough" else (32,):
                sets, l, size = ST.search(V[..., :n], y[i, :n], k[i], bad, 24 if n < 128 else 8)
                f = tell(V, sets, n)
                for t in trusts:
                    put((b, "words" if t == main else f"words@{t}", n), i, ST.mixed(f, -t * n * l))
                    p = whole(f, -n * l, size, raws[n], plain[n][1], t)
                    put((b, "all" if t == main else f"all@{t}", n), i, p)
                    if t == main and b != "rough":
                        blended("deployed", b, "deployed", n, i, p)
                hit = right(pairs[sets[:, 0] % len(pairs)], cc[i])
                say((b, "pairs", n), i, hit)
                if n == 8:
                    old = sets, -8 * l, size
                elif b in THREE:
                    f8 = tell(V, old[0], n)
                    put((b, "held", n), i, whole(f8, *old[1:], rawheld[n], plain[8][1], main))
                    e = -n * ST.scored(chosen(V, old[0])[:, :, :n], y[i, :n], k[i])
                    put((b, "weighed again", n), i, whole(f8, e, old[2], rawheld[n], rawnew[n], main))
                    # R000059/F107: the plain columns and their whole share the same for all three, that of eight rows; then ONE binding, no averaging at all
                    share = torch.logsumexp(torch.cat([main * old[1] - old[2][:, None]], 1), 1) - torch.logsumexp(torch.cat([main * old[1] - old[2][:, None], main * plain[8][1] - many], 1), 1)
                    rest = torch.log1p(-share.exp().clamp(max=1 - 1e-6))
                    lead = {"held": (old[0][:, 0], f8[:, 0], ST.mixed(f8, main * old[1])), "weighed": (old[0][r[:, 0], e.argmax(1)], f8[r[:, 0], e.argmax(1)], ST.mixed(f8, main * e)), "searched": (sets[:, 0], f[:, 0], ST.mixed(f, -main * n * l))}
                    names = lambda q: (code(pairs[q % len(pairs)]) * T + q // len(pairs)).sort(1).values
                    for w, (q, fit1, mix) in lead.items():
                        put((b, f"{w}, share fixed", n), i, torch.logaddexp(mix + share[:, None, None], ST.mixed(raws[n], main * plain[n][1]) + rest[:, None, None]))
                        put((b, f"one {w}", n), i, fit1)
                        say((b, f"one {w}: another binding than after 8", n), i, (names(q) != names(old[0][:, 0])).any(1))
                        say((b, f"one {w}: right pairs", n), i, right(pairs[q % len(pairs)], cc[i]))
                if n == 32 and b != "rough":
                    s2, l2, _ = ST.search(V[..., :n], y[i, :n], k[i], told, 8, 16)
                    put((b, "given", n), i, ST.mixed(tell(V, s2, n), -main * n * l2))
                    say((b, "search miss", n), i, ~hit & (l2[:, 0] < l[:, 0] - 1e-6)), say((b, "outranked", n), i, ~hit & (l2[:, 0] >= l[:, 0] - 1e-6))
                    if b in THREE:
                        s3, l3, size3 = ST.search(V[..., :n], y[far, :n], k[far], bad, 24)
                        f3 = tell(V, s3, n)
                        put((b, "crossed", n), i, ST.mixed(f3, -main * n * l3)), put((b, "one crossed", n), i, f3[:, 0])
                        g = torch.Generator("cuda").manual_seed(int(i[0]))
                        luck = torch.rand(bad.shape, device="cuda", generator=g).masked_fill(bad, -1)
                        q1 = luck.argmax(1)                                                  # a binding drawn blindly: the columns are shuffled, no selector without the labels can do better
                        p1 = pairs[q1 % len(pairs)]
                        q2 = luck.masked_fill((pairs[None, :, :, None] == p1[:, None, None]).flatten(2).any(2).repeat(1, T), -1).argmax(1)      # four different columns, as in every problem (R000060/F108)
                        put((b, "one drawn", n), i, tell(V, torch.stack([q1, q2], 1)[:, None], n)[:, 0])
                        z = chosen(V, sets)[:, :, :n].flatten(0, 1)
                        c = ST.folds(z, y[i, :n].repeat_interleave(64, 0), k[i].repeat_interleave(64, 0)).view(m, 64)
                        put((b, "second score", n), i, ST.mixed(f, -main * n * c)), put((b, "both scores", n), i, ST.mixed(f, -main * n * (c + l) / 2))
    return {q: v.view(S, E.P) for q, v in out.items()}, {q: v.view(S, E.P) for q, v in note.items()}


def table(L):
    for q in sorted({q[:2] for q in L}, key=lambda q: (q[1], q[0])):
        print(f"    {q[0]:10s}{q[1]:14s}", [round(float(L[(*q, n)].mean()), 4) if (*q, n) in L else None for n in AT], flush=True)


def lock(L):
    """On practice streams: one trust for all numbers of rows; how networks and tempering enter, for every number of rows, once for the ordinary rival and once for all banks of the learner"""
    grid = [(a, w) for a in TAUS for w in BLENDS]
    t = min((.6, .3, 1.), key=lambda t: sum(float(L[(b, "all" if t == .6 else f"all@{t}", n)].mean()) for b in THREE for n in AT))
    o = {str(n): min(grid, key=lambda q: float(L[("ordinary", f"|{q[0]} {q[1]}", n)].mean())) for n in AT}
    d = {str(n): min(grid, key=lambda q: sum(float(L[(b, f"deployed|{q[0]} {q[1]}", n)].mean()) for b in THREE)) for n in AT}
    return dict(trust=t, ordinary=o, deployed=d)


if __name__ == "__main__":
    contract.check()
    name, what, kw, t0 = sys.argv[1], sys.argv[2], dict(x.split("=", 1) for x in sys.argv[3:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 4))), "GB", flush=True)
    n, seed, batch, tests = int(kw.get("streams", 64)), int(kw["seed"]), int(kw.get("batch", 32)), int(kw.get("tests", 8))
    locked = None if what == "practice" else RD.facts(f"v3_growing_{what}")["locked"]        # what: "practice", or the record of a practice run
    trusts = (.6, .3, 1.) if locked is None else (locked["trust"],)
    clock, L, H, F, seen, like, two, kept = {}, {}, {}, {}, {}, {}, [], {}
    add = lambda D, d: [D.setdefault(q, []).append(v) for q, v in d.items()]
    grew = []
    for a in range(0, n, batch):                                                             # all streams grow first and their words are stored before any exam (the run of 08:55 lost them)
        streams = range(a, min(n, a + batch))
        banks, s = grown(seed, streams, clock)
        grew.append((streams, banks))
        add(seen, {q: v if v.dim() == 1 else v.movedim(-1, 0) for q, v in s.items()})
        add(like, {b: likeness(W, seed, streams) for b, W in banks.items()})
        for b, W in banks.items():
            kept.setdefault(b, []).append([p.half().cpu() for p in W])
        print("grown", a + len(streams), round(time.time() - t0), "s", flush=True)
    torch.save(dict(words=kept, seed=seed, streams=n), f"{RD.RUNS}/v3_growing_{name}_words.pt")
    for streams, banks in grew:
        banks["true"] = None
        torch.cuda.synchronize()
        t = time.time()
        E = ST.Problems(seed, streams, tests, 2)
        l, h = exam(banks, seed, streams, E, False, trusts, locked)
        add(L, l), add(H, h), two.append(E.two.cpu())
        U = ST.Problems(seed, streams, 4, 3, foreign=True)
        add(F, exam({b: banks[b] for b in THREE}, seed, streams, U, True, trusts, locked)[0])
        clock["exam"] = clock.get("exam", 0) + time.time() - t
        print("streams", streams[-1] + 1, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", {q: round(v) for q, v in clock.items()}, flush=True)
    L, H, F, seen, like, two = *({q: torch.cat(v) for q, v in D.items()} for D in (L, H, F, seen, like)), torch.cat(two)
    if locked is None:
        found = lock(L)
        print("locked", found, flush=True)
        for D in (L, F):
            for b, w, m in [q for q in D if "|" in q[1]]:
                v, w = D.pop((b, w, m)), w.split("|")
                if w[1] == "{} {}".format(*found[w[0] or "ordinary"][str(m)]):
                    D[(b, w[0], m)] = v
    print(f"{'loss, own problems':24s}", AT), table(L)
    print("foreign problems", AT), table(F)
    print("notes", {f"{b} {w} {m}": round(float(v.mean()), 3) for (b, w, m), v in H.items()})
    print("likeness to the operations", {b: round(float(v.mean()), 4) for b, v in like.items()})
    print("explained rightly on the way", {q: [round(float(x), 3) for x in v.mean(0)] if v.dim() > 1 else round(float(v.mean()), 3) for q, v in seen.items() if "right" in q}, flush=True)
    by, zero = lambda b, w, m, D=L: D[(b, w, m)].mean(1), torch.zeros(n)
    res = {}
    for w in ("deployed", "all", "words"):
        for m in AT:
            res[f"{w} {m}: new over replay"] = pair(by("replay 16", w, m), by("new 16", w, m))
        g = lambda m: by("replay 16", w, m) - by("new 16", w, m)
        res[f"{w}: that lead at 32 over at 8"], res[f"{w}: that lead at 128 over at 32"] = pair(zero, g(8) - g(32)), pair(zero, g(32) - g(128))
        for a, b in (("new 16", "rows 16"), ("rows 16", "replay 16"), ("new 8", "replay 8"), ("new 16", "new 8"), ("replay 16", "four"), ("new 16", "four"), ("true", "new 16")):
            for m in (32, 128):
                res[f"{w} {m}: {a} over {b}"] = pair(by(b, w, m), by(a, w, m))
    for b in THREE:
        for m in (32, 128):
            res[f"{b} {m}: searched anew over held"] = pair(by(b, "held", m), by(b, "all", m))
            res[f"{b} {m}: weighed again over held"] = pair(by(b, "held", m), by(b, "weighed again", m))
            res[f"{b} {m}: searched anew over weighed again"] = pair(by(b, "weighed again", m), by(b, "all", m))
            for w in ("share fixed", "one"):
                say_ = (lambda v: f"one {v}") if w == "one" else (lambda v: f"{v}, share fixed")
                res[f"{b} {m}, {w}: weighed again over held"], res[f"{b} {m}, {w}: searched over weighed again"] = pair(by(b, say_("held"), m), by(b, say_("weighed"), m)), pair(by(b, say_("weighed"), m), by(b, say_("searched"), m))
                res[f"{b} {m}, {w}: searched over held"] = pair(by(b, say_("held"), m), by(b, say_("searched"), m))
        res[f"{b} 32, one: own evidence over crossed"], res[f"{b} 32, one: searched over drawn"] = pair(by(b, "one crossed", 32), by(b, "one searched", 32)), pair(by(b, "one drawn", 32), by(b, "one searched", 32))
        res[f"{b} 32: own evidence over crossed"] = pair(by(b, "crossed", 32), by(b, "words", 32))
        res[f"{b} 32: pairs given over found"] = pair(by(b, "words", 32), by(b, "given", 32))
        res[f"{b} 32: second score over first"], res[f"{b} 32: both scores over first"] = pair(by(b, "words", 32), by(b, "second score", 32)), pair(by(b, "words", 32), by(b, "both scores", 32))
        for m in AT:
            res[f"{b} {m}: over the ordinary rival"] = pair(L[("ordinary", "", m)].mean(1), by(b, "deployed", m))
        for m in AT:
            res[f"foreign, {b} {m}: over the ordinary rival"] = pair(F[("ordinary", "", m)].mean(1), F[(b, "deployed", m)].mean(1))
    res["given 32: new over replay"] = pair(by("replay 16", "given", 32), by("new 16", "given", 32))
    res["foreign 32: new over replay"] = pair(by("replay 16", "deployed", 32, F), by("new 16", "deployed", 32, F))
    res["likeness: new over replay"] = pair(-like["replay 16"].mean(1), -like["new 16"].mean(1))
    for q, v in res.items():
        print("      ", f"{q:58s}", v, flush=True)
    which = torch.tensor([[next((j for j, g in enumerate(ST.KNOWN) if f is g), -1) for f in ST.operations(seed, s)] for s in range(n)])      # for the host: which operations have a name
    used = which.gather(1, two.long().flatten(1)).view(n, tests, 2)
    by_op = {(NAMES[j] if j >= 0 else "drawn afresh"): {b: [round(float(L[(b, "deployed", m)][(used == j).any(2)].mean()), 4) for m in (32, 128)] for b in (*THREE, "true")} | {"problems": int((used == j).any(2).sum())} for j in range(-1, len(NAMES)) if (used == j).any()}
    print("by operation, 32 and 128 rows")
    for q, v in by_op.items():
        print("      ", f"{q:14s}", v, flush=True)
    m = lambda q: res[q]
    verdict = dict(new_beats_replay=m("deployed 32: new over replay")[1] > 0, grows_with_rows=m("words: that lead at 32 over at 8")[1] > 0, keeps_8=min(m("words 8: new over replay")[1], m("deployed 8: new over replay")[1]) > -.01, binding_chosen_anew_by_labels=min(m("new 16 32, one: searched over held")[1], m("new 16 32, one: own evidence over crossed")[1], m("new 16 32, one: searched over drawn")[1]) > 0,
                   problems_not_rows=m("deployed 32: new 16 over rows 16")[1] > 0, binding_limits=m("new 16 32: pairs given over found")[1] > .02, scoring_at_fault=m("new 16 32: second score over first")[1] > 0 or m("new 16 32: both scores over first")[1] > 0)
    print(verdict, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    key = lambda D: {" | ".join(map(str, q)): round(float(v.mean()), 4) for q, v in D.items()}
    RD.save(f"v3_growing_{name}", dict(what=what, streams=n, seed=seed, locked=locked or found, tests=tests, loss=key(L), foreign=key(F), notes=key(H), likeness={b: round(float(v.mean()), 4) for b, v in like.items()}, by_operation=by_op, results=res, verdict=verdict,
                                       seconds={q: round(v) for q, v in clock.items()}, labels=dict(first=P * ST.ROWS, new=12 * ST.ROWS, replay=0, rows=12 * ST.ROWS), complete=all(len(v) == n and bool(torch.isfinite(v).all()) for D in (L, F, H) for v in D.values())))
    torch.save(dict(L=L, H=H, F=F, seen=seen, like=like, two=two, which=which, words=kept), f"{RD.RUNS}/v3_growing_{name}_losses.pt")
