"""Round 57 (F149, F151): one fork on the formulas of volume I. Does what the investigator writes after a paid observation, BECAUSE of where its programs fail, make the one deployed program better?
    fork57.py run OUT writer=rv blind=rb [key=5 horizons=8:16:32,32:64:128 million=1 seconds=60 share=.5 part=12 formulas=all]        resumable by group
    fork57.py read OUT          fork57.py export OUT FILE.npz
Common to all arms: the first labels, one ordinary search on them, its forecasts for every open row (written down before a row is paid), the rows bought where its rival programs disagree, the programs it holds. Then the paths part, equal
seconds each. ONE program is locked at the middle label count; it is fitted afresh (borders, order of names, noise; nothing else is ever fitted) at the middle and at the large count, rows the same for every arm."""
import itertools
import math
import os
import sys
import time

import numpy as np
import torch

import evidence
import physics as PH
import revise as RV
from swm2.v3gpu import contract, formulae as FM, records as RD, reviser as RE

ARMS = ("investigator", "failures swapped", "trained blind", "ordinary search", "pooled restart", "graph from before")
clock = lambda: (torch.cuda.synchronize(), time.time())[1]


def fitted(programs, p, rows, y):
    """Programs (lists of words) as standalone artifacts: fitted on these rows only -> loss on the judge's questions, chances"""
    L = max(len(q) for q in programs)
    q = torch.tensor([list(z) + [0] * (L - len(z)) for z in programs], device="cuda")
    n, out = len(rows), []
    for i in q.split(8):
        v, fine = FM.run(i, torch.cat([p["X"][rows], p["Z"], p["X"][-256:]])[None], torch.zeros(len(i), dtype=torch.long, device="cuda"))
        ref = v[:, n:n + len(p["Z"])]
        _, P = FM.whole(FM.scores(v[:, :n], ref), y, p["k"], FM.scores(ref, ref))
        out.append(torch.where(fine[:, None, None], P, torch.ones_like(P) / p["k"]))
    P = torch.cat(out)
    return [float(PH.lost(P[i], p["yq"])) for i in range(len(P))], P


def spend(S, G, seconds, share):
    spent = wrote = 0.
    while spent < seconds:
        t = clock()
        if G is not None and wrote <= share * spent:
            G.revise()
            wrote += clock() - t
        else:
            S.go(5)
        spent += clock() - t
    return spent, wrote


def bought(S, X, Y, j, lot):
    """``lot`` more rows, each where the programs held now disagree with the most confidence; forecasts first, then the label -> rows, log chance the mixture had given each label"""
    B, b, taken = len(j), torch.arange(len(j), device="cuda"), torch.zeros(Y.shape, dtype=torch.bool, device="cuda").scatter(1, j, True)
    T, w = S.answer(X, others=X, apart=True)
    rows, said = [], []
    for _ in range(lot):
        m = torch.einsum("bn,bnmk->bmk", w.exp(), T)
        told = -(m * m.log()).sum(2) + torch.einsum("bn,bnm->bm", w.exp(), (T * T.log()).sum(3))
        r = told.masked_fill(taken, -1).argmax(1)
        taken[b, r] = True
        hit = T[b, :, r].gather(2, Y[b, r][:, None, None].expand(-1, T.shape[1], 1))[..., 0].log()
        said.append(torch.logsumexp(w + hit, 1))
        w = torch.log_softmax(w + hit, 1)
        rows.append(r)
    return torch.cat([j, torch.stack(rows, 1)], 1), torch.stack(said, 1)


@torch.no_grad()
def group(some, key, horizon, nets, seconds, share, million, write=512, heat=1., islands=16, wide=1024):
    first, lock, far = horizon
    B, k, b = len(some), some[0]["k"], torch.arange(len(some), device="cuda")
    X, Y, Z = (torch.stack([p[q] for p in some]) for q in ("X", "y", "Z"))
    d, at, out = torch.tensor([p["d"] for p in some], device="cuda"), lambda T, j: T[b[:, None], j], {}
    kw = dict(islands=islands, wide=wide, probe=X[:, -64:])
    j, t0, rounds = torch.arange(first, device="cuda").expand(B, -1), clock(), max(1, int(million * 1e6 / (islands * wide)))
    S, said = FM.Search(at(X, j), at(Y, j), k, d, 7 * key + first, **kw).go(rounds), []
    while j.shape[1] < lock:                                                                 # the common path
        before = S.fork() if j.shape[1] + 8 >= lock else None
        j, q = bought(S, X, Y, j, 8)
        said.append(q)
        S.more(at(X, j), at(Y, j))
        if j.shape[1] < lock:
            S.go(rounds)
    common = clock() - t0
    g = torch.Generator("cuda").manual_seed(31 * key + lock)
    taken = torch.zeros(Y.shape, device="cuda").scatter(1, j, 9.)
    more = torch.cat([j, (torch.rand(Y.shape, device="cuda", generator=g) + taken).topk(far - lock, 1, largest=False).indices], 1)      # further labels by chance, the same for all
    shown = RE.Guided(S, None, None).holds()
    free = X[:, -256:]                                                                       # inputs without labels: what the lock is chosen on, never the judge's questions

    def deployed(A):
        """-> chances of the mixture at the questions, values there, programs, number of the one that is locked"""
        P, l = A.answer(torch.cat([free, Z], 1), others=X, apart=True)
        return torch.einsum("bn,bnmk->bmk", l.exp(), P[:, :, 256:]), A.values[:, :, 256:], A.programs, FM.locked(P[:, :, :256], l)
    base = deployed(S)
    for a in ARMS:
        if a == "graph from before":
            A, G, sec = before.fork(), None, seconds                                         # the same work without the last eight labels; its program is fitted on all rows like every other
        elif a == "pooled restart":
            A, G, sec = None, None, seconds + common
        else:
            A = S.fork()
            G = None if a == "ordinary search" else RE.Guided(A, nets[a == "trained blind"], torch.Generator("cuda").manual_seed(5), {"investigator": "own", "failures swapped": "swapped", "trained blind": "none"}[a], write, heat)
            sec = seconds
        run = 0 if A is None else A.worked
        t = clock()
        if A is None:
            A = FM.Search(at(X, j), at(Y, j), k, d, 7 * key + 1, **kw)
        lost_ = clock() - t
        spent, wrote = spend(A, G, sec * B / 12 - lost_, share)
        F, v, prog, top = deployed(A)
        for i, p in enumerate(some):
            q = [w for w in prog[i, int(top[i])].tolist() if w > 0]
            near, wide_ = (fitted([q] + FM.severed(q), p, r[i], Y[i, r[i]]) for r in (j, more))
            again = [fitted([q], p, r[i], Y[i, r[i]])[0][0] for r in (j, more)]
            out[p["name"], lock, a] = dict(one=(near[0][0], wide_[0][0]), cut=(near[0][1:], wide_[0][1:]), restored=again, chances=(near[1][0].half().cpu(), wide_[1][0].half().cpu()), mixture=float(PH.lost(F[i], p["yq"])),
                                           program=q, text=FM.text(q), alike=float(PH.alike(v[i][top[i]][None], p["value"][PH.ROWS:])[0]), was_held=bool((shown[0][i] == torch.tensor(q + [0] * (RE.L - len(q)), device="cuda")).all(1).any()),
                                           run=A.worked - run, written=G.written if G else 0, taken=G.taken if G else 0., spent=spent + lost_, wrote=wrote)
    for i, p in enumerate(some):
        q = [w for w in base[2][i, int(base[3][i])].tolist() if w > 0]
        out[p["name"], lock, "common state"] = dict(one=tuple(fitted([q], p, r[i], Y[i, r[i]])[0][0] for r in (j, more)), program=q, text=FM.text(q), rows=j[i].cpu(), more=more[i].cpu(), said=torch.cat(said, 1)[i].cpu(), held=shown[0][i].cpu(),
                                                    on=shown[-1][i].cpu(), seconds=common, told=tuple(float(PH.lost(FM.whole(p["t"][None, r[i]], Y[i, r[i]], k, p["t"][None, PH.ROWS:])[1][0], p["yq"])) for r in (j, more)), k=k, noise=p["noise"], d=p["d"])
    return out


def families(names):
    """Judge only: formulas that order their inputs alike up to the names of the inputs and turning round are one family"""
    X = 1 + 4 * torch.rand(256, 9, dtype=torch.float64, generator=torch.Generator().manual_seed(9))
    mult, seen, out = torch.randint(-2 ** 62, 2 ** 62, (256,), generator=torch.Generator().manual_seed(8)), {}, []
    for z in names:
        m, f = PH.F[z]
        keys = []
        for o in itertools.permutations(range(m)) if m <= 6 else [tuple(range(m))]:
            r = f(*X[:, list(o)].T).argsort().argsort()
            keys += [int((r * mult).sum()), int(((255 - r) * mult).sum())]
        out.append(seen.setdefault(min(keys), len(seen)))
    return out


def read(R, say):
    names = sorted({q[0] for q in R})
    fam = families(names)
    many = len(set(fam))
    by = lambda v: torch.tensor([np.mean([x for x, f in zip(v, fam) if f == h]) for h in range(many)])
    say(len(names), "formulas,", many, "families; every interval over families")
    for lock in sorted({q[1] for q in R}):
        c = [R[z, lock, "common state"] for z in names]
        arms = [a for a in ARMS if (names[0], lock, a) in R]
        for f in (0, 1):
            say(f"locked at {lock}, fitted on {len(c[0]['rows' if f == 0 else 'more'])}: ONE program", {a: (round(float(np.mean([R[z, lock, a]['one'][f] for z in names])), 3), "the law", sum(R[z, lock, a]["alike"] > .99 for z in names)) for a in arms},
                "common state", round(float(np.mean([q["one"][f] for q in c])), 3), "told", round(float(np.mean([q["told"][f] for q in c])), 3))
            v = {a: by([R[z, lock, a]["one"][f] for z in names]) for a in arms}
            for a in arms[1:]:
                say(f"     investigator better than {a}:", [round(float(q), 4) for q in evidence.pair(v[a], v[arms[0]], many)])
            w = by([np.mean(R[z, lock, arms[0]]["cut"][f] or [R[z, lock, arms[0]]["one"][f]]) for z in names])
            say("     one connection cut (mean of all cuts):", [round(float(q), 4) for q in evidence.pair(w, v[arms[0]], many)], " restored, largest difference:", max(abs(R[z, lock, a]["restored"][f] - R[z, lock, a]["one"][f]) for z in names for a in arms))
        say("   mixtures (told, not credited)", {a: round(float(np.mean([R[z, lock, a]["mixture"] for z in names])), 3) for a in arms}, " locked program held before the fork:", {a: sum(R[z, lock, a]["was_held"] for z in names) for a in arms})
        say("   programs run, written (thousands a problem)", {a: (round(np.mean([R[z, lock, a]["run"] for z in names]) / 1e3), round(np.mean([R[z, lock, a]["written"] for z in names]) / 1e3, 1)) for a in arms}, " log chance given to a label before it was paid",
            round(float(torch.cat([q["said"] for q in c]).mean()), 3))


def export(d, path):
    """Plain arrays for another program to grade: the problems, the rows paid, every locked program in words (0 none, then the names in ``words``; postfix), its chances, bills and the forecasts written down before a label was paid"""
    R, key = d["R"], int(d["set"].get("key", 5))
    names, locks = sorted({q[0] for q in R}), sorted({q[1] for q in R})
    P = [PH.problem(z, key) for z in names]
    pad = lambda q: q + [0] * (RE.L - len(q))
    out = dict(formulas=np.array(names), family=np.array(families(names)), words=np.array(FM.NAMES), locks=np.array(locks), k=np.array([p["k"] for p in P]), d=np.array([p["d"] for p in P]), noise=np.array([p["noise"] for p in P]),
               **{q: torch.stack([p[q] for p in P]).cpu().numpy() for q in ("X", "y", "Z", "yq")})
    for n in locks:
        C = [R[z, n, "common state"] for z in names]
        out |= {f"{n}/rows": torch.stack([c["rows"] for c in C]).numpy(), f"{n}/more": torch.stack([c["more"] for c in C]).numpy(), f"{n}/foretold": torch.stack([c["said"] for c in C]).numpy(),
                f"{n}/held": torch.stack([c["held"] for c in C]).numpy(), f"{n}/held_on": torch.stack([c["on"] for c in C]).numpy(), f"{n}/common_seconds": np.array([c["seconds"] for c in C])}
        for a in [q for q in ARMS if (names[0], n, q) in R]:
            r, b = [R[z, n, a] for z in names], f"{n}/{a}/"
            out |= {b + "program": np.array([pad(q["program"]) for q in r]), b + "loss": np.array([q["one"] for q in r]), b + "restored": np.array([q["restored"] for q in r]), b + "mixture_loss": np.array([q["mixture"] for q in r]),
                    b + "cut": np.array([[np.mean(v) if v else np.nan for v in q["cut"]] for q in r]), b + "bill": np.array([[q["run"], q["written"], q["spent"], q["wrote"]] for q in r])}
            for f in (0, 1):
                c = np.zeros((len(names), PH.ASKED, 5), np.float16)
                for i, q in enumerate(r):
                    c[i, :, :P[i]["k"]] = q["chances"][f].numpy()
                out[b + f"chances{f}"] = c
    np.savez_compressed(path, **out)
    return len(out)


if __name__ == "__main__":
    contract.check()
    what, dest, *a = sys.argv[1:]
    rest, kw, say = [q for q in a if "=" not in q], dict(q.split("=", 1) for q in a if "=" in q), (lambda *q: print(*q, flush=True))
    if what == "run":
        say("card", RD.cap(float(kw.get("gb", 6))), "GB")
        t0, part = time.time(), int(kw.get("part", 12))
        names = PH.NAMES if kw.get("formulas", "all") == "all" else PH.NAMES[::int(kw["formulas"][5:])]
        (w, i), (bl, i2) = RV.loaded(kw["writer"]), RV.loaded(kw["blind"])
        say("writer at step", i, " blind at step", i2)
        P = [PH.problem(z, int(kw.get("key", 5))) for z in names]
        R = torch.load(dest, weights_only=False)["R"] if os.path.exists(dest) else {}
        for h in kw.get("horizons", "8:16:32,32:64:128").split(","):
            h = tuple(int(q) for q in h.split(":"))
            for k in range(2, 6):
                ps = [p for p in P if p["k"] == k]
                for g in range(0, len(ps), part):
                    some = ps[g:g + part]
                    if all((p["name"], h[1], ARMS[-1]) in R for p in some):
                        continue
                    R |= group(some, int(kw.get("key", 5)), h, (w, bl), float(kw.get("seconds", 60)), float(kw.get("share", .5)), float(kw.get("million", 1)))
                    torch.save(dict(R=R, set=kw, steps=(i, i2)), dest)
                    say(f"  {h} k {k}", {a: round(float(np.mean([R[p['name'], h[1], a]['one'][0] for p in some])), 3) for a in ARMS}, round(time.time() - t0), "s")
        read(R, say)
        say("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")
    if what == "read":
        read(torch.load(dest, weights_only=False)["R"], say)
    if what == "export":
        RD.cap(2)
        say("arrays", export(torch.load(dest, weights_only=False), rest[0]))
