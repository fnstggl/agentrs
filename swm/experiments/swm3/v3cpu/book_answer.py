"""My answer to BOOK1 (results/swm3/v3cpu/DESIGN_SCALES.md, "What answers BOOK1"). Reads the public file and nothing else; every step stores its result in DIR and is skipped when it is there
  book_answer.py finds PUBLIC DIR own|alien PART PARTS      computations found in the lived problems (1,024 labels each), or in as many alien problems of the learner's own making with as many inputs
  book_answer.py language DIR own|alien NAME                a language from them: NAME fold0 .. fold3 (without those lived problems) or all0, all1
  book_answer.py past PUBLIC DIR PART PARTS                 forecasts of the lived problems with languages that do not know them, for the trust
  book_answer.py new PUBLIC DIR PART PARTS                  the asked problems, each by itself
  book_answer.py join PUBLIC DIR OUT
Arms: own; "own, words" (whole expressions met before are words too, as often as they came back among the finds); alien; person (scales and bends I wrote down); untaught (random curves, the same search); conventional (six parts); each language with the six parts under a trust learned in the lived problems. one:NAME one expression locked at 16 labels, read with 16 and 32;
graph:NAME its text: [0, [inner sums [bend, level, weight], leaves [column, scale, weight]]]; curves:NAME:scales, bends the learned curves (17 points from -1.9 to 1.9 over a column in units of rows 0 to 255, 25 points from -3 to 3 over an inner sum in
units of an even column in every input); "cut": every learned curve a straight line, all else the same. work: hypotheses looked at for the locked one, rejects included; seconds: processor time of the same. What finding the memory cost is in the steps' files"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
from swm2.investigation import sources as S                                                  # noqa: E402
from swm2.v3cpu import book as BK, chains as CH, formulas as FM, pins                         # noqa: E402

K, ASK, LOCK, ONE, FOLDS = 5, slice(256, 512), 16, (16, 32), 4
NAMES = ("own", "own, words", "alien", "person", "untaught")
file = lambda d, *a: os.path.join(d, "-".join(str(q) for q in a) + ".pt")


def kept(f, make):
    if not os.path.exists(f):
        v = make()
        torch.save(v, f + ".part")
        os.replace(f + ".part", f)
    return torch.load(f, weights_only=False)


def fold(p, n=41):
    return int(np.argsort(np.argsort(S.rng("v3 book answer", "folds").random(n)))[p] % FOLDS)


def finds(pub, d, who, part, parts):
    for p in range(len(pub["past_X"]))[int(part)::int(parts)]:
        def make():
            m, k, y = int(pub["past_d"][p]), int(pub["past_k"][p]), pub["past_y"][p].astype(int)
            X, items, t = pub["past_X"][p][:, :m].astype(np.float64), {}, time.process_time()
            c, _ = BK.store(items, "f", X, y, k)
            if who == "alien":
                n = len(c)
                items = {}
                X, y, k, _, _ = FM.problem(f"alien {p}", ("packet",), law=(n, FM.alien(n, ("packet", p))), cuts="varied")
                BK.store(items, "f", X, y, k)
            return items["f"], time.process_time() - t
        print(who, p, kept(file(d, who, p), make)[0][1], "inputs", flush=True)


def language(d, who, name, n=41):
    out = int(name[4:]) if name.startswith("fold") else None
    items = {p: torch.load(file(d, who, p), weights_only=False)[0] for p in range(n) if out is None or fold(p) != out}

    def make():
        t = time.process_time()
        L, said = CH.learned(items, seed=out if out is not None else 10 + int(name[3:]))
        L.whole, L.fresh = CH.words(said)
        return L, said, time.process_time() - t
    L, said, t = kept(file(d, who, name), make)
    print(who, name, len(L.whole), "words, new", round(L.fresh / max(L.fresh + sum(L.whole.values()), 1e-9), 3), "likeness", round(float(np.mean([q[1] for q in said.values()])), 3), f"{t:.0f} s", flush=True)


def tongue(d, who, names):
    """One language: of those named the one that says its own finds best (mean likeness on imagined rows; no label, no other problem)"""
    if who == "person":
        return CH.person()
    if who == "untaught":
        return CH.Grammar(*CH.start(seed=20 + sum(map(ord, "".join(names))) % 97))
    L = max((torch.load(file(d, who.split(",")[0], q), weights_only=False) for q in names), key=lambda v: np.mean([q[1] for q in v[1].values()]))[0]
    if "words" not in who:
        L.whole = {}
    return L


def six(U, y, k, ask):
    return {n: BK.ordinary(U, y, k, n, ask) for n in BK.AT}


def past(pub, d, part, parts):
    """Every lived problem with languages that never met it: per number of labels the six ordinary forecasts and each language's on 512 further rows"""
    for p in range(len(pub["past_X"]))[int(part)::int(parts)]:
        def make():
            m, k, y = int(pub["past_d"][p]), int(pub["past_k"][p]), pub["past_y"][p].astype(int)
            U = BK.unit(pub["past_X"][p][:, :m].astype(np.float64))
            out = {"six": {n: v.astype(np.float32) for n, v in six(U, y, k, U[512:1024]).items()}}
            for who in NAMES:
                L, start = tongue(d, who, [f"fold{fold(p)}"]), ()
                for n in BK.AT:
                    M = CH.Speaker([L], U[:n], y[:n], k, seed=p)
                    H = M.search(start)
                    start = [h for _, h in H[:12]]
                    w, P = M.forecasts(H, U[512:1024])
                    out[who, n] = np.einsum("h,hrk->rk", w, P).astype(np.float32)
            return out
        kept(file(d, "past", p), make)
        print("past", p, flush=True)


def trusts(pub, d):
    L = BK.Life({})
    for p in range(len(pub["past_X"])):
        R, y = torch.load(file(d, "past", p), weights_only=False), pub["past_y"][p][512:1024].astype(int)
        for n in BK.AT:
            O = R["six"][n].astype(float)
            arms = {"conventional": np.concatenate([O, BK.soft(O.mean(0))[None]])} | {who: np.concatenate([O, R[who, n][None], BK.soft(R[who, n].astype(float))[None]]) for who in NAMES}
            L.score(n, arms, {}, slice(None), y, 0, False)
    return L


def new(pub, d, part, parts):
    T = kept(file(d, "trust"), lambda: trusts(pub, d))
    for i in range(len(pub["new_X"]))[int(part)::int(parts)]:
        def make():
            m, k, y = int(pub["new_d"][i]), int(pub["new_k"][i]), pub["new_y"][i].astype(int)
            U, out = BK.unit(pub["new_X"][i][:, :m].astype(np.float64)), {}
            O = six(U, y, k, U[ASK])
            for n in BK.AT:
                out["arm:conventional", n] = T.mix("conventional", n, np.concatenate([O[n], BK.soft(O[n].mean(0))[None]]))
            for who in NAMES:
                L, start, t = tongue(d, who, ["all0", "all1"]), (), time.process_time()
                for n in BK.AT:
                    M = CH.Speaker([L], U[:n], y[:n], k, seed=1000 + i)
                    H = M.search(start)
                    start = [h for _, h in H[:12]]
                    w, P = M.forecasts(H, U[ASK])
                    P = np.einsum("h,hrk->rk", w, P)
                    out[f"arm:{who}", n], out[f"arm:{who}, alone", n] = T.mix(who, n, np.concatenate([O[n], P[None], BK.soft(P)[None]])), P
                    if n == LOCK:
                        h = M.lock(H, U[128:256])
                        out[f"graph:{who}"] = json.dumps([h[0], CH.listed(h[1])])
                        out[f"one:{who}"] = M.reading(h, U[:32], y, U[ASK], ONE)
                        g = json.loads(out[f"graph:{who}"])                                  # taken out and put back from its text
                        g = g[0], CH.unlisted(g[1])
                        out[f"one:{who}, cut"] = CH.Speaker([CH.straight(L)], U[:n], y[:n], k).reading(g, U[:32], y, U[ASK], ONE)
                        out[f"one:{who}, restored"] = CH.Speaker([L], U[:n], y[:n], k).reading(g, U[:32], y, U[ASK], ONE)
                        out[f"work:{who}"], out[f"seconds:{who}"] = float(M.by[0].tried), time.process_time() - t
            return out
        kept(file(d, "new", i), make)
        print("new", i, flush=True)


def join(pub, d, out):
    N, A = len(pub["new_X"]), {}
    for i in range(N):
        R, k = torch.load(file(d, "new", i), weights_only=False), int(pub["new_k"][i])
        for q, v in R.items():
            if isinstance(q, tuple):
                A.setdefault(q[0], np.zeros((N, len(BK.AT), 256, K), np.float32))[i, BK.AT.index(q[1]), :, :k] = v
            elif q.startswith("one:"):
                A.setdefault(q, np.zeros((N, len(ONE), 256, K), np.float32))[i, :, :, :k] = v
            else:
                A.setdefault(q, [None] * N)[i] = v
    for who in NAMES:
        L = tongue(d, who, ["all0", "all1"])
        A[f"curves:{who}:scales"], A[f"curves:{who}:bends"] = L.scales.numpy(), L.bends.numpy()
    np.savez_compressed(out + ".part.npz", **{q: np.array(v) if isinstance(v, list) else v for q, v in A.items()}, receipt=np.array(json.dumps(pins.preflight())))
    os.replace(out + ".part.npz", out)
    print({q: v.shape for q, v in A.items() if hasattr(v, "shape")})


if __name__ == "__main__":
    pins.preflight()
    torch.set_num_threads(1)
    a = sys.argv[1:]
    if a[0] == "language":
        os.makedirs(a[1], exist_ok=True)
        language(*a[1:])
    else:
        os.makedirs(a[2], exist_ok=True)
        {"finds": finds, "past": past, "new": new, "join": join}[a[0]](dict(np.load(a[1], allow_pickle=False)), *a[2:])
