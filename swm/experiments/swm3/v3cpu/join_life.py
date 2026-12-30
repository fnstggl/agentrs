"""Operations found once, kept, and used on later problems (results/swm3/v3cpu/DESIGN_PLANES.md, act two)
  join_life.py live SALT GROWTH_DIR DIR KIND LIFE     one life of 28 problems with 256 labels each; KIND own (formulas of volume I) or alien (functions no book holds, as many inputs)
  join_life.py ask SALT GROWTH_DIR DIR PART PARTS     the 33 laws of the later volumes, 16 to 128 labels, with the operations of the lives
  join_life.py read DIR
In a life every problem is first forecast with what is held (sums; sums and kept operations) on its last 64 labels, which nothing has seen; then a new operation is proposed from its first 192. It is kept when it foretells the 64 better than the sums and than every operation held, by MARGIN a label;
when an operation already held does so, that one is counted once more and revised on all problems it served"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
import growth as GR                                                                          # noqa: E402
from swm2.v3cpu import book as BK, chains as CH, correction as CO, formulas as FM, joins as JO, pins, planes as PL, readers as RE, revise as RV      # noqa: E402

PAID, FIT, MARGIN, AT, REV = 256, 192, .05, (16, 32, 64, 128), 8
LATER = [n for n in FM.F if not n.startswith("I.")]
nll = lambda p, y: float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-4)).mean())
grammar = lambda held, i: torch.load(GR.file(held, "language", "own", max(GR.SIZES), i), weights_only=False)[0]


def corrected(M, U, y, k, A, seed):
    c = CO.Corrected(*CO.theories(M, M.search(), U, A), U, A, y, k, "sum", seed=seed, resample=True)
    return c.forecasts()[0], c.evidence


def live(salt, held, d, kind, life):
    os.makedirs(d, exist_ok=True)
    life = int(life)
    G, joins, served, log = grammar(held, life), [], {}, []
    for t, n in enumerate(GR.lives(salt)[life][1]):
        law = (FM.F[n][0], FM.alien(FM.F[n][0], (salt, n))) if kind == "alien" else None
        X, y, k = FM.problem(f"alien {n}" if law else n, (salt, "joins"), law=law, cuts="varied")[:3]
        U, y = BK.unit(X), y[:PAID]
        M = CH.Chains(G, U[:FIT], y[:FIT], k, seed=t)
        T, S = M.terms(torch.cat([torch.tensor(U[:FIT]), torch.tensor(U[512:768])])).double(), M.terms(torch.tensor(U[FIT:PAID])).double()
        heard, last = RE.Heard(y[:FIT], k), y[FIT:]
        rec = {"n": n, "sums": nll(corrected(M, U[:FIT], y[:FIT], k, U[FIT:PAID], t)[0], last), "held": None, "new": None, "deed": "nothing"}
        if joins:
            Q = JO.Search(T, y[:FIT], k, joins, heard)
            H = Q.search()
            rec["held"], best = nll(Q.forecasts(H, S)[0], last), (Q.how[Q.way[H[0][1]]], H[0][1])
        L = PL.Planes(T, y[:FIT], k)
        planes, news = [h for _, h in L.search() if h[1]][:2], []
        W = JO.Search(T, y[:FIT], k, [JO.Join(torch.ones(1, JO.KNOTS), torch.ones(1, JO.KNOTS))], heard)
        for h in planes:
            J, v = JO.fit([(W.raw(h[0], T), W.raw(h[1], T))], [heard], seed=t)
            Z = JO.Search(T, y[:FIT], k, [J], heard)
            news.append((v, J, h, nll(heard.tell(Z.value(h, 0), Z.value(h, 0, S))[0].double().numpy(), last)))
        v, J, h, rec["new"] = max(news, key=lambda e: e[0])
        other = min(rec["sums"], rec["held"] if joins else 9.)
        whole, hall = M.terms(torch.cat([torch.tensor(U[:PAID]), torch.tensor(U[512:768])])).double(), RE.Heard(y, k)
        pq = lambda e, way=None: (lambda p, q: (p, q) if way is None else (way[3] * q, way[2] * p) if way[1] else (way[2] * p, way[3] * q))(W.raw(e[0], whole), W.raw(e[1], whole))
        if rec["new"] < other - MARGIN:
            J, _ = JO.fit([pq(h)], [hall], begin=J)
            J.name, served[len(joins)] = f"{life}.{t}", [(pq(h), hall)]
            joins.append(J)
            rec["deed"] = f"kept {len(joins) - 1}"
        elif joins and rec["held"] < rec["sums"] - MARGIN:
            j = best[0][0]
            served[j].append((pq(best[1], best[0]), hall))
            use = joins[j].use + 1
            joins[j], _ = JO.fit([a for a, _ in served[j][-REV:]], [b for _, b in served[j][-REV:]], begin=joins[j], steps=150)
            joins[j].use, joins[j].name = use, f"{life}.{t}"
            rec["deed"] = f"served {j}"
        log.append(rec)
        print(kind, life, t, {q: round(v, 2) if isinstance(v, float) else v for q, v in rec.items() if q != "n"}, flush=True)
        torch.save({"joins": joins, "log": log}, GR.file(d, "life", kind, life) + ".part")
    os.replace(GR.file(d, "life", kind, life) + ".part", GR.file(d, "life", kind, life))


def mixed(parts):
    """{group: (chances, log evidence with its share before any label)} -> chances weighed by evidence"""
    e = np.array([v for _, v in parts.values()])
    w = np.exp(e - e.max())
    w /= w.sum()
    return sum(q * p for q, (p, _) in zip(w, parts.values())), dict(zip(parts, np.round(w, 4).tolist()))


def answers(G, memories, U, y, k, A, free, seed):
    """memories {name: joins}: -> {arm: chances}, {arm: weights of the groups}. Every arm has the sums; "free" adds free functions on planes, a memory adds its operations to these. Groups are alike before any label"""
    M = CH.Chains(G, U, y, k, seed=seed)
    T, S, heard = M.terms(torch.cat([torch.as_tensor(U), torch.as_tensor(free)])).double(), M.terms(torch.as_tensor(A)).double(), RE.Heard(y, k)
    part = {"sums": corrected(M, U, y, k, A, seed)}
    L = PL.Planes(T, y, k)
    b = CO.Corrected(*PL.places(L, L.search(), T, S), U, A, y, k, "sum", seed=seed, resample=True)
    part["planes"] = b.forecasts()[0], b.evidence
    P, W = {"sums": part["sums"][0]}, {}
    P["free"], W["free"] = mixed(part)
    for name, joins in memories.items():
        if not joins:
            P[name], W[name] = P["free"], W["free"]
            continue
        Q = JO.Search(T, y, k, joins, heard)
        P[name], W[name] = mixed(part | {"joins": Q.forecasts(Q.search(), S)})
    return P, W


def ask(salt, held, d, part, parts):
    for i, n in list(enumerate(LATER))[int(part)::int(parts)]:
        def make():
            life = i % GR.FOLDS
            own, alien = (torch.load(GR.file(d, "life", q, life), weights_only=False)["joins"] for q in ("own", "alien"))
            X, y, k = FM.problem(n, (salt, "later"), cuts="varied")[:3]
            U, out = BK.unit(X), {}
            top = max(own, key=lambda j: j.use) if own else None
            memories = {"kept": own, "alien": alien, "cut": [j for j in own if j is not top], "signed": [JO.Join(torch.exp(.45 * JO.AT)[None], JO.AT[None])]}
            for m in AT:
                P, W = answers(grammar(held, life), memories, U[:m], y[:m], k, U[512:1536], U[256:512], m)
                out |= {f"{q}|{m}": nll(p, y[512:1536]) for q, p in P.items()} | {f"weights {q}|{m}": w for q, w in W.items()}
            return out
        GR.kept(GR.file(d, "later", n), make)
        print("later", i, flush=True)


def read(d):
    fam, have = FM.families(), [n for n in LATER if os.path.exists(GR.file(d, "later", n))]
    R = {n: torch.load(GR.file(d, "later", n), weights_only=False) for n in have}
    F = list(dict.fromkeys(fam[n] for n in have))
    arms = ("sums", "free", "kept", "alien", "cut", "signed")
    g = {q: np.array([np.mean([[R[n][f"{q}|{m}"] for m in AT] for n in have if fam[n] == f], 0) for f in F]) for q in arms}
    say = lambda v: {str(m): [round(float(x), 4) for x in RV.interval(v[:, j])] for j, m in enumerate(AT)}
    lives = {}
    for kind in ("own", "alien"):
        L = [torch.load(GR.file(d, "life", kind, i), weights_only=False) for i in range(GR.FOLDS) if os.path.exists(GR.file(d, "life", kind, i))]
        sp = lambda p, q: torch.exp(.45 * p) * q
        lives[kind] = {"kept": [sum(r["deed"].startswith("kept") for r in v["log"]) for v in L], "served again": [sum(r["deed"].startswith("served") for r in v["log"]) for v in L], "uses": [[round(j.use) for j in v["joins"]] for v in L],
                       "likeness to a signed product": [[round(JO.alike(j, sp), 2) for j in v["joins"]] for v in L]}
    return {"laws": len(have), "families": len(F), "labels": AT, "loss": {q: np.round(v.mean(0), 4).tolist() for q, v in g.items()},
            "over": {f"{a} over {b}": say(g[b] - g[a]) for a, b in (("free", "sums"), ("kept", "free"), ("kept", "sums"), ("kept", "alien"), ("kept", "cut"), ("signed", "free"), ("signed", "kept"), ("alien", "free"))},
            "weight of the operations": {q: np.round([np.mean([R[n][f"weights {q}|{m}"].get("joins", 0) for n in have]) for m in AT], 3).tolist() for q in ("kept", "alien", "signed")}, "lives": lives}


if __name__ == "__main__":
    receipt = pins.preflight()
    torch.set_num_threads(1)
    a = sys.argv[1:]
    if a[0] == "read":
        print(json.dumps(read(a[1]) | {"receipt": receipt}, indent=1))
    else:
        {"live": live, "ask": ask}[a[0]](*a[1:])
