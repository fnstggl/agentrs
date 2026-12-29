"""An ordered edit after refitting (R000049/F96), an ordinary path, no learner. python ordered.py practice [groups=96 seed=41]     python ordered.py routes [groups=192 seed=42]     python ordered.py packet NAME [dir=RUNS/packet_v4]
A donor's law is a readout of two quantities, A(a, b), whose operation is not symmetric, and B(c, d), whose operation is. Its graph is open: the operations as tables, the four columns, their order. A recipient has eight rows where the law is
the donor's and may buy lots of four where it may be another one. Every arm buys the same six telling lots; which name tells, and on which side of which column a question lies, is read off the inputs.
The edit is one of the four orders of (a, b) and (c, d), used only on the other side. It is chosen ONCE, with the donor's readout (1024 rows), by the likelihood of the 24 bought labels, and frozen with its weights; the refit never chooses again.
Artifact of the refit arms: tables, columns, order, side. No weight and no choice goes with it; ``refit`` builds a new readout from the artifact and the 32 labelled rows alone.
  kept, ...    the donor's readout answers         refit, ...    a readout fitted anew on the recipient's 32 true labels, common to all arms
  edited / severed (the donor's order) / restored (severed, then the same edit again) / crossed (edit chosen from another recipient's labels, true labels in the refit) / blind (no labels in the choice: all four orders alike)
  / turned even (order of c, d exchanged: must do nothing)          maps: the donor's readout and every map of its classes;   anew: all columns, 32 rows, no graph
``practice``: groups of my own (own operations, own generator), judged here; the packet's key is not here, the CPU worker judges."""
import hashlib
import itertools
import json
import math
import sys
import time

import numpy as np
import torch

from swm2.v3gpu import contract, records as RD, relations as RL, solve as SO
from evidence import pair
from packet import Seller

ORDERS = ((0, 0), (1, 0), (0, 1), (1, 1))
F, L_, S_, D = 8, 4, 6, 10
KINDS = ("holds", "roles exchanged", "other law", "no value")
GRID = np.linspace(-4, 4, 65)


def table(t, x, y):
    """t [B, 65, 65], x and y [B, n]: the operation a table stands for, linear between its points"""
    u, v = (((z.clamp(-4, 4) + 4) * 8) for z in (x, y))
    i, j = u.long().clamp(max=63), v.long().clamp(max=63)
    p, q, g = u - i, v - j, t.flatten(1)
    at = lambda a, b: g.gather(1, a * 65 + b)
    return (1 - p) * (1 - q) * at(i, j) + p * (1 - q) * at(i + 1, j) + (1 - p) * q * at(i, j + 1) + p * q * at(i + 1, j + 1)


def quantities(art, X, outside, order):
    """The graph of the artifact on rows X [B, n, D]: [B, n, 2]. ``order`` [B] index into ORDERS, used where ``outside`` [B, n]"""
    out, o = [], torch.tensor(ORDERS, device=X.device)[order]                                # [B, 2]
    for q in (0, 1):
        s = art["slots"][:, 2 * q:2 * q + 2]
        a, b = (X.gather(2, s[:, i, None, None].expand(-1, X.shape[1], 1))[..., 0] for i in (0, 1))
        turn = outside & (o[:, q, None] == 1)
        out.append(table(art["tables"][:, q], torch.where(turn, b, a), torch.where(turn, a, b)))
    return torch.stack(out, 2)


def answers(K, Q, y, classes, chunk=8):
    """Readout fitted to all rows [B, n, 2] -> log probabilities [B, q, C]"""
    on = torch.ones(1, K.shape[1], dtype=torch.bool, device=K.device)
    return torch.cat([SO.solve(K[i], Q[i], y[i], on.expand(len(i), -1), classes[i])[1] for i in torch.arange(len(K), device=K.device).split(chunk)])


def sides(first, lots):
    """The one column whose sign separates the lots of one name from the first rows and the other lots -> telling name, column, side [B]"""
    B, s = len(first), torch.sign(torch.cat([first, lots.flatten(1, 2)], 1))
    i = torch.arange(s.shape[1], device=s.device)
    score = torch.stack([(s * torch.where((i >= F + m * L_ * S_) & (i < F + (m + 1) * L_ * S_), 1.0, -1.0)[None, :, None]).sum(1) for m in (0, 1)], 1)
    v, j = score.abs().flatten(1).max(1)
    assert (v == s.shape[1]).all(), "no column separates the lots"
    return j // s.shape[2], j % s.shape[2], torch.sign(score.flatten(1).gather(1, j[:, None])[:, 0])


@torch.no_grad()
def play(g, replies, crossed):
    """g: first, first_y, lots, asked, donor_X, donor_y, k, slots, tables, one entry a recipient -> {arm: log probabilities}, {arm: lots}, notes"""
    B, dev, r = len(g["k"]), g["k"].device, torch.arange(len(g["k"]), device=g["k"].device)
    classes = torch.arange(SO.C, device=dev)[None] < g["k"][:, None]
    name, col, side = sides(g["first"], g["lots"])
    out_of = lambda X: X.gather(2, col[:, None, None].expand(-1, X.shape[1], 1))[..., 0] * side[:, None] > 0
    bought = []
    for rep in (replies, crossed):
        s, y = Seller(rep), []
        for _ in range(S_):
            y.append(s.buy(name, torch.ones(B, dtype=torch.bool, device=dev))[1])
        bought.append(torch.cat(y, 1))
    Xo, y_in = g["lots"][r, name], g["first_y"]
    X, y = torch.cat([g["first"], Xo], 1), torch.cat([y_in, bought[0]], 1)
    assert out_of(Xo).all() and not out_of(g["first"]).any()
    art = dict(tables=g["tables"], slots=g["slots"])
    donor = quantities(art, g["donor_X"], torch.zeros(g["donor_X"].shape[:2], dtype=torch.bool, device=dev), torch.zeros(B, dtype=torch.long, device=dev))
    every = [torch.full((B,), o, device=dev) for o in range(4)]
    asked, where = g["asked"], out_of(g["asked"])
    kept = [answers(donor, torch.cat([quantities(art, Xo, out_of(Xo), o), quantities(art, asked, where, o)], 1), g["donor_y"], classes) for o in every]
    n = Xo.shape[1]
    like = [torch.stack([k[:, :n].clamp(min=math.log(1e-2)).gather(2, v[..., None])[..., 0].sum(1) for k in kept], 1) for v in bought]      # one label in a hundred may be wrong
    w = [torch.log_softmax(l, 1) for l in like]                                             # frozen from here on
    edit = [l.argmax(1) for l in like]
    K = torch.stack([k[:, n:] for k in kept], 1)                                             # [B, 4, q, C]
    refit = lambda o: answers(quantities(art, X, out_of(X), o), quantities(art, asked, where, o), y, classes)
    turned = torch.tensor([ORDERS.index((a, 1 - b)) for a, b in ORDERS], device=dev)
    zero = every[0]
    A = {"kept, edited": torch.logsumexp(K + w[0][:, :, None, None], 1), "kept, severed": K[:, 0], "kept, crossed": torch.logsumexp(K + w[1][:, :, None, None], 1), "kept, blind": torch.logsumexp(K, 1) - math.log(4),
         "refit, edited": refit(edit[0]), "refit, severed": refit(zero), "refit, crossed": refit(edit[1]), "refit, edited, turned even": refit(turned[edit[0]])}
    A["refit, restored"] = refit(torch.where(zero == 0, edit[0], zero))
    A["refit, blind"] = torch.logsumexp(torch.stack([refit(o) for o in every]), 0) - math.log(4)
    maps = [torch.tensor(m, device=dev) for m in itertools.product(range(SO.C), repeat=SO.C)]
    base, ok = kept[0].exp(), []
    P, M = base.new_zeros(B, len(maps), asked.shape[1], SO.C), base.new_full((B, len(maps)), -torch.inf)
    for i, m in enumerate(maps):
        p = torch.zeros_like(base).index_add(2, m, base)
        P[:, i] = torch.where(where[..., None], p[:, n:], base[:, n:])
        real = ((m[None] < g["k"][:, None]) | ~classes).all(1) & ((m[None] == torch.arange(SO.C, device=dev)) | classes).all(1)      # classes that do not exist stay where they are
        M[:, i] = torch.where(real, p[:, :n].clamp(min=1e-2).log().gather(2, bought[0][..., None])[..., 0].sum(1), -torch.inf)
    A["maps"] = torch.log((P * torch.softmax(M, 1)[:, :, None, None]).sum(1).clamp(min=1e-9))
    A["anew"] = answers(X, asked, y, classes)
    lots = {a: torch.nn.functional.one_hot(name, 2) * (0 if a in ("kept, severed", "kept, blind") else S_) for a in A}
    return A, lots, dict(edit=edit[0], crossed_edit=edit[1], sure=w[0].exp().amax(1), telling=name)


@torch.no_grad()
def routes(g, replies):
    """R000050/F97: the frozen edit crossed separately for the rows the readout is fitted on and for the questions, at the SAME fitted weights -> {(fit, ask): log probabilities}, where the questions lie outside. e = edited, d = donor's order,
    s = the symmetric pair exchanged on top of the edit"""
    B, dev, r = len(g["k"]), g["k"].device, torch.arange(len(g["k"]), device=g["k"].device)
    classes = torch.arange(SO.C, device=dev)[None] < g["k"][:, None]
    name, col, side = sides(g["first"], g["lots"])
    out_of = lambda X: X.gather(2, col[:, None, None].expand(-1, X.shape[1], 1))[..., 0] * side[:, None] > 0
    s, y = Seller(replies), []
    for _ in range(S_):
        y.append(s.buy(name, torch.ones(B, dtype=torch.bool, device=dev))[1])
    y, Xo, art = torch.cat(y, 1), g["lots"][r, name], dict(tables=g["tables"], slots=g["slots"])
    zero = torch.zeros(B, dtype=torch.long, device=dev)
    donor = quantities(art, g["donor_X"], torch.zeros(g["donor_X"].shape[:2], dtype=torch.bool, device=dev), zero)
    like = torch.stack([answers(donor, quantities(art, Xo, out_of(Xo), zero + o), g["donor_y"], classes).clamp(min=math.log(1e-2)).gather(2, y[..., None])[..., 0].sum(1) for o in range(4)], 1)
    e = like.argmax(1)
    ways = {"e": e, "d": zero, "s": torch.tensor([ORDERS.index((a, 1 - b)) for a, b in ORDERS], device=dev)[e]}
    X, y, where = torch.cat([g["first"], Xo], 1), torch.cat([g["first_y"], y], 1), out_of(g["asked"])
    out = {}
    for f in ("e", "d"):
        Q = [quantities(art, g["asked"], where, ways[a]) for a in "eds"]
        A = answers(quantities(art, X, out_of(X), ways[f]), torch.cat(Q, 1), y, classes)      # one fit answers all three routings: the same weights
        out |= {(f, a): v for a, v in zip("eds", A.chunk(3, 1))}
    return out, where


def invent(seed, groups):
    """Groups of my own: other operations than the packet names, laws from relations.py's families of scores are not needed: a random smooth readout of the two standardised quantities"""
    G, key = [], 0
    while len(G) < groups:
        r = np.random.default_rng([seed, key])
        key += 1
        d, k = int(r.integers(6, D + 1)), int(r.integers(2, 5))
        X = r.normal(0, 1, (4096, D)).astype(np.float32)
        X[:, d:] = 0
        a, b = np.meshgrid(GRID, GRID, indexing="ij")
        odd = [np.arctan2(a, b), np.sin(2 * a + .7 * b), a * np.exp(-b ** 2 / 2), np.maximum(a, 2 * b)][int(r.integers(4))]
        even = [np.sqrt(a ** 2 + b ** 2), np.minimum(np.abs(a), np.abs(b)), a * b, np.cos(a - b)][int(r.integers(4))]
        T, slots = np.stack([odd, even]).astype(np.float32), r.permutation(d)[:4]
        c, side = int(r.choice([q for q in range(d) if q not in slots])), int(r.choice([-1, 1]))
        outside = side * X[:, c] > 0
        art = dict(tables=torch.tensor(T)[None], slots=torch.tensor(slots)[None])
        q = [quantities(art, torch.tensor(X)[None], torch.ones(1, len(X), dtype=torch.bool), torch.tensor([o]))[0].numpy() for o in (0, 1)]
        mu, sd = q[0].mean(0), q[0].std(0) + 1e-9

        def law():
            W, o, p = r.normal(0, 1.2, (12, 2)), r.normal(0, 1, 12), r.uniform(0, 6.3, 12)
            s = [np.sin(((v - mu) / sd) @ W.T + p) @ o for v in q]
            cuts = np.quantile(s[0], np.arange(1, k) / k)
            return [np.searchsorted(cuts, v) for v in s]
        (f, g_), (h, _) = law(), law()
        inn, out = np.nonzero(~outside[1024:])[0] + 1024, np.nonzero(outside[1024:])[0] + 1024
        if (f[out] != g_[out]).mean() < .15 or np.bincount(f[:1024], minlength=k).min() < 1024 / k / 3 or len(np.unique(f[inn[:F]])) < 2:
            continue
        laws = {"holds": f, "roles exchanged": np.where(outside, g_, f), "other law": np.where(outside, h, f)}
        laws["no value"] = laws["roles exchanged"]
        flip = int(r.integers(2))
        lots = np.stack([inn[F:F + 24], out[:24]][::-1 if flip else 1])
        mixed, only = np.concatenate([inn[200:264], out[200:392]]), inn[200:456]
        for j, kind in enumerate(KINDS):
            ask, y = only if kind == "no value" else mixed, laws[kind]
            G.append(dict(first=X[inn[:F]], first_y=f[inn[:F]], lots=X[lots], asked=X[ask], donor_X=X[:1024], donor_y=f[:1024], k=k, slots=slots, tables=T, replies=y[lots], y=y[ask], kind=j)) if len(G) < 4 * groups else None
        if len(G) >= 4 * groups:
            break
    hears = np.array([1, 2, 0, 0])                                                           # the kind heard when replies are crossed: always one with another law
    R = np.stack([g["replies"] for g in G])
    cross = R[np.arange(len(G)) // 4 * 4 + hears[[g["kind"] for g in G]]]
    t = lambda q: torch.as_tensor(np.stack([g[q] for g in G]), device="cuda")
    return {q: t(q) for q in ("first", "first_y", "lots", "asked", "donor_X", "donor_y", "k", "slots", "tables")}, R, cross, t("y"), t("kind")


def opened(folder):
    p = np.load(f"{folder}/ROLES_V4_public.npz", allow_pickle=False)
    p = {q: p[q] for q in p.files}
    n, i = len(p["k"]), np.repeat(np.arange(len(p["k"])), 4)
    X = np.stack([np.pad(np.random.default_rng(int(s)).normal(0, 1, (4096, int(d))).astype(np.float32), ((0, 0), (0, D - int(d)))) for s, d in zip(p["seed"], p["d"])])
    t = lambda x: torch.as_tensor(x, device="cuda")
    e = lambda x: t(np.asarray(x).astype(np.int64)[i])
    g = dict(first=t(np.stack([X[j][p["first"][j]] for j in range(n)])[i]), first_y=e(p["first_y"]), lots=t(np.stack([X[j][p["lots"][j]] for j in range(n)])[i]), asked=t(np.stack([X[j][p["asked"][j, m]] for j in range(n) for m in range(4)])),
             donor_X=t(X[:, :1024][i]), donor_y=e(p["donor_y"]), k=e(p["k"]), slots=e(p["slots"]), tables=t(p["tables"][i]))
    h = np.load(f"{folder}/ROLES_V4_replies.npz", allow_pickle=False)
    return g, h["replies"].astype(np.int64).reshape(-1, 2, L_ * S_), h["crossed"].astype(np.int64).reshape(-1, 2, L_ * S_)


def parts(g, R, C, size=48):
    out = [play({k: v[a:a + size] for k, v in g.items()}, R[a:a + size], C[a:a + size]) for a in range(0, len(R), size)]
    return tuple({k: torch.cat([o[j][k] for o in out]) for k in out[0][j]} for j in range(3))


if __name__ == "__main__":
    contract.check()
    what, kw, t0 = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:] if "=" in x), time.time()
    print("card", RD.cap(2.5), "GB", flush=True)
    if what == "routes":
        n, seed = int(kw.get("groups", 192)), int(kw.get("seed", 42))
        g, R, _, y, kind = invent(seed, n)
        res = {}
        out = [routes({k: v[a:a + 48] for k, v in g.items()}, R[a:a + 48]) for a in range(0, len(R), 48)]
        where, A = torch.cat([o[1] for o in out]), {k: torch.cat([o[0][k] for o in out]) for k in out[0][0]}
        for j, k in enumerate(KINDS[:3]):
            m = kind == j
            for place, w in (("outside", where), ("inside", ~where)):
                L = {f"fit {a}, ask {b}": ((-v.clamp(min=math.log(1e-4)).gather(2, y[..., None])[..., 0] * w).sum(1) / w.sum(1))[m].cpu() for (a, b), v in A.items()}
                res[f"{k}, {place}"] = dict(loss={a: round(float(v.mean()), 4) for a, v in L.items()}, questions_routing=pair(L["fit e, ask d"], L["fit e, ask e"]), fitting_routing=pair(L["fit d, ask d"], L["fit e, ask d"]),
                                            both=pair(L["fit d, ask d"], L["fit e, ask e"]), symmetric=pair(L["fit e, ask s"], L["fit e, ask e"]))
                print(k, place, json.dumps(res[f"{k}, {place}"]), flush=True)
        RD.save("v3_ordered_routes", dict(groups=n, seed=seed, results=res, seconds=round(time.time() - t0), complete=True))
    elif what == "practice":
        n = int(kw.get("groups", 96))
        g, R, C, y, kind = invent(int(kw.get("seed", 41)), n)
        A, lots, note = parts(g, R, C)
        L = {a: -v.clamp(min=math.log(1e-4)).gather(2, y[..., None])[..., 0].mean(1).cpu() for a, v in A.items()}
        kind, res = kind.cpu(), {}
        for j, k in enumerate(KINDS):
            m = kind == j
            res[k] = dict(loss={a: round(float(v[m].mean()), 4) for a, v in L.items()}, right_edit=round(float((note["edit"].cpu()[m] % 2 == (j in (1, 3))).float().mean()), 3),
                          over={f"{a} over {b}": pair(L[b][m], L[a][m]) for a, b in (("refit, edited", "refit, severed"), ("refit, edited", "refit, crossed"), ("refit, edited", "refit, blind"), ("refit, edited", "maps"), ("refit, edited", "anew"), ("refit, restored", "refit, edited"),
                                                                                    ("refit, edited", "refit, edited, turned even"), ("kept, edited", "refit, edited"), ("kept, edited", "kept, severed"), ("kept, edited", "maps"))})
            print(k, json.dumps(res[k]["loss"]), "right order", res[k]["right_edit"], flush=True)
            for a, v in res[k]["over"].items():
                print("  ", a, v, flush=True)
        RD.save("v3_ordered_practice", dict(groups=n, seed=int(kw.get("seed", 41)), results=res, seconds=round(time.time() - t0), complete=True))
    else:
        name = sys.argv[2]
        g, R, C = opened(kw.get("dir", f"{RD.RUNS}/packet_v4"))
        A, lots, note = parts(g, R, C)
        arms = list(A)
        lp = torch.stack([torch.log_softmax(A[a].float().masked_fill(torch.arange(SO.C, device="cuda")[None, None] >= g["k"][:, None, None], -torch.inf), 2) for a in arms])
        f = f"{RD.RUNS}/answers_{name}.npz"
        np.savez_compressed(f, logp=lp.view(len(arms), -1, 4, 256, SO.C).cpu().numpy().astype(np.float32), lots=torch.stack([lots[a] for a in arms]).view(len(arms), -1, 4, 2).cpu().numpy(), arms=np.array(arms))
        h = hashlib.sha256(open(f, "rb").read()).hexdigest()
        print("answers", h, {a: [int(x) for x in torch.bincount(note[a], minlength=4)] for a in ("edit", "crossed_edit")}, flush=True)
        RD.save(f"v3_ordered_{name}", dict(arms=arms, sha256=h, edits=note["edit"].tolist(), sure=[round(float(x), 3) for x in note["sure"]], seconds=round(time.time() - t0), complete=True))
