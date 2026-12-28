"""Is a graph found with 2048 rows on one problem of use for another problem with 8 or 32 rows (R000038/F85)? Only the graph is carried: no weights, no optimizer, no score, no state.
python carry.py NAME dev CHOICE FIELD [BATCHES PER]      development on my own worlds: sources are recorded problems (field.py), recipients new problems; own = a source of the same mechanism (other coefficients), other = of another one.
                                           Decides HOW a carried graph is deployed. Printed for 8 and 32 rows.
python carry.py NAME t1 CHOICE PUBLIC HOW8/HOW32 ARM .. [purse=200000]   the CPU worker's test T1: research on its 64 sources, the graph with the best held score goes to its recipients, forecasts are written for its judge. ARM as in arena.py.
Ways to deploy graphs with few rows (all fresh): solve (random inner weights, closed form, 16 starts), train (12 learners by descent with strong decay, equal weights), both (half each); alone, or put into the library of 154 with the share
``half`` before the rows are counted (weights then follow the leave-one-out scores of the solves)."""
import hashlib
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from swm2.v3gpu import contract, episode as EP, graph as G, keyed as KE, lab as LAB, learn as LE, records as RD, rivals as RV, solve as SO, teach as T, worlds as W
from evidence import pair
from fidelity import order
from read import Library

E, STARTS = 16, 12
FI = ("op", "a", "b", "c", "slot", "rounds", "nv", "ns")


@torch.no_grad()
def solved(g, prob, X, y, on, classes, key, Q, E=4, block=1024):
    """-> log probabilities of all classes for the questions [N, q, C], leave-one-out score [N], operations [N] in millions"""
    o = []
    for i in torch.arange(len(g), device="cuda").split(max(1, block * 4 // E)):
        f = SO.Fit(g.pick(i), prob[i], X, y, on, classes, KE.mix(key[prob[i]] + 7919 * (i % (len(g) // len(X)))), "carried", Q, E=E)
        o.append((f.said, f.score, f.work / 1e6 + E * f.plan.flops * Q.shape[1] / 1e6))
    return tuple(torch.cat([x[j] for x in o]) for j in range(3))


def trained(g, prob, X, y, on, classes, key, Q, wd, lr=0.02, updates=300):
    """STARTS learners a graph, averaged -> as ``solved`` without a score"""
    M = len(g)
    i = torch.arange(M, device="cuda").repeat_interleave(STARTS)
    r = LE.rule(len(i), "cuda", **{**RV.RULE, "lr": lr, "wd": wd})
    c = LE.start(g.pick(i), prob[i], len(X), classes, KE.sub(KE.mix(key[prob] + 31 * (torch.arange(M, device="cuda") % (M // len(X)))), STARTS), r, "carried")
    c.learn(X, y, on.float(), r, updates)
    a = c.logp(Q)
    return torch.logsumexp(a.view(M, STARTS, *a.shape[1:]), 1) - np.log(STARTS), c.work.view(M, STARTS).sum(1) / 1e6


def deploy(ways, g, m, X, y, on, classes, key, Q, lib, n):
    """The m carried graphs of every problem, all ways at once -> {way: (log probabilities [B, q, C], operations [B])}. ``lib``: (answers [B, L, q, C], scores [B, L], operations [B]) of the library on the same rows"""
    B, prob, out = len(X), torch.arange(len(X), device="cuda").repeat_interleave(m), {}
    s, score, w = solved(g, prob, X, y, on, classes, key, Q, E)
    s, score, w = s.view(B, m, *s.shape[1:]), score.view(B, m), w.view(B, m).sum(1)
    mix = lambda a, l: torch.logsumexp(torch.log_softmax(l, 1)[..., None, None] + a, 1)
    out["solve"] = mix(s, SO.SURE * n * score), w
    for wd in (2.0, 8.0):
        if ways != "all" and not any(k.endswith(str(wd)) for k in ways):
            continue
        t, wt = trained(g, prob, X, y, on, classes, key, Q, wd)
        t, wt = t.view(B, m, *t.shape[1:]), wt.view(B, m).sum(1)
        out[f"train {wd}"] = mix(t, SO.SURE * n * score), wt
        out[f"both {wd}"] = torch.logaddexp(out["solve"][0], out[f"train {wd}"][0]) - np.log(2), w + wt
    if lib is not None:
        a, ls, lw = lib
        L = ls.shape[1]
        out["library"] = mix(a, SO.SURE * n * ls), lw
        for share in (0.5, 0.9):
            p = torch.cat([torch.full((B, L), np.log((1 - share) / L), device="cuda"), torch.full((B, m), np.log(share / m), device="cuda")], 1) + SO.SURE * n * torch.cat([ls, score], 1)
            for k in ("solve", "both 2.0"):
                if k not in out:
                    continue
                v = s if k == "solve" else out[k][0][:, None].expand(-1, m, -1, -1)
                out[f"library + {share} {k}"] = mix(torch.cat([a, v], 1), p), lw + out[k][1]
    return {k: v for k, v in out.items() if ways == "all" or k in ways}


def library(lib, X, y, on, classes, key, Q, block=16):
    a, s, w = [], [], []
    L = len(lib.graphs)
    for b in torch.arange(len(X), device="cuda").split(block):
        x = solved(lib.graphs.pick(torch.arange(L, device="cuda").repeat(len(b))), torch.arange(len(b), device="cuda").repeat_interleave(L), X[b], y[b], on[b], classes[b], KE.mix(key[b] + 99), Q[b])
        a.append(x[0].view(len(b), L, *x[0].shape[1:]))
        s.append(x[1].view(len(b), L))
        w.append(x[2].view(len(b), L).sum(1))
    return torch.cat(a), torch.cat(s), torch.cat(w)


def dev(name, lib, field, batches=6, per=32):
    from scout import Field
    res = {}
    for part, fams in (("known", W.TRAIN), ("new", W.DEVELOP)):
        F, out, t0, kept, done = Field(field, part), {}, time.time(), f"{RD.RUNS}/carry_{name}_{part}.pt", 0
        if os.path.exists(kept):                                                             # what was measured before an interruption
            done, out = torch.load(kept, weights_only=False)
        best = F.d["held"].topk(4, 1).indices                                                # the four graphs with the best held scores of every recorded problem
        for b in range(done, batches):
            print(part, "batch", b, round(time.time() - t0), "s", flush=True)
            key, w, env, _ = T.problems(f"carry {part} {b}", per, fams, most=64)
            J = W.Judge(w, 256)
            u = KE.uniform(key, "source", F.B)
            same = w.fam[:, None] == F.d["fam"][None].long()
            offers = {"own": (u + 2.0 * ~same).argmin(1), "other": (u + 2.0 * same).argmin(1)}
            have = same.any(1)
            for n in (8, 32):
                X, y, on = env.rows(torch.full((per,), n, device="cuda"))
                l = library(lib, X, y, on, env.classes, key, J.X)
                for who, src in offers.items():
                    for m in (1, 4):
                        g = F.graphs(src, best[src][:, :m])
                        for k, (a, wk) in deploy("all", g, m, X, y, on, env.classes, key, J.X, l, n).items():
                            if k == "library" and (m, who) != (1, "own"):                    # nothing is carried there: once is enough
                                continue
                            r = out.setdefault((n, k if k == "library" else f"{m} {k}", who), [])
                            r.append(torch.where(have, -a.gather(2, J.y[..., None])[..., 0].mean(1), torch.nan))
            torch.save((b + 1, out), kept + ".tmp")
            os.replace(kept + ".tmp", kept)
        L = {k: torch.cat(v) for k, v in out.items()}
        ok = ~torch.isnan(L[(8, "library", "own")])
        res[part] = {}
        for n in (8, 32):
            lb = L[(n, "library", "own")][ok]
            print(part, n, "rows; library alone", round(float(lb.mean()), 4), "problems", int(ok.sum()))
            for k in sorted({x[1] for x in L if x[0] == n and x[1] != "library"}):
                a, o = L[(n, k, "own")][ok], L[(n, k, "other")][ok]
                res[part][f"{n} {k}"] = dict(own=round(float(a.mean()), 4), other=round(float(o.mean()), 4), own_over_other=pair(o, a), own_over_library=pair(lb, a))
                print("  ", k, res[part][f"{n} {k}"], flush=True)
    RD.save(f"v3_carry_{name}", dict(field=field, results=res, complete=True))


# ---------------------------------------------------------------- T1
def digest(a):
    h = hashlib.sha256()
    for k in sorted(a):
        v = np.ascontiguousarray(a[k])
        h.update(json.dumps([k, str(v.dtype), v.shape]).encode() + v.tobytes())
    return h.hexdigest()


def inputs(seed, n, Q=256):
    """The rows of a T1 problem from its seed, written from the description of the CPU worker's protocol (swm2/v3cpu/transfer.py: inputs); the digest of all rows is compared with the published one"""
    a, b = (np.random.default_rng([85, int(seed), i]) for i in range(2))
    s, m = int(a.integers(4)), n + Q
    x = a.normal(size=(m, 8, 4))
    if s == 1:
        x = np.eye(4)[b.integers(0, 4, (m, 8))] * 2 - .5 + .3 * x
    elif s == 2:
        x[:, 1:] = .6 * x[:, 1:] + .8 * x[:, :-1]
    elif s == 3:
        x = x * np.exp(.5 * b.normal(size=(m, 8, 1)))
    return x.astype(np.float32)


class Rows:
    """Labelled rows of B problems, as ``worlds.Public``"""

    def __init__(self, X, y, k):
        self._X, self._y, self.B, self.dev, self.k, self.most = W.pad(X), y, len(X), X.device, k, X.shape[1]
        self.classes = torch.arange(4, device=X.device)[None] < k[:, None]

    def rows(self, n):
        m = int(n.max())
        on = torch.arange(m, device=self.dev)[None] < n[:, None]
        return self._X[:, :m] * on[..., None, None], torch.where(on, self._y[:, :m], 0), on

    def pick(self, i):
        o = object.__new__(Rows)
        o.__dict__.update({k: v[i] if torch.is_tensor(v) else v for k, v in self.__dict__.items()})
        o.B = len(o._y)
        return o


def t1(name, lib, public, how, arms, purse=200000.0, P=16):
    from arena import proposer
    z = np.load(public, allow_pickle=False)
    z = {k: z[k] for k in z.files}
    want = json.load(open(public.replace("_public.npz", ".json")))
    SX, RX = np.stack([inputs(s, 2048) for s in z["source_seed"]]), np.stack([inputs(s, 32) for s in z["seed"]])
    assert digest(z) == want["public_digest"] and digest(dict(source_X=SX[:, :2048], source_Xq=SX[:, 2048:], X=RX[:, :32], Xq=RX[:, 32:])) == want["rows_digest"], "other rows than the CPU worker's"
    c = lambda a, t=torch.long: torch.as_tensor(a).to("cuda", t)
    f32 = torch.float32
    S, R = len(SX), len(RX)
    src, rec = Rows(c(SX[:, :2048], f32), c(z["source_y"]), c(z["source_k"])), Rows(c(RX[:, :32], f32), c(z["y"]), c(z["k"]))
    sq, rq = W.pad(c(SX[:, 2048:], f32)), W.pad(c(RX[:, 32:], f32))
    o, first, nets = torch.tensor(order(lib), device="cuda"), 64, {}
    ans, graphs = {}, {}
    (m, way8), (m2, way32) = ((int(h.split(" ", 1)[0]), h.split(" ", 1)[1]) for h in how.split("/"))
    assert m == m2                                                                           # as many graphs at 8 as at 32 rows
    keyS, keyR = KE.keys("t1 source", S), KE.keys("t1 recipient", R)
    ints = lambda v: np.maximum(1, np.ceil(v.double().cpu().numpy())).astype(np.int64)
    cells = {"8": rec.rows(torch.full((R,), 8, device="cuda")), "32": rec.rows(torch.full((R,), 32, device="cuda"))}
    libs = {k: library(lib, *v, rec.classes, keyR, rq) for k, v in cells.items()}
    none = torch.zeros(R, dtype=torch.long, device="cuda")
    norm = lambda a, k: torch.log_softmax(a.masked_fill(~(torch.arange(4, device="cuda")[None] < k[:, None])[:, None], -1e9), 2).clamp(min=-1e9)
    for k, at in (("8", "fixed/at8"), ("32", "fixed/at32")):
        a, s, _ = libs[k]
        ans[at] = torch.logsumexp(torch.log_softmax(SO.SURE * int(k) * s, 1)[..., None, None] + a, 1)
    ans["restart/at32"] = ans["fixed/at32"]                                                  # the library keeps nothing between 8 and 32 rows: its choice at 32 IS a fresh start at 32
    for arm in arms:
        t0, G_, spent = time.time(), [], []
        bare, *own = arm.split(":")
        kids, times = int(own[0]) if own else 96, int(own[1]) if len(own) > 1 else 8
        kept = f"{RD.RUNS}/carry_{name}_{''.join(c if c.isalnum() else '_' for c in arm)}.pt"                          # what was searched before an interruption
        if os.path.exists(kept):
            texts, w_ = torch.load(kept, weights_only=False)
            G_, spent = [G.parse(texts).to("cuda")], [w_.to("cuda")]
        for a in range(0, S, P) if not G_ else ():
            i = torch.arange(a, min(S, a + P), device="cuda")
            e, plan = src.pick(i), LAB.Plan(updates=150, batch=128, purse=purse)
            art, _, N = EP.research_episode(None, e, plan, keyS[i], policy=proposer(bare, lib, o[first:], e, times, nets), memory=lib.graphs.pick(o[:first].repeat(len(i))), kids=kids, read=256, top=m)
            G_.append(G.parse(art.texts).to("cuda"))                                         # only the sentences go on
            spent.append(N.spent)
            print(arm, "sources", a + len(i), "held", round(float(N.held.max(1).values.mean()), 4), "tried", N.N, round(time.time() - t0), "s", flush=True)
        g, tag = G.Graphs.cat(G_), arm.split("@")[0].split(":")[0]
        torch.save(([g.text(j) for j in range(len(g))], torch.cat(spent).cpu()), kept)
        ans[f"{tag}/search"] = ints(torch.cat(spent))
        graphs[arm] = [g.text(j) for j in range(len(g))]
        # the same graph on its own source, new weights
        rf, r_ = [], torch.arange(S, device="cuda")
        for i in r_.split(P):
            prob = torch.arange(len(i), device="cuda").repeat_interleave(m)
            j = (i[:, None] * m + torch.arange(m, device="cuda")).flatten()
            X, y, on = src.pick(i).rows(torch.full((len(i),), 2048, device="cuda"))
            for _, ch in LAB.train(g.pick(j), prob, X, y, torch.ones_like(y, dtype=torch.float32), src.classes[i], keyS[i], "refit", 1000, 128):
                rf.append(torch.logsumexp(ch.logp(sq[i]).view(len(i), m, -1, 4), 1) - np.log(m))
        ans[f"{tag}/refit"] = norm(torch.cat(rf), src.k)
        out, work = {k: [] for k in ("offer8", "offer32", "replay32")}, []
        for w in range(2):
            s = c(z["offers"])[:, w]
            gg = g.pick((s[:, None] * m + torch.arange(m, device="cuda")).flatten())
            # replay: what is done at 32 rows, with the eight. Copies of a row add nothing but wrong confidence: left out one at a time, a copy stays behind. So each counts once, which is the stronger replay
            for k, c_, way, n in (("offer8", "8", way8, 8), ("replay32", "8", way32, 8), ("offer32", "32", way32, 32)):
                X, y, on = cells[c_]
                a, wk = deploy([way], gg, m, X, y, on, rec.classes, keyR, rq, libs[c_], n)[way]
                out[k].append(a)
            work.append(wk)
        for k, v in out.items():
            ans[f"{tag}/{k}"] = torch.stack([norm(x, rec.k) for x in v], 1)
        ans[f"{tag}/work"] = ints(torch.stack(work, 1))
    for k in ("fixed/at8", "fixed/at32", "restart/at32"):
        ans[k] = norm(ans[k], rec.k)
    f = f"{RD.RUNS}/v3_t1_{name}.npz"
    np.savez_compressed(f, digest=digest(z), **{k: v.float().cpu().numpy() if torch.is_tensor(v) else v for k, v in ans.items()})
    RD.save(f"v3_carry_{name}", dict(public=want["public_digest"], how=how, arms=arms, purse=purse, graphs=graphs, answers_sha256=hashlib.sha256(open(f, "rb").read()).hexdigest(), complete=True))
    print("written", f, flush=True)


if __name__ == "__main__":
    contract.check()
    print("card", RD.cap(6), "GB", flush=True)
    name, mode, lib = sys.argv[1], sys.argv[2], Library(sys.argv[3])
    if mode == "dev":
        dev(name, lib, sys.argv[4], *map(int, sys.argv[5:]))
    else:
        t1(name, lib, sys.argv[4], sys.argv[5], [x for x in sys.argv[6:] if "=" not in x], **{k: float(v) for k, v in (x.split("=") for x in sys.argv[6:] if "=" in x)})
