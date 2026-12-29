"""Which features matter, or only how they are read out? (R000055/F103, round 38) python split.py NAME PRACTICE [groups=256 seed=95 train=768 donor=0]      PRACTICE: record of banked.py whose locked rule is used
Five recipients a group share donor, first rows, bank, lots and questions' places:
  unchanged  /  new readout: the donor's two features, another readout outside  /  changed feature: one operation replaced, the donor's readout  /  other columns: a law of its own on four other columns  /  a changed feature nobody asks about
Six telling lots for everybody (episode.research_episode), the donor's nodes stay. Four actions, deployed from the recipient's 32 rows (``donor=1``: with the donor's rows as well, which only teach the inside):
  keep     one readout for both sides          edit     the likeliest replacement, one readout          split    the donor's nodes, each side with a readout of its own (bank.deploy, change 8T + 2)          raw      all columns outside, fitted outside (8T + 3)
Evidence for every action from the SAME paid rows: the forecasts of every lot from what was known before it (keep and edit under the donor's readout, split and raw from the lots before), and the score of its own fit on the outside rows, each without itself.
  weights          prior .3 keep, .3 edits, .2 split, .2 raw, times the forecasts (trust as locked)          likelihood      the same without a prior          scores          the best fit
  split or shared  keep against split alone, by their scores (cross-fitted)          line     linear in weights and scores, fitted on practice losses          gate / blind / crossed   as in gate.py
Contrasts said beforehand: split over keep where only the readout is new; edit over split where a feature changed. Class names are NOT treated as the right action; "half told" is the best action on half the questions judged on the other half.
All questions of all five recipients, groups as units; positive = the first is better."""
import json
import math
import sys
import time

import numpy as np
import torch

from swm2.v3gpu import bank as BK, contract, episode as E, records as RD, solve as SO, tables as TB
from evidence import pair
import banked as B
import gate as GT
import twins as TW

T, D, F, J, KINDS = B.T, B.D, B.F, 5, ("unchanged", "new readout", "changed feature", "other columns", "changed, nobody asks")
ACTS, HEARS, PRIOR = ("keep", "edit", "split", "raw"), [2, 3, 1, 0, 3], (.3, .3, .2, .2)
A_ = len(ACTS)


def invent(seed, groups):
    G, key = [], 0
    a, b = np.meshgrid(B.grid, B.grid, indexing="ij")
    while len(G) < J * groups:
        r = np.random.default_rng([seed, 38, key])
        key += 1
        d, k = int(r.integers(7, D + 1)), int(r.integers(2, 5))
        X = r.normal(0, 1, (4096, D)).astype(np.float32)
        X[:, d:] = 0
        use, node, perm = r.choice(len(B.OPS), 4, replace=False), int(r.integers(2)), r.permutation(d)
        slots, c, side = perm[:4], int(perm[4]), int(r.choice([-1, 1]))
        others = r.permutation([q for q in range(d) if q not in slots and q != c] + list(r.choice(slots, 4, replace=False)))      # as many free columns as there are, the donor's in other places
        others = np.array(sorted(others, key=lambda q: q in slots)[:4])[r.permutation(4)]
        new = int(r.choice([o for o in use if o != use[node]]))
        tr = BK.units(torch.tensor(np.stack([B.OPS[o](a, b) for o in (int(use[0]), int(use[1]), new, int(use[2]), int(use[3]))]))).numpy().astype(np.float32)
        q = lambda s, nodes, h: BK.quantities(torch.tensor(tr)[None], torch.tensor(s.copy())[None], torch.tensor([nodes]), torch.tensor([h]), torch.tensor(X)[None], torch.ones(1, len(X), dtype=torch.bool))[0].numpy()
        f0, f1, f2 = q(slots, [0, 2], 0), q(slots, [0, 2], BK.named(5, node, 2, 0, 0)), q(others, [6, 8], 0)
        outside = side * X[:, c] > 0

        def readout():
            W, o, p = r.normal(0, 1.2, (12, 2)), r.normal(0, 1, 12), r.uniform(0, 6.3, 12)
            s = lambda v: np.sin(v @ W.T + p) @ o
            cuts = np.quantile(s(f0), np.arange(1, k) / k)
            return lambda v, own=False: np.searchsorted(np.quantile(s(v), np.arange(1, k) / k) if own else cuts, s(v))
        R1, R2, R3 = readout(), readout(), readout()
        f, g, h, u = R1(f0), R1(f1), R2(f0), R3(f2, True)
        inn, out = np.nonzero(~outside[1024:])[0] + 1024, np.nonzero(outside[1024:])[0] + 1024
        if min((f[out] != z[out]).mean() for z in (g, h, u)) < .15 or np.bincount(f[:1024], minlength=k).min() < 1024 / k / 3 or len(np.unique(f[inn[:F]])) < 2:
            continue
        flip = int(r.integers(2))
        lots, mixed, only = np.stack([inn[F:F + 24], out[:24]][::-1 if flip else 1]), np.concatenate([inn[200:328], out[200:328]]), inn[200:456]
        t0, t1, what = TW.shelves(r, use)
        for j, z in enumerate((f, h, g, u, g)):
            y, ask = np.where(outside, z, f), only if j == 4 else mixed
            G.append(dict(first=X[inn[:F]], first_y=f[inn[:F]], lots=X[lots], asked=X[ask], donor_X=X[:1024], donor_y=f[:1024], k=k, slots=slots, tables=t0, sharper=t1, replies=y[lots], y=y[ask], what=what, node=node, new=new if j in (2, 4) else -1))
    t = lambda q: torch.as_tensor(np.stack([g[q] for g in G]), device="cuda")
    return {q: GT.Shared(G, q, J) if q in GT.COMMON else t(q) for q in G[0] if q not in ("replies", "y")}, np.stack([g["replies"] for g in G]), t("y")


def actions(s, T_):
    act = BK.actions(s)
    return torch.stack([act[:, 0], act[:, 1], torch.full_like(act[:, 0], 8 * T_ + 2), torch.full_like(act[:, 0], 8 * T_ + 3)], 1)


def evidence(b, tr, s, trust, donor):
    """[B, 6 lots, 4 + 4 + 1]: entropy of every action's forecast before the lot and its error after it, classes; [B, 9]: summed forecasts and scores of the four actions, classes; [B, 9] what was known before the first answer"""
    act, k = actions(s, b.T), torch.log(b.k.float())[:, None]
    X, y, on = b.bought()
    o, r = b.outside(X), torch.arange(b.B, device=b.dev)
    K = BK.quantities(b.tables, b.slots, s.nodes, act[:, 0], X, o)
    even = torch.where(b.classes, -torch.log(b.k.float())[:, None], -1e9)
    H = lambda p: -(p.exp() * p.clamp(min=-30)).sum(-1).mean(-1)
    lots, seen = [], on & ~o
    n0 = X.shape[1] - 4 * len(tr)
    rows = (on & o).float().cumsum(1)                                                        # number of the outside row in the order of purchase
    for t, st in enumerate(tr):
        have = on & o & (rows <= 4 * t)
        at = (on & o & (rows > 4 * t) & (rows <= 4 * t + 4)).float().topk(4, 1, sorted=True).indices.sort(1).values
        if t:
            own = [TB.solved(M, M.gather(1, at[..., None].expand(-1, -1, M.shape[2])), y, have, b.classes, 64) for M in (K, X)]
        else:
            own = [even[:, None].expand(-1, 4, -1)] * 2
        f = torch.stack([st.four[:, 0], st.four[:, 2], *own], 1)                             # [B, 4 actions, 4 labels, C]
        assert torch.equal(y.gather(1, at), st.replies)
        miss = -f.gather(3, st.replies[:, None, :, None].expand(-1, A_, -1, 1))[..., 0].clamp(min=-7)
        lots.append(torch.cat([H(f) / k, miss.mean(2) / k, k], 1))
        if t == 0:
            now = torch.cat([H(f)[:, :2] / k, H(st.four)[:, [1, 3]] / k, st.tells[:, None] * 4, (st.four.exp()[:, 0] - st.four.exp()[:, 1]).abs().sum(2).mean(1)[:, None], (st.four.exp()[:, 0] - st.four.exp()[:, 3]).abs().sum(2).mean(1)[:, None], k, k ** 2], 1)
    lots = torch.stack(lots, 1)
    fit = torch.stack([score(b, s.nodes, act[:, j], X, y, on, o, donor) for j in range(A_)], 1)
    return lots, torch.cat([-trust * 4 * k * lots[:, :, A_:2 * A_].sum(1), fit, k], 1), now


def score(b, nodes, h, X, y, on, o, donor):
    """Mean score of the outside rows, each forecast without itself by the fit ``bank.deploy`` would make"""
    last = 8 * b.T
    wide, apart = h[0] == last + 3, h[0] > last
    K = X if wide else BK.quantities(b.tables, b.slots, nodes, h, X, o)
    rows, yy, n = on & o if apart else on, y, K.shape[1]
    if donor and not apart:
        K = torch.cat([K, BK.quantities(b.tables, b.slots, nodes, h, b.donor_X, torch.zeros_like(b.donor_y, dtype=torch.bool))], 1)
        rows, yy = torch.cat([rows, torch.ones_like(b.donor_y, dtype=torch.bool)], 1), torch.cat([y, b.donor_y], 1)
    out = []
    for i in torch.arange(len(K), device=K.device).split(8):
        a = SO.solve(K[i], K[i, :1], yy[i], rows[i], b.classes[i])[0][:, :n]
        w = (on & o)[i].float()
        out.append((a.gather(2, y[i][..., None])[..., 0] * w).sum(1) / w.sum(1).clamp(min=1))
    return torch.cat(out)


@torch.no_grad()
def played(g, R, y, rule, donor, more):
    out, put = {}, lambda n, v: out.setdefault(n, []).append(v.float().cpu())
    for i in GT.batches(R):
        b = B.bench(g, R, i)
        nodes = BK.donors(B.bench(g, R, i[::J])).repeat_interleave(J, 0)
        _, tr, s = BK.episode(rule, b, nodes=nodes)
        act, r = actions(s, b.T), torch.arange(len(i), device="cuda")
        for n, v in zip(("lots", "end", "now"), evidence(b, tr, s, rule.trust, donor)):
            put(n, v)
        put("answers", torch.stack([E.deploy(BK.Grafted(b.tables, b.slots, nodes, act[:, j]), b, None, None, None, donor=donor) for j in range(A_)], 1))
        if more:
            z = B.bench(g, R, i, tables="sharper")
            z.sold = b.sold.clone()
            put("answers, sharper", torch.stack([E.deploy(BK.Grafted(z.tables, z.slots, nodes, act[:, j]), z, None, None, None, donor=donor) for j in range(A_)], 1))
            e = act[:, 1] - 1
            put("found", torch.stack([e // (4 * T) == g["node"][i], (e // (4 * T) == g["node"][i]) & (g["what"][i] == g["new"][i][:, None])[r, e % (4 * T) // 4]], 1))
    return {k: torch.cat(v) for k, v in out.items()}


class Gate(GT.Gate):
    def __init__(self, *a, h=48):
        super().__init__(*a, h=h)
        self.out[2] = torch.nn.Linear(h, A_)


def gates(P, L, blind, seeds=4):
    """gate.gates with four actions"""
    was, GT.Gate = GT.Gate, Gate
    try:
        return GT.gates(P, L, blind, seeds)
    finally:
        GT.Gate = was


def line(P, L, use):
    """Softmax of a linear map of ``use`` columns of "end", fitted to the expected loss after deployment on the first three quarters"""
    x, l, n = P["end"][:, use].cuda(), L.cuda(), len(L) // J * 3 // 4 * J
    m, s, best = x.mean(0), x.std(0) + 1e-3, None
    q = lambda W, x: torch.cat([(x - m) / s, torch.ones_like(x[:, :1])], 1) @ W.T
    for wd in (1e-4, 1e-3, 1e-2):
        W = torch.zeros(A_, len(use) + 1, device="cuda", requires_grad=True)
        o = torch.optim.LBFGS([W], max_iter=200, line_search_fn="strong_wolfe")

        def f():
            o.zero_grad()
            v = (torch.softmax(q(W, x[:n]), 1) * l[:n]).sum(1).mean() + wd * W[:, :-1].square().sum()
            v.backward()
            return v
        o.step(f)
        with torch.no_grad():
            v = float((torch.softmax(q(W, x[n:]), 1) * l[n:]).sum(1).mean())
        if best is None or v < best[0]:
            best = v, W.detach(), wd
    return lambda P: torch.log_softmax(q(best[1], P["end"][:, use].cuda()), 1).cpu()


if __name__ == "__main__":
    contract.check()
    name, practice, kw, t0 = sys.argv[1], sys.argv[2], dict(x.split("=", 1) for x in sys.argv[3:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 3))), "GB", flush=True)
    n, seed, m, donor = int(kw.get("groups", 256)), int(kw.get("seed", 95)), int(kw.get("train", 768)), bool(int(kw.get("donor", 0)))
    k = RD.facts(f"v3_banked_{practice}")["locked"]
    rule = BK.Rule(1., 6, k["prior"], True, False, k["keep"], k["gain"], k["trust"])
    g, R, y = invent(seed + 1000, m)
    P = played(g, R, y, rule, donor, False)
    L = GT.lost(P["answers"], y).mean(2)
    print("practice", len(L), "recipients", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    how, note = {}, {}
    how["gate"], note["gate"] = gates(P, L, False)
    how["blind"], note["blind"] = gates(P, L, True)
    how["line"], how["line, scores only"] = line(P, L, list(range(2 * A_))), line(P, L, list(range(A_, 2 * A_)))
    how["weights"], how["likelihood"], how["scores"] = lambda P: P["end"][:, :A_] + torch.tensor(PRIOR).log(), lambda P: P["end"][:, :A_], lambda P: P["end"][:, A_:2 * A_] * 32
    how["split or shared"] = lambda P: P["end"][:, A_:2 * A_] * 32 + torch.tensor([0., -1e3, 0., -1e3])
    always = lambda j: lambda P: torch.nn.functional.one_hot(torch.full((len(P["end"]),), j), A_).float() * 50
    how.update({w: always(j) for j, w in enumerate(ACTS)})
    hold = len(L) // J * 3 // 4 * J
    held = {w: round(float(L[hold:].gather(1, f({q: v[hold:] for q, v in P.items()}).argmax(1)[:, None]).mean()), 4) for w, f in how.items()}
    cheap = min((w for w in how if w not in ("gate", "blind")), key=lambda w: held[w])
    print("held practice groups", json.dumps(held), "strongest cheap rule:", cheap, note, round(time.time() - t0), "s", flush=True)

    g, R, y = invent(seed, n)
    P = played(g, R, y, rule, donor, True)
    A3, S3, kind = GT.lost(P["answers"], y), GT.lost(P["answers, sharper"], y), torch.arange(len(y)) % J
    pick = lambda A, a: A[torch.arange(len(A)), a]
    choice = {w: f(P).argmax(1) for w, f in how.items()}
    choice["crossed"] = choice["gate"][torch.arange(len(y)) // J * J + torch.tensor(HEARS)[kind]]
    A, half = {w: pick(A3, a) for w, a in choice.items()}, torch.arange(A3.shape[2]) % 2 == 0
    A["half told"] = torch.where(half, pick(A3, A3[..., ~half].mean(2).argmin(1)), pick(A3, A3[..., half].mean(2).argmin(1)))
    for w in dict.fromkeys((cheap, "gate", *ACTS)):
        A[w + ", sharper"] = pick(S3, choice[w])
    for w in ("weights", "line", "gate", "scores"):
        A["soft " + w] = GT.lost(torch.logsumexp(P["answers"] + torch.log_softmax(how[w](P), 1)[:, :, None, None], 1), y)
    ok = []
    for i in GT.batches(R)[:8]:                                                              # the live path, the gate inside: the same choices and answers
        def decide(b, tr, s):
            lots, end, now = evidence(b, tr, s, rule.trust, donor)
            return actions(s, b.T).gather(1, how["gate"](dict(lots=lots, end=end, now=now)).argmax(1).cuda()[:, None])[:, 0]
        b = B.bench(g, R, i)
        rule.decide = decide
        art, _, s = E.research_episode(None, b, None, None, None, policy=rule)
        rule.decide = None
        a = GT.lost(E.deploy(art, b, None, None, None, donor=donor).cpu(), y[i])
        ok.append([float((art.change == actions(s, b.T).gather(1, choice["gate"].cuda()[i][:, None])[:, 0]).float().mean()), float((a - A["gate"][i.cpu()]).abs().max()),
                   bool(torch.equal(a, GT.lost(E.deploy(art.swapped(art.change * 0).swapped(art.change), b, None, None, None, donor=donor).cpu(), y[i])))])
    live = dict(same_choice=min(o[0] for o in ok), largest_difference=round(max(o[1] for o in ok), 6), restored=all(o[2] for o in ok))
    print("live path", live, flush=True)
    M = {w: v.mean(1) for w, v in A.items()}
    by = lambda w, j=None: M[w].view(-1, J).mean(1) if j is None else M[w].view(-1, J)[:, j]
    table = {w: [round(float(by(w).mean()), 4)] + [round(float(by(w, j).mean()), 4) for j in range(J)] for w in A}
    share = {w: [[round(float((a[kind == j] == c).float().mean()), 3) for c in range(A_)] for j in range(J)] for w, a in choice.items() if w not in ACTS}
    print(f"{'loss':28s}", ["all", *KINDS], flush=True)
    for w, v in table.items():
        print(f"    {w:28s}", v, flush=True)
    for w, v in share.items():
        print(f"    {'/'.join(ACTS)} by {w:22s}", v, flush=True)
    print("    likeliest edit where a feature changed: right node, right word", [round(float(x), 3) for x in P["found"][kind == 2].mean(0)], flush=True)
    said = {"new readout: split over keep": pair(by("keep", 1), by("split", 1)), "changed feature: edit over split": pair(by("split", 2), by("edit", 2)), "changed feature: edit over keep": pair(by("keep", 2), by("edit", 2)), "new readout: split over edit": pair(by("edit", 1), by("split", 1)),
            "other columns: raw over split": pair(by("split", 3), by("raw", 3)), "changed feature, sharper: edit over split": pair(by("split, sharper", 2), by("edit, sharper", 2)), "unchanged: split over keep": pair(by("keep", 0), by("split", 0))}
    todo = [("half told", cheap), ("half told", "gate"), (cheap, "split or shared"), (cheap, "weights"), (cheap, "likelihood"), ("likelihood", "weights"), ("split or shared", "keep"), ("gate", cheap), ("gate", "weights"), ("gate", "likelihood"), ("gate", "blind"), ("gate", "crossed"),
            (f"{cheap}, sharper", cheap), ("gate, sharper", "gate"), ("soft line", "line"), ("soft gate", "gate"), ("soft gate", "soft line")]
    res = {f"{a} over {b}": dict(all=pair(by(b), by(a)), **{KINDS[j]: pair(by(b, j), by(a, j)) for j in range(J)}) for a, b in todo if a != b}
    for w, v in [*said.items(), *res.items()]:
        print("      ", f"{w:44s}", v, flush=True)
    c = lambda w: w not in res or res[w]["all"][1] > 0
    verdict = dict(distinction=said["new readout: split over keep"][1] > 0 and said["changed feature: edit over split"][1] > 0, room=c(f"half told over {cheap}"), gate=c(f"gate over {cheap}") and c("gate over blind") and c("gate over crossed"), sharper=c(f"{cheap}, sharper over {cheap}"))
    print(cheap, verdict, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    RD.save(f"v3_split_{name}", dict(practice=practice, groups=n, seed=seed, train=m, donor=donor, rule=k, held=held, cheap=cheap, starts=note, loss=table, shares=share, contrasts=said, results=res, live=live, verdict=verdict, seconds=round(time.time() - t0), complete=True))
    torch.save({w: v for w, v in M.items()} | {"found": P["found"]}, f"{RD.RUNS}/v3_split_{name}_losses.pt")
