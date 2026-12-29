"""Does an investigator that chooses its observations by what they tell about its explanations find the right computation with fewer labels, and does EXPERIENCE make it better at that? (round 40)
python probe.py NAME GROWN practice|LOCK [tests=4 part=5 streams=0 trusts=.3,.6,1 seed=]      GROWN: record of growing.py, whose operations of every stream are used
A fresh problem: 1024 inputs lie open, labels cost. Everybody begins with the same eight labels and buys lots of 4 (up to 32), 8 (up to 64), 16 (up to 128). After every lot the explanations are searched anew from all labels bought so far (streams.search): the best
64 sets of two operations on pairs of columns, the best 64 sets of plain columns, weighed by the rows left out. Every explanation says for every open row what its label would be, BEFORE it is bought. Who chooses the next rows:
  chance      the next rows in the file                     telling    where the explanations contradict each other most (expected information about which one is right)
  unsure      where the mixture itself is least sure: ordinary active learning                  crossed    telling, but for the explanations of the next problem of the stream (same operations, other columns): a choice that knows the kind and not the case
  plain chance, plain telling    the same with sets of plain columns only, and answered by them only: the ordinary investigator without operations
The four rows of a lot come from four random parts of the open rows. All answers: the mixture of all explanations fitted to the bought labels, on 512 questions.
Banks: four (after four problems), replay 16 (as long a training on these four), new 16 (twelve new problems). Units are streams; positive = the first is better."""
import json
import math
import sys
import time

import torch

from swm2.v3gpu import contract, records as RD, streams as ST
from evidence import pair
import growing as G

T, POOL = 4, ST.ROWS
STEPS = [4] * 6 + [8] * 4 + [16] * 4
SHOW = (8, 16, 24, 32, 48, 64, 96, 128)
WHO = {"new 16": ("chance", "telling", "unsure", "crossed"), "true": ("chance", "telling"), "replay 16": ("chance", "telling"), "four": ("chance", "telling")}
BANKS = ("four", "replay 16", "new 16", "true")


def entropy(lp):
    return -(lp.exp() * lp.clamp(min=-30)).sum(-1)


@torch.no_grad()
def explanations(V, R, y, k, bad, none, at, trust, plain_only):
    """V [m, N, rows] operations on all pairs, R [m, sets, rows, D] plain columns, ``at`` [m, n] the bought rows -> a function that says log probabilities of all explanations on given rows, their log weights, the leading binding"""
    m, n, r = len(y), at.shape[1], torch.arange(len(y), device="cuda")[:, None]
    yy = y.gather(1, at)
    Rn = R[torch.arange(m, device="cuda")[:, None, None], torch.arange(R.shape[1], device="cuda")[None, :, None], at[:, None]]
    v, j = ST.scored(Rn, yy, k).masked_fill(none, 1e9).topk(64, 1, largest=False)
    plain, wp = Rn[r, j], -trust * n * v - (~none).sum(1).float().log()[:, None]
    if plain_only:
        sets, words, w = None, None, wp
    else:
        sets, l, size = ST.search(V.gather(2, at[:, None].expand(-1, V.shape[1], -1)), yy, k, bad, 24 if n <= 32 else 12 if n <= 64 else 8)
        words, w = torch.stack([V[r, sets[..., q]].gather(2, at[:, None].expand(-1, 64, -1)) for q in (0, 1)], -1), torch.cat([-trust * n * l - size[:, None], wp], 1)

    def say(rows):
        """rows [m, a] -> [m, explanations, a, C]"""
        a, out = rows.shape[1], []
        up = lambda z: z.repeat_interleave(64, 0)
        chunk = max(2 ** 24 // (n * a), 1)
        for fit, get in ((words, None if sets is None else torch.stack([V[r, sets[..., q]].gather(2, rows[:, None].expand(-1, 64, -1)) for q in (0, 1)], -1)),
                         (plain, R[r, j].gather(2, rows[:, None, :, None].expand(-1, 64, -1, ST.D)))):
            if fit is not None:
                f, g, yu, ku = fit.flatten(0, 1), get.flatten(0, 1), up(yy), up(k)
                out.append(torch.cat([ST.foretell(f[i], yu[i], ku[i], g[i]) for i in torch.arange(len(f), device="cuda").split(chunk)]).view(m, 64, a, ST.C))
        return torch.cat(out, 1)
    return say, torch.log_softmax(w, 1), None if sets is None else sets[:, 0]


@torch.no_grad()
def investigate(V, R, y, k, d, bad, none, who, trust, seed, columns=None):
    """-> {labels bought: loss [m]}, {labels: right pairs}, {labels: information expected of the lot, surprise}"""
    m, plain_only = len(y), who.startswith("plain")
    at = torch.arange(8, device="cuda").expand(m, -1)
    ask = torch.arange(POOL, POOL + ST.ASKED, device="cuda").expand(m, -1)
    g, loss, hit, said = torch.Generator("cuda").manual_seed(seed), {}, {}, {}
    part = torch.rand(m, POOL, device="cuda", generator=g).argsort(1).argsort(1) % 16        # every row belongs to one of sixteen random parts
    pool = torch.arange(POOL, device="cuda").expand(m, -1)
    pairs = ST.PAIRS.cuda()
    for t in range(len(STEPS) + 1):
        n = at.shape[1]
        say, w, lead = explanations(V, R, y, k, bad, none, at, trust, plain_only)
        if n in SHOW:
            p = ST.mixed(say(ask), w)
            loss[n] = -p.gather(2, y[:, POOL:, None])[..., 0].mean(1).float().cpu()
            if lead is not None:
                hit[n] = G.right(pairs[lead % len(pairs)], columns).float().cpu()
        if t == len(STEPS):
            return loss, hit, said
        lot = STEPS[t]
        free = torch.ones(m, POOL, dtype=torch.bool, device="cuda").scatter(1, at, False)
        if who.endswith("chance"):
            new = torch.arange(n, n + lot, device="cuda").expand(m, -1)
        else:
            e = say(pool)                                                                    # [m, explanations, POOL, C]: said before anything is bought
            mean = ST.mixed(e, w)
            s = entropy(mean)
            if who != "unsure":
                s = s - (w.exp()[:, :, None] * entropy(e)).sum(1)
            if who == "crossed":
                s = s.roll(-1, 0)
            s = s.masked_fill(~free, -1)
            new = torch.stack([s.masked_fill(part % lot != q, -2).argmax(1) for q in range(lot)], 1)
            y_ = y.gather(1, new)
            said[n] = torch.stack([s.gather(1, new).mean(1), -mean.gather(1, new[..., None].expand(-1, -1, ST.C)).gather(2, y_[..., None])[..., 0].mean(1)]).cpu()
        at = torch.cat([at, new], 1)


@torch.no_grad()
def judged(words, seed, streams, E, trusts, arms, chunk=8):
    """words {bank: parameters [S, T, ..]}; arms [(bank, who, trust)] -> {arm: {labels: [S, tests]}}, the same for right pairs"""
    X, y, k, d, cc = (getattr(E, f).flatten(0, 1) for f in ("X", "y", "k", "d", "columns"))
    M, S, pairs, ops = E.S * E.P, E.S, ST.PAIRS.cuda(), [ST.operations(seed, s) for s in streams]
    out, hits, said = {}, {}, {}
    for i in torch.arange(M, device="cuda").split(chunk):
        R, none = ST.raw(X[i], d[i])
        bad = (pairs[None] >= d[i][:, None, None]).any(2).repeat(1, T)
        V = {}
        for bank, who, trust in arms:
            if bank and bank not in V:
                V[bank] = ST.values([ops[int(j) // E.P] for j in i], T, X[i]) if bank == "true" else ST.values([p[i // E.P].flatten(0, 1) for p in words[bank]], T, X[i])
            l, h, s = investigate(V.get(bank), R, y[i], k[i], d[i], bad, none, who, trust, int(i[0]), cc[i])
            for D_, x in ((out, l), (hits, h), (said, s)):
                for n, v in x.items():
                    D_.setdefault((bank, who, trust), {}).setdefault(n, []).append(v)
    cat = lambda D_: {a: {n: torch.cat(v).view(S, E.P) for n, v in x.items()} for a, x in D_.items()}
    return cat(out), cat(hits), {a: {n: torch.cat(v, 1).mean(1).tolist() for n, v in x.items()} for a, x in said.items()}


def until(L, goal):
    """Labels until the loss of a stream (its mean over problems) is at most ``goal``, linear between the looks, 192 if never"""
    n, out = list(SHOW), []
    for v in torch.stack([L[q].mean(1) for q in n], 1).tolist():
        j = next((j for j, x in enumerate(v) if x <= goal), None)
        out.append(192. if j is None else float(n[0]) if j == 0 else n[j - 1] + (v[j - 1] - goal) / (v[j - 1] - v[j]) * (n[j] - n[j - 1]))
    return torch.tensor(out)


if __name__ == "__main__":
    contract.check()
    name, grown, what, kw, t0 = sys.argv[1], sys.argv[2], sys.argv[3], dict(x.split("=", 1) for x in sys.argv[4:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 4))), "GB", flush=True)
    rec, saved = RD.facts(f"v3_growing_{grown}"), torch.load(f"{RD.RUNS}/v3_growing_{grown}_losses.pt", weights_only=False)["words"]
    seed, n, tests, part = rec["seed"], int(kw.get("streams", 0)) or rec["streams"], int(kw.get("tests", 4)), int(kw.get("part", 5))
    words = {b: [torch.cat([w[q].view(-1, T, *w[q].shape[1:]) for w in saved[b]])[:n].float().cuda() for q in range(6)] for b in BANKS if b != "true"}
    trusts = [float(x) for x in kw.get("trusts", ".3,.6,1").split(",")] if what == "practice" else [RD.facts(f"v3_probe_{what}")["trust"]]
    use = kw.get("banks", "new 16,replay 16,four,true").split(",")
    arms = [(b, w, t) for t in trusts for b in use for w in WHO[b] if t == trusts[0] or (b == "new 16" and w in ("chance", "telling"))] + [("", w, t) for w in ("plain chance", "plain telling") for t in trusts[:1]]
    E = ST.Problems(seed, range(n), tests, part)
    L, H, said = judged(words, seed, range(n), E, trusts, arms)
    trust = min(trusts, key=lambda t: sum(float(L[("new 16", w, t)][m].mean()) for w in ("chance", "telling") for m in SHOW[1:]))
    print("trust", trust, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    print(f"{'loss after so many labels':28s}", SHOW)
    for a, x in L.items():
        print(f"    {a[0]:10s}{a[1]:14s}{a[2]:4}", [round(float(x[m].mean()), 4) for m in SHOW], flush=True)
    print("right pairs in the lead")
    for a, x in H.items():
        print(f"    {a[0]:10s}{a[1]:14s}{a[2]:4}", [round(float(x[m].mean()), 3) for m in SHOW], flush=True)
    t, res = trusts[0], {}
    at = lambda b, w, m: L[(b, w, t)][m].mean(1)
    for m in (16, 32, 64, 128):
        for b in use:
            for o in WHO[b]:
                if o != "telling":
                    res[f"{b} {m}: telling over {o}"] = pair(at(b, o, m), at(b, "telling", m))
        gain = lambda b: at(b, "chance", m) - at(b, "telling", m)
        for o in [b for b in use if b in ("replay 16", "four")]:
            for w in ("chance", "telling"):
                res[f"{w} {m}: new over {o}"] = pair(at(o, w, m), at("new 16", w, m))
            res[f"{m}: what telling rows give, new over {o}"] = pair(gain("new 16"), gain(o))
        for w in ("chance", "telling"):
            res[f"new 16 {m}: {w} over plain {w}"] = pair(at("", f"plain {w}", m), at("new 16", w, m))
        res[f"plain {m}: telling over chance"] = pair(at("", "plain chance", m), at("", "plain telling", m))
    goal = float(kw.get("goal", rec.get("goal", .75)))
    need = {f"{b} {w}".strip(): until(L[(b, w, t)], goal) for b, w, q in L if q == t}
    res |= {f"labels to loss {goal}: {a} against {b}": pair(need[b], need[a]) for a, b in (("new 16 telling", "new 16 chance"), ("new 16 telling", "replay 16 telling"), ("new 16 chance", "replay 16 chance"), ("new 16 telling", "four chance"), ("new 16 telling", "plain telling"), ("true telling", "true chance")) if a in need and b in need}
    print("labels needed, 192 = never", {a: round(float(v.mean()), 1) for a, v in need.items()})
    for q, v in res.items():
        print("      ", f"{q:58s}", v, flush=True)
    key = lambda D_: {" | ".join(map(str, a)): {str(m): round(float(v.mean()), 4) for m, v in x.items()} for a, x in D_.items()}
    RD.save(f"v3_probe_{name}", dict(grown=grown, what=what, seed=seed, part=part, tests=tests, streams=n, trust=trust, loss=key(L), pairs=key(H), said={" | ".join(map(str, a)): x for a, x in said.items()}, needed={a: round(float(v.mean()), 1) for a, v in need.items()}, results=res, seconds=round(time.time() - t0)))
    torch.save(dict(L=L, H=H), f"{RD.RUNS}/v3_probe_{name}_losses.pt")
    print("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
