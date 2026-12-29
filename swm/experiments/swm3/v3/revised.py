"""Round 27, the decisions. python revised.py NAME FULL BLIND [marks=500,2000 looks=192 seed=11]
FULL and BLIND: names of two runs of revise.py (copies at the ``marks`` are read). Locked on 192 practice groups of their own ("lock"): the best cheap control with its purchase plan, the plan of the exact mixture, and for every policy, mark
and plan one weight with which its answers are mixed with the exact mixture on the same labels. Applied unchanged to groups with practice laws and with fresh laws that nobody has looked at ("judge"). Groups are the units: t over 12 blocks.
  own        every policy with its own purchases and its own stop; crossed: the same policy, its stopping rule included, hearing the replies of a recipient with another law outside
  same       both policies on identical purchases (six telling lots; three of each), alone and mixed with the exact mixture: what hearing the later replies is worth beyond an ordinary refit on the same labels
  forks      (R000045/F92) from the live state after eight rows, four telling lots, one stage of thought after each: new = the state goes on; reset = the state is emptied at the fork, the raw rows, the lots, the stages and the prices are
             the same; replay = the state goes on for as many stages without any new label; restart = all rows from the beginning with all stages. And how often the next purchase after the first lot differs between new and reset"""
import math
import sys
import time

import torch

from swm2.v3gpu import contract, records as RD, relations as RL
from evidence import pair
from revise import Episodes, Reviser, bank_of, live, purchase, score, stage
from rooms import HEARS, priced

SAME = {"six telling": (6, 0), "three of each": (3, 3), "none": (0, 0)}
WEIGHTS = (0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0)


def policy(name, mark):
    d = torch.load(f"{RD.RUNS}/v3_revise_{name}_{mark}.pt", map_location="cpu")
    a = Reviser(**d["cfg"]).cuda().eval()
    a.load_state_dict(d["m"], strict=True)
    return a, d["blind"]


def groups4(b, chunk):
    G = len(b)
    i, kind = torch.arange(G, device="cuda").repeat_interleave(4), torch.arange(4, device="cuda").repeat(G)
    for c in torch.arange(4 * G, device="cuda").split(chunk):
        yield b.pick(i[c]), kind[c]


@torch.no_grad()
def own(a, blind, b, crossed=False, chunk=128):
    """-> loss with price [G, 4], lots [G, 4], first choices [G, 4]"""
    out = [live(a, g, k, blind, None, HEARS.cuda()[k] if crossed else None) for g, k in groups4(b, chunk)]
    lots = torch.cat([o[1].sum(1).float() for o in out])
    first = torch.cat([o[3][:, 0] if o[3].shape[1] else torch.full((len(o[1]),), -1, device="cuda") for o in out])
    telling = torch.cat([(o[1].gather(1, g.telling[:, None])[:, 0]).float() for o, (g, k) in zip(out, groups4(b, chunk))])
    v = lambda x: x.view(len(b), 4).float().cpu()
    return v(torch.cat([o[2] for o in out]) + RL.PRICE * lots), v(lots), v(first), v(telling)


@torch.no_grad()
def same(a, blind, b, telling, placebo, chunk=128):
    """{weight of the policy: loss [G, 4] without price} of the mixture of its answers with the exact mixture, both with the same rows"""
    out = {w: [] for w in WEIGHTS}
    for g, k in groups4(b, chunk):
        names = [1] * telling + [0] * placebo
        plan = torch.stack([torch.where(torch.tensor(x == 1, device="cuda"), g.telling, 1 - g.telling) for x in names], 1) if names else torch.zeros(len(k), 0, dtype=torch.long, device="cuda")
        at = RL.asked(g, k)
        t = g.y[torch.arange(len(k), device="cuda"), k].long().gather(1, at)[..., None]
        p = live(a, g, k, blind, plan)[0].gather(2, t)[..., 0]
        m = RL.controls(g, k, RL.bought(g, telling, placebo), at)["mixture"].gather(2, t)[..., 0]
        for w in WEIGHTS:
            l = m if w == 0 else p if w == 1 else torch.logaddexp(p + math.log(w), m + math.log(1 - w))
            out[w].append(-l.clamp(min=-9.21).mean(1))
    return {w: torch.cat(v).view(len(b), 4).cpu() for w, v in out.items()}


@torch.no_grad()
def forks(a, blind, b, lots=4, chunk=128):
    """{new, reset, replay, restart: loss [G, 4] without price}, share of recipients whose own next step after the first lot differs between new and reset"""
    out, moved = {}, []
    for g, k in groups4(b, chunk):
        def go(kind_):
            ep = Episodes(g, k)
            st, o = stage(a, ep, None, blind)
            if kind_ == "restart":
                for _ in range(lots):
                    st = purchase(ep, st, o, g.telling)
                    o = {**o, **dict(zip(("next", "can"), ep.next())), "ahead": o["ahead"] * torch.nan}
                st = None
                for _ in range(lots + 1):
                    st, o = stage(a, ep, st, blind)
                return score(o, ep), None
            step = None
            for j in range(lots):
                if kind_ != "replay":
                    st = purchase(ep, st, o, g.telling)
                if kind_ == "reset" and j == 0:
                    st = None
                st, o = stage(a, ep, st, blind)
                if j == 0:
                    v, name = o["buy"].max(1)
                    step = torch.where(v > o["stop"], name, -1)
            return score(o, ep), step
        r = {x: go(x) for x in ("new", "reset", "replay", "restart")}
        for x, (l, _) in r.items():
            out.setdefault(x, []).append(l.clamp(max=9.21))
        moved.append((r["new"][1] != r["reset"][1]).float())
    return {x: torch.cat(v).view(len(b), 4).cpu() for x, v in out.items()}, round(float(torch.cat(moved).mean()), 4)


if __name__ == "__main__":
    contract.check()
    name, full, blind, kw = sys.argv[1], sys.argv[2], sys.argv[3], dict(x.split("=", 1) for x in sys.argv[4:])
    marks, looks, seed, t0 = [int(x) for x in kw.get("marks", "500,2000").split(",")], int(kw.get("looks", 192)), int(kw.get("seed", 11)), time.time()
    print("card", RD.cap(float(kw.get("gb", 5))), "GB", flush=True)
    banks = {"lock": bank_of("lock", 3, looks, RL.PRACTICE), "practice laws": bank_of("judge", seed, looks, RL.PRACTICE), "fresh laws": bank_of("judge", seed + 1, looks, RL.FRESH)}
    plans = [(t, p) for t in (0, 1, 2, 3, 4, 6) for p in (0,)] + [(0, 4), (1, 1), (2, 2), (3, 3)]
    P = {b: {p: priced(banks[b], *p) for p in plans} for b in banks}
    cheap = min((float(P["lock"][p][n].mean()), n, p) for p in plans for n in ("retain", "discard", "gate", "local"))[1:]
    mix = min((float(P["lock"][p]["mixture"].mean()), p) for p in plans)[1]
    locked, res = dict(cheap=cheap, mixture=mix, weights={}), {}
    print("locked", locked, round(time.time() - t0), "s", flush=True)
    agents = {(w, m): policy(n, m) for w, n in (("full", full), ("blind", blind)) for m in marks}
    W = {}
    for (w, m), (a, bl) in agents.items():
        for s, p in SAME.items():
            L = same(a, bl, banks["lock"], *p)
            W[w, m, s] = min((float(v.mean()), x) for x, v in L.items())[1]
            locked["weights"][f"{w} {m} {s}"] = W[w, m, s]
    for word in ("practice laws", "fresh laws"):
        b, r = banks[word], {}
        C, X = P[word][cheap[1]][cheap[0]], P[word][mix]["mixture"]
        show = lambda v: [round(float(v.mean()), 4), [round(float(x), 4) for x in v.mean(0)]]
        pr = lambda u, v: dict(all=pair(u.mean(1), v.mean(1), 12), **{k: pair(u[:, i], v[:, i], 12) for i, k in enumerate(RL.KINDS)}, relative=round(float(1 - v.mean() / u.mean()), 4))
        r["best cheap control"], r["exact mixture"], r["told"] = show(C), show(X), show(P[word][mix]["told"])
        O = {}
        for (w, m), (a, bl) in agents.items():
            l, lots, first, tell = O[w, m] = own(a, bl, b)
            c = own(a, bl, b, crossed=True)
            r[f"{w} {m}, own"] = dict(loss=show(l), lots=show(lots), telling=show(tell), over_cheap=pr(C, l), over_mixture=pr(X, l), crossed_minus_own=pr(c[0], l), traces_changed=round(float(((c[1] != lots) | (c[3] != tell)).float().mean()), 3))
        S = {(w, m, s): same(*agents[w, m], b, *p) for (w, m) in agents for s, p in SAME.items()}
        for s, p in SAME.items():
            x = S["full", marks[0], s][0.0]
            for m in marks:
                f, z = (S[w, m, s] for w in ("full", "blind"))
                r[f"{s}, {m}"] = dict(full=show(f[1.0]), blind=show(z[1.0]), mixture=show(x), hearing=pr(z[1.0], f[1.0]), hearing_beyond_refit=pr(z[W["blind", m, s]], f[W["full", m, s]]), full_and_mixture_over_mixture=pr(x, f[W["full", m, s]]))
            if len(marks) > 1:
                g = {m: S["blind", m, s][W["blind", m, s]] - S["full", m, s][W["full", m, s]] for m in (marks[0], marks[-1])}
                r[f"{s}, growth with practice"] = pr(g[marks[-1]], g[marks[0]])["all"]           # first minus second argument: late minus early
        L, moved = forks(*agents["full", marks[-1]], b)
        r["state after eight rows"] = dict(loss={x: show(v) for x, v in L.items()}, **{f"new over {x}": pr(L[x], L["new"]) for x in ("reset", "replay", "restart")}, next_step_differs=moved)
        res[word] = r
        for k, v in r.items():
            print("  ", word, "|", k, "|", v, flush=True)
    RD.save(f"v3_revised_{name}", dict(full=full, blind=blind, marks=marks, groups=looks, seed=seed, locked=locked, results=res, complete=True))
