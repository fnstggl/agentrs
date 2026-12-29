"""Are the learned answers of round 27 worth something beyond EVERY ordinary combination of the same ingredients, when the purchases are the ordinary ones? (round 37)
python companions.py NAME DECISIONS [lock=384 judge=384 seed=31]      DECISIONS: record of revised.py that names the two policies
Everybody buys m telling lots where something is asked outside, none elsewhere (to be seen in the inputs); m is chosen for every arm on practice groups by its priced loss.
Ingredients: the eight ordinary learners of relations.controls (donor, few-row learner, gates, mixtures over renamings and over output maps), and four of them once more with a STRONGER donor: twelve small networks fitted to the same
1024 rows (donornets.py; in round 27 every ordinary rival had only the exact solve, which networks beat by a third). A combination multiplies powers of the forecasts, or averages them after a temperature each; its
numbers are separate for questions inside and outside and may move with the certainty of the hypotheses; fitted on the first half of the practice groups, form chosen on the second. So a wrong sharpness of any learner is repaired for everybody.
  ordinary, as before all eight of round 27           ordinary     all twelve
  + core              the twelve and the answers of the core that hears (given the donor's forecasts it learned with, and once more given the stronger ones)          + twin      the same with its twin that hears nothing after the first rows
  + core, crossed     the numbers of "+ core"; the core hears another recipient's replies, the ordinary learners the right ones
  core alone          the core with its own temperature
Groups are the units (t over 12 blocks), fresh laws decide. Positive = the first is better."""
import json
import sys
import time

import torch

from swm2.v3gpu import contract, records as RD, relations as RL
import donornets as DN
from evidence import pair
from revise import bank_of, live
from revised import asks, groups4, policy
from rooms import HEARS

LEARN = ("retain", "discard", "gate", "local", "local, outside rows", "mixture", "mixture, outside rows", "maps")
SURE = ("local, outside rows", "mixture, outside rows", "maps")
AGAIN = ("retain", *SURE)
MOST = 7


@torch.no_grad()
def answers(b, b2, agents, chunk=96):
    """-> for every m: forecasts [N, q, 12 + 6, C] of the ordinary learners, then core, twin, crossed core, each with either donor; certainties [N, 6]; labels, classes, side of every question, whether anything is asked outside"""
    A, S, rest = [[] for _ in range(MOST)], [[] for _ in range(MOST)], [[], [], [], []]
    for (g, k), (g2, _) in zip(groups4(b, chunk), groups4(b2, chunk)):
        r = torch.arange(len(k), device="cuda")
        at = RL.asked(g, k)
        t, far = g.y[r, k].long().gather(1, at), (g.X.gather(1, at[..., None].expand(-1, -1, RL.D)).gather(2, g.column[:, None, None].expand(-1, at.shape[1], 1))[..., 0] * g.side[:, None]) > 0
        for x, v in zip(rest, (t, torch.arange(RL.C, device="cuda")[None] < g.k[:, None], far, asks(g, at))):
            x.append(v)
        for m in range(MOST):
            s, s2, plan = {}, {}, g.telling[:, None].expand(-1, m)
            c, c2 = RL.controls(g, k, RL.bought(g, m, 0), at, s), RL.controls(g2, k, RL.bought(g2, m, 0), at, s2)
            own = [live(agents[w], h, k, w == "twin", plan, HEARS.cuda()[k] if x else None)[0] for w, x in (("core", False), ("twin", False), ("core", True)) for h in (g, g2)]
            A[m].append(torch.stack([*(c[n] for n in LEARN), *(c2[n] for n in AGAIN), *own], 2).float().clamp(min=-12)), S[m].append(torch.stack([z[n].float() for z in (s, s2) for n in SURE], 1))
    y, classes, far, ask = (torch.cat(x) for x in rest)
    A, S = [torch.cat(x) for x in A], [torch.cat(x) for x in S]
    for m in range(1, MOST):                                                                 # nothing asked outside: nothing is bought
        A[m], S[m] = torch.where(ask[:, None, None, None], A[m], A[0]), torch.where(ask[:, None], S[m], S[0])
    return dict(A=A, S=S, y=y, classes=classes, far=far.long(), ask=ask)


def mix(form, W, A, S, far, classes):
    """W [2 sides, 2 (powers, shares), learners, 1 + certainties]"""
    s = torch.cat([torch.ones_like(S[:, :1]), S], 1)
    a = torch.einsum("zpjs,ns->nzpj", W, s).gather(1, far[:, :, None, None].expand(-1, -1, 2, A.shape[2]))      # [n, q, 2, learners]
    no = ~classes[:, None]
    if form == "powers":
        return torch.log_softmax((A * a[:, :, 0, :, None]).sum(2).masked_fill(no, -1e9), 2)
    p = torch.log_softmax((A * torch.exp(a[:, :, 0, :, None])).masked_fill(no[:, :, None], -1e9), 3)
    return torch.logsumexp(p + torch.log_softmax(a[:, :, 1], 2)[..., None], 2)


def fitted(D, use, m, steps=250):
    """-> (form, moves with certainty, numbers), loss of the second half without price [N/2]"""
    n, best = len(D["y"]) // 2, None
    A = D["A"][m][:, :, use]
    for form in ("powers", "shares"):
        for moves in (False, True):
            W = torch.zeros(2, 2, len(use), 1 + D["S"][m].shape[1], device="cuda")
            W[:, 0, :, 0] = 1 / len(use) if form == "powers" else 0
            W.requires_grad_()
            o = torch.optim.Adam([W], lr=.03)
            for q in range(steps):
                i = torch.randint(n, (192,), device="cuda", generator=torch.Generator("cuda").manual_seed(q))
                w = W if moves else torch.cat([W[..., :1], W[..., 1:] * 0], 3)
                l = -mix(form, w, A[i], D["S"][m][i], D["far"][i], D["classes"][i]).gather(2, D["y"][i][..., None]).clamp(min=-9.21).mean() + 1e-4 * W.square().sum()
                o.zero_grad(), l.backward(), o.step()
                for x in o.param_groups:
                    x["lr"] = .03 * (1 - q / steps) + 1e-3
            w = (W if moves else torch.cat([W[..., :1], W[..., 1:] * 0], 3)).detach()
            v = lost(D, use, m, (form, w))[n:]
            if best is None or float(v.mean()) < float(best[1].mean()):
                best = (form, w), v
    return best


@torch.no_grad()
def lost(D, use, m, how):
    return torch.cat([-mix(how[0], how[1], D["A"][m][i][:, :, use], D["S"][m][i], D["far"][i], D["classes"][i]).gather(2, D["y"][i][..., None])[..., 0].clamp(min=-9.21).mean(1) for i in torch.arange(len(D["y"]), device="cuda").split(256)])


if __name__ == "__main__":
    contract.check()
    name, dec, kw, t0 = sys.argv[1], sys.argv[2], dict(x.split("=", 1) for x in sys.argv[3:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 5))), "GB", flush=True)
    nl, nj, seed, d = int(kw.get("lock", 384)), int(kw.get("judge", 384)), int(kw.get("seed", 31)), RD.facts(f"v3_revised_{dec}")
    agents = {}
    for w, n in (("core", d["full"]), ("twin", d["blind"])):
        agents[w], deaf = policy(n, d["steps"])
        assert deaf == (w == "twin")
    J, L8 = len(LEARN) + len(AGAIN), len(LEARN)
    USE = {"ordinary": list(range(J)), "ordinary, as before": list(range(L8)), "+ core": [*range(J), J, J + 1], "+ twin": [*range(J), J + 2, J + 3], "core alone": [J, J + 1], "inference, stronger donor": [L8 + AGAIN.index("mixture, outside rows")],
           "as before + core": [*range(L8), J], "inference alone": [LEARN.index("mixture, outside rows")]}

    def both(w, s, n, fams):
        b = bank_of(w, s, n, fams)
        return b, DN.stronger(b, w, s, fams)
    D = answers(*both("lock", seed, nl, RL.PRACTICE), agents)
    print("practice groups answered", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    half, how, best, held = nl * 2, {}, {}, {}
    for a, use in USE.items():
        for m in range(MOST):
            how[a, m], v = fitted(D, use, m)
            held[f"{a} {m}"] = round(float((v + RL.PRICE * m * D["ask"][half:]).mean()), 4)
        best[a] = min(range(MOST), key=lambda m: held[f"{a} {m}"])
    print("held practice groups, priced", json.dumps(held), "lots", best, round(time.time() - t0), "s", flush=True)
    del D
    res = {}
    for word, s, fams in (("practice laws", seed + 1, RL.PRACTICE), ("fresh laws", seed + 2, RL.FRESH)):
        E = answers(*both("judge", s, nj, fams), agents)
        v = lambda a, m, use=None: lost(E, use or USE[a], m, how[a, m]).view(-1, 4).cpu()
        fee = lambda m: RL.PRICE * m * E["ask"].view(-1, 4).float().cpu()
        P = {a: v(a, best[a]) + fee(best[a]) for a in USE}
        cross = [*range(J), J + 4, J + 5]
        P["+ core, crossed"] = v("+ core", best["+ core"], cross) + fee(best["+ core"])
        pr = lambda a, b: dict(all=pair(P[b].mean(1), P[a].mean(1), 12), **{k: pair(P[b][:, i], P[a][:, i], 12) for i, k in enumerate(RL.KINDS)})
        r = dict(priced={a: [round(float(x.mean()), 4), [round(float(z), 4) for z in x.mean(0)]] for a, x in P.items()},
                 over={f"{a} over {b}": pr(a, b) for a, b in (("+ core", "ordinary"), ("+ twin", "ordinary"), ("+ core", "+ twin"), ("+ core", "+ core, crossed"), ("+ core, crossed", "ordinary"), ("ordinary", "ordinary, as before"), ("inference, stronger donor", "inference alone"), ("as before + core", "ordinary, as before"), ("core alone", "inference alone"), ("core alone", "inference, stronger donor"), ("core alone", "ordinary"))},
                 same_lots={m: {f"{a} over {b}": pair(v(b, m).mean(1), v(a, m).mean(1), 12) for a, b in (("+ core", "ordinary"), ("+ twin", "ordinary"), ("core alone", "ordinary"), ("as before + core", "ordinary, as before"))} for m in (0, 2, 4, 6)})
        res[word] = r
        for k, x in r["priced"].items():
            print("  ", word, f"{k:26s}", x, flush=True)
        for q in ("over", "same_lots"):
            for k, x in r[q].items():
                print("  ", word, q, k, x, flush=True)
    o = res["fresh laws"]["over"]
    verdict = dict(credit=o["+ core over ordinary"]["all"][1] > 0 and o["+ core over + twin"]["all"][1] > 0 and o["+ core over + core, crossed"]["all"][1] > 0)
    print("VERDICT", verdict, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    RD.save(f"v3_companions_{name}", dict(decisions=dec, lock=nl, judge=nj, seed=seed, held=held, lots=best, forms={f"{a} {m}": x[0] for (a, m), x in how.items()}, results=res, verdict=verdict, seconds=round(time.time() - t0), complete=True))
