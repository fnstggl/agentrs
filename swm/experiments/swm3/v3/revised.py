"""Round 27, the decisions. python revised.py NAME FULL BLIND STEPS early=FULL,BLIND,STEPS [looks=192 seed=21 gb=5]
FULL and BLIND: names of two runs of revise.py, read at the copy after STEPS; ``early``: two runs with a smaller budget of practice, each with a whole schedule of its own (a copy from the middle of a run still has a high learning rate).
Locked on 192 practice groups of their own ("lock"), before anything is judged: the best cheap control and the best ordinary inference, each with its way of buying (how many lots at most, none if nothing is asked outside, stop when one
hypothesis weighs enough), and one weight for every policy and plan with which its answers are mixed with the ordinary inference on the same rows. Applied unchanged to groups with practice laws and with fresh laws that nobody has looked at.
Groups are the units: t over 12 blocks. The fresh laws decide, the practice laws are reported beside them.
  own        every policy with its own purchases and stop; crossed: the same policy hearing the replies of a recipient with another law outside
  same       both policies on identical purchases, alone and mixed: what hearing the later replies is worth, also beyond an ordinary refit on the same labels; and its growth with practice, unmixed too (R000048)
  forks      (R000045/F92) one live state after eight rows, four telling lots, one stage of thought after each. new: the state goes on. reset: the state is emptied at the fork and reads everything anew; rows, lots, number of stages and noted
             errors stay. replay: as many stages without a new label. restart: all rows at once from an empty state, as many stages. All four situations occur in practice (revise.practise)
A pass is revision of OUTPUTS at most (R000048/F95): "maps" is the ordinary inference that can change outputs only."""
import math
import sys
import time

import torch

from swm2.v3gpu import contract, records as RD, relations as RL
from evidence import pair
from revise import Episodes, Reviser, bank_of, begin, live, purchase, stage
from rooms import HEARS

SAME = {"six telling": (6, 0), "three of each": (3, 3), "none": (0, 0)}
WEIGHTS = (0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0)
CHEAP, INFER = ("retain", "discard", "gate", "local", "local, outside rows"), ("mixture", "mixture, outside rows", "maps")
SURE, MOST = (2.0, 0.99, 0.95, 0.9, 0.8, 0.7), range(7)
T_ = lambda a, t: -a.gather(2, t)[..., 0].clamp(min=-9.21).mean(1)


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


def right(g, k):
    at = RL.asked(g, k)
    return at, g.y[torch.arange(len(k), device="cuda"), k].long().gather(1, at)[..., None]


# ---------------------------------------------------------------- ordinary learners that buy
def asks(g, at):
    """Is anything asked outside? To be seen in the inputs"""
    q = g.X.gather(1, at[..., None].expand(-1, -1, RL.D)).gather(2, g.column[:, None, None].expand(-1, at.shape[1], 1))[..., 0]
    return (q * g.side[:, None] > 0).any(1)


@torch.no_grad()
def table(b, chunk=128):
    """Loss without price and certainty of every ordinary learner after 0 to 6 telling lots -> {learner: [7, G, 4]}, {learner: [7, G, 4]}, asks [G, 4]"""
    L, S, A = {}, {}, []
    for g, k in groups4(b, chunk):
        at, t = right(g, k)
        A.append(asks(g, at))
        for m in MOST:
            s = {}
            for n, a in RL.controls(g, k, RL.bought(g, m, 0), at, s).items():
                L.setdefault(n, [[] for _ in MOST])[m].append(T_(a, t))
                S.setdefault(n, [[] for _ in MOST])[m].append(s.get(n, torch.zeros(len(k), device="cuda")))
    v = lambda D: {n: torch.stack([torch.cat(x).view(len(b), 4) for x in r]).cpu() for n, r in D.items()}
    return v(L), v(S), torch.cat(A).view(len(b), 4).cpu()


def bought_by(rule, S, A):
    """Lots [G, 4] a rule buys: one after the other, none if nothing is asked outside (``skip``), until ``most`` or until one hypothesis weighs ``sure``"""
    n, go = torch.zeros_like(A, dtype=torch.long), A | (not rule["skip"])
    for t in range(rule["most"]):
        go = go & (S[rule["learner"]][t] < rule["sure"])
        n = n + go
    return n


def paid(rule, T):
    L, S, A = T
    n = bought_by(rule, S, A)
    return L[rule["learner"]].gather(0, n[None])[0] + RL.PRICE * n, n


def lock(T, learners):
    rules = [dict(learner=l, most=m, skip=s, sure=c) for l in learners for m in MOST for s in (False, True) for c in (SURE if l in T[1] and float(T[1][l].max()) > 0 else SURE[:1])]
    return min(rules, key=lambda r: float(paid(r, T)[0].mean()))


@torch.no_grad()
def follow(rule, g, kind, host, at):
    """The same rule, live, with labels from a ``host`` (packet.py) -> answers, lots"""
    B = len(kind)
    r = torch.arange(B, device="cuda")
    y, on = g.y[r, kind].long().clone(), RL.bought(g, 0, 0)
    y[:, RL.FIRST:] = 0
    n, go, ans = torch.zeros(B, dtype=torch.long, device="cuda"), asks(g, at) | (not rule["skip"]), None
    for t in range(rule["most"] + 1):
        c, s = g.pick(r), {}
        c.y = y[:, None].expand(-1, 4, -1)
        a = RL.controls(c, kind, on, at, s)[rule["learner"]]
        ans = a if ans is None else torch.where((n == t)[:, None, None], a, ans)
        if t == rule["most"]:
            break
        go = go & (s.get(rule["learner"], torch.zeros(B, device="cuda")) < rule["sure"])
        if not go.any():
            break
        where, l, _ = host.buy(g.telling, go)
        y = y.scatter(1, where, torch.where(go[:, None], l, y.gather(1, where)))
        on = on.scatter(1, where, on.gather(1, where) | go[:, None])
        n = n + go
    return ans, host.sold


# ---------------------------------------------------------------- the learned policies
@torch.no_grad()
def own(a, blind, b, crossed=False, chunk=128):
    """-> loss with price [G, 4], lots [G, 4], telling lots [G, 4]"""
    out = [(live(a, g, k, blind, None, HEARS.cuda()[k] if crossed else None), g) for g, k in groups4(b, chunk)]
    lots = torch.cat([o[1].sum(1).float() for o, _ in out])
    telling = torch.cat([o[1].gather(1, g.telling[:, None])[:, 0].float() for o, g in out])
    v = lambda x: x.view(len(b), 4).float().cpu()
    return v(torch.cat([o[2] for o, _ in out]) + RL.PRICE * lots), v(lots), v(telling)


@torch.no_grad()
def same(a, blind, b, telling, placebo, partner, chunk=128):
    """{weight of the policy: loss [G, 4] without price} of its answers mixed with those of ``partner``, both with the same rows"""
    out = {w: [] for w in WEIGHTS}
    for g, k in groups4(b, chunk):
        names = [1] * telling + [0] * placebo
        plan = torch.stack([torch.where(torch.tensor(x == 1, device="cuda"), g.telling, 1 - g.telling) for x in names], 1) if names else torch.zeros(len(k), 0, dtype=torch.long, device="cuda")
        at, t = right(g, k)
        p = live(a, g, k, blind, plan)[0].gather(2, t)[..., 0]
        m = RL.controls(g, k, RL.bought(g, telling, placebo), at)[partner].gather(2, t)[..., 0]
        for w in WEIGHTS:
            l = m if w == 0 else p if w == 1 else torch.logaddexp(p + math.log(w), m + math.log(1 - w))
            out[w].append(-l.clamp(min=-9.21).mean(1))
    return {w: torch.cat(v).view(len(b), 4).cpu() for w, v in out.items()}


@torch.no_grad()
def forks(a, blind, b, lots=4, chunk=128):
    """{new, reset, replay, restart: loss [G, 4] without price}, share of recipients whose own next step after the first lot differs between new and reset"""
    out, moved = {}, []
    for g, k in groups4(b, chunk):
        no = torch.zeros(len(k), dtype=torch.bool, device="cuda")

        def go(fork):
            ep, step = Episodes(g, k), None
            if fork == "restart":
                for _ in range(lots):
                    purchase(ep, None, None, g.telling)
            st, o = stage(a, ep, None, blind)
            for j in range(lots):
                if fork in ("new", "reset"):
                    st = purchase(ep, st, o, g.telling)
                else:                                                                        # only thought, as in the stages of practice without a lot
                    st = purchase(ep, st, o, g.telling, no)
                if fork == "reset" and j == 0:
                    st = begin(a, ep, st)
                st, o = stage(a, ep, st, blind)
                if j == 0:
                    v, name = o["buy"].max(1)
                    step = torch.where(v > o["stop"], name, -1)
            return T_(o["answers"], ep.truth[..., None]), step
        r = {x: go(x) for x in ("new", "reset", "replay", "restart")}
        for x, (l, _) in r.items():
            out.setdefault(x, []).append(l)
        moved.append((r["new"][1] != r["reset"][1]).float())
    return {x: torch.cat(v).view(len(b), 4).cpu() for x, v in out.items()}, round(float(torch.cat(moved).mean()), 4)


if __name__ == "__main__":
    contract.check()
    name, full, blind, steps, kw = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), dict(x.split("=", 1) for x in sys.argv[5:])
    looks, seed, t0 = int(kw.get("looks", 192)), int(kw.get("seed", 21)), time.time()
    e = kw["early"].split(",")
    print("card", RD.cap(float(kw.get("gb", 5))), "GB", flush=True)
    banks = {"lock": bank_of("lock", 3, looks, RL.PRACTICE), "practice laws": bank_of("judge", seed, looks, RL.PRACTICE), "fresh laws": bank_of("judge", seed + 1, looks, RL.FRESH)}
    T = {b: table(v) for b, v in banks.items()}
    locked = dict(cheap=lock(T["lock"], CHEAP), inference=lock(T["lock"], INFER), maps=lock(T["lock"], ("maps",)), weights={})
    partner = locked["inference"]["learner"]
    print("locked", locked, round(time.time() - t0), "s", flush=True)
    agents = {("full", "late"): policy(full, steps), ("blind", "late"): policy(blind, steps), ("full", "early"): policy(e[0], int(e[2])), ("blind", "early"): policy(e[1], int(e[2]))}
    assert not agents["full", "late"][1] and agents["blind", "late"][1] and not agents["full", "early"][1] and agents["blind", "early"][1]
    W = {}
    for (w, m), ag in agents.items():
        for s, p in SAME.items():
            L = same(*ag, banks["lock"], *p, partner)
            W[w, m, s] = locked["weights"][f"{w} {m} {s}"] = min((float(v.mean()), x) for x, v in L.items())[1]
    res, verdict = {}, {}
    show = lambda v: [round(float(v.mean()), 4), [round(float(x), 4) for x in v.mean(0)]]
    pr = lambda u, v: dict(all=pair(u.mean(1), v.mean(1), 12), **{k: pair(u[:, i], v[:, i], 12) for i, k in enumerate(RL.KINDS)}, relative=round(float(1 - v.mean() / u.mean()), 4))
    for word in ("practice laws", "fresh laws"):
        b, r = banks[word], {}
        (C, nc), (X, nx), (M, nm) = (paid(locked[q], T[word]) for q in ("cheap", "inference", "maps"))
        r["best cheap control"], r["ordinary inference"], r["maps of outputs only"] = (dict(loss=show(v), lots=show(n.float())) for v, n in ((C, nc), (X, nx), (M, nm)))
        r["told, on the rows of the inference"] = show(T[word][0]["told"].gather(0, nx[None])[0] + RL.PRICE * nx)
        for (w, m), (a, bl) in agents.items():
            l, lots, tell = own(a, bl, b)
            c = own(a, bl, b, crossed=True)
            r[f"{w} {m}, own"] = dict(loss=show(l), lots=show(lots), telling=show(tell), over_cheap=pr(C, l), over_inference=pr(X, l), over_maps=pr(M, l), crossed=show(c[0]), crossed_over_cheap=pr(C, c[0]), crossed_minus_own=pr(c[0], l),
                                      traces_changed=round(float(((c[1] != lots) | (c[2] != tell)).float().mean()), 3))
        S = {(w, m, s): same(*agents[w, m], b, *p, partner) for (w, m) in agents for s, p in SAME.items()}
        for s in SAME:
            x, H = S["full", "late", s][0.0], {}
            for m in ("early", "late"):
                f, z = (S[w, m, s] for w in ("full", "blind"))
                H[m] = z[1.0] - f[1.0], z[W["blind", m, s]] - f[W["full", m, s]]
                r[f"{s}, {m}"] = dict(full=show(f[1.0]), blind=show(z[1.0]), inference=show(x), hearing=pr(z[1.0], f[1.0]), hearing_beyond_refit=pr(z[W["blind", m, s]], f[W["full", m, s]]), full_and_inference_over_inference=pr(x, f[W["full", m, s]]))
            r[f"{s}, growth of hearing with practice"] = dict(alone=pr(H["late"][0], H["early"][0])["all"], mixed=pr(H["late"][1], H["early"][1])["all"])      # late minus early
        L, moved = forks(*agents["full", "late"], b)
        r["state after eight rows"] = dict(loss={x: show(v) for x, v in L.items()}, **{f"new over {x}": pr(L[x], L["new"]) for x in ("reset", "replay", "restart")}, next_step_differs=moved)
        o, g = r["full late, own"], r["six telling, growth of hearing with practice"]
        h = RL.KINDS.index("holds")
        va = {"a tenth better than the cheap control": o["over_cheap"]["relative"] >= 0.1 and o["over_cheap"]["all"][1] > 0, "less loss on reversed": o["over_cheap"]["reversed"][1] > 0,
              "at most 2% worse on holds": o["loss"][1][h] <= 1.02 * r["best cheap control"]["loss"][1][h], "lead gone when crossed": o["crossed_over_cheap"]["all"][0] <= 0}
        verdict[word] = dict(a=all(va.values()), a_parts=va, b_beyond_ordinary_inference=o["over_inference"]["all"][1] > 0, c_growth_beyond_refit=g["mixed"][1] > 0, growth_alone=g["alone"][1] > 0,
                             information_over_replay=r["state after eight rows"]["new over replay"]["all"][1] > 0, state_over_reset=r["state after eight rows"]["new over reset"]["all"][1] > 0)
        verdict[word]["d_neither"] = not (verdict[word]["a"] or verdict[word]["c_growth_beyond_refit"])
        res[word] = r
        for k, v in r.items():
            print("  ", word, "|", k, "|", v, flush=True)
        print("VERDICT", word, verdict[word], flush=True)
    RD.save(f"v3_revised_{name}", dict(full=full, blind=blind, steps=steps, early=e, groups=looks, seed=seed, locked=locked, results=res, verdict=verdict, complete=True))
