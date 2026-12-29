"""Packet V8 (results/swm3/v3cpu/DESIGN_FORK.md)
  fork.py practice OUT DIR SALT KEY EACH          an open packet with all keys from the lives in DIR (founder.py), operations POPULATION_<SALT>.json
  fork.py own PUBLIC REPLIES OUT.npz [GROUP ...]  my ordinary arms, from what is open and the replies
  fork.py judge PUBLIC PRIVATE FILE.npz ...       losses of all arms in the files (parts of the groups or other arms), contrasts of mine"""
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import bank as BK, buyer as BU, fork as FK, pins, recognise as RC, revise as RV, ripen as RI, roles as RO, sharpen as SH, swap, unitbelief as UB   # noqa: E402

GRID = np.meshgrid(RO.GRID, RO.GRID, indexing="ij")


def histories(d):
    """Lives of founder.py -> words[history][state][name], how often each was used"""
    words, use = [], []
    for s in range(len(glob.glob(os.path.join(d, "life.*.json")))):
        z, L = np.load(os.path.join(d, f"words.{s}.npz")), json.load(open(os.path.join(d, f"life.{s}.json")))
        words.append({a: {q.split("|")[1]: z[q] for q in z.files if q.startswith(a + "|")} for a in FK.STATE.values()})
        use.append({a: {m: len(v) for m, v in L["kin"][a].items()} for a in FK.STATE.values()})
    return words, use


def practice(out, d, salt, key, each):
    import founder as FO
    words, use = histories(d)
    F = [FO.operations(salt, s) for s in range(len(words))]
    pub, host, prv = FK.pack(key, int(each), E.HELD_FAM, F, words, use)
    pub["bank"] = pub["bank"].astype(np.float16).astype(np.float32)
    np.savez_compressed(out, **BK.compact(pub, 0), **host, **{f"key_{q}": v for q, v in prv.items()})


def _values(tables, X, cols):
    """[places x 2 orders, rows]: every word of a bank on a pair of columns, both ways round, in units of its own"""
    out = []
    for t in tables:
        m, s = BK.units(t)
        for a, b in (cols, cols[::-1]):
            out.append(np.clip((swap.read(t, X[:, a], X[:, b]) - m) / s, -4, 4))
    return np.stack(out).astype(np.float32)


def _donor(tables, D, y, k, B, rows=384):
    """The donor's rows read with a bank under his own binding -> loss, (word and order for either quantity)"""
    t = torch.as_tensor(y[:rows].astype(int))
    V = [torch.as_tensor(_values(tables, D[:rows], p)) for p in B]
    top = [RI.losses(v[..., None], t, k).argsort()[:6].tolist() for v in V]
    P = [(i, j) for i in top[0] for j in range(len(V[1]))] + [(i, j) for j in top[1] for i in range(len(V[0])) if i not in top[0]]
    l = RI.losses(torch.stack([torch.stack([V[0][i], V[1][j]], -1) for i, j in P]), t, k)
    return float(l.min()), P[int(l.argmin())]


KEEP = ("keep", 0, 0, 0)


class Source:
    """One reading of a donor and everything that may have changed beyond the border: keep; ("pair", quantity, column, column): the same word on another pair; ("word", quantity, place, order): another word on the same pair (only a bank can name that)"""

    def __init__(self, pub, g, tables=None):
        self.k, self.d = int(pub["k"][g]), int(pub["d"][g])
        yd, self.B, d = pub["donor_y"][g].astype(int), tuple(map(tuple, pub["binding"][g].tolist())), self.d
        D = UB.seen(pub["donor_X"][g][:, :d].astype(float), FK.DONOR)
        X = np.r_[pub["first"][g], pub["lots"][g], pub["asked"][g]][:, :d].astype(float)
        self.n = FK.FIRST + FK.PAID
        self.U = np.c_[UB.seen(X, self.n), np.r_[np.zeros(FK.FIRST), np.ones(FK.PAID), pub["away"][g]]]                     # the last column says on which side of the border a row lies
        self.T, self.facts = tables, {}
        if tables is not None:
            self.units = [BK.units(t) for t in tables]
            l, self.q = _donor(tables, D, yd, self.k, self.B)
            self.facts = dict(words=[int(v) for v in self.q], loss=round(l, 4))
        self.law = UB.Law(self.see(KEEP, np.c_[D, np.zeros(len(D))]), yd, self.k)
        pairs = [("pair", m, a, b) for m in (0, 1) for a in range(d) for b in range(d) if a != b and (a, b) != self.B[m]]
        words = [] if tables is None else [("word", m, j, o) for m in (0, 1) for j in range(len(tables)) for o in (0, 1) if 2 * j + o != self.q[m]]
        self.edits = [KEEP] + pairs + words
        self.prior = np.r_[1., np.full(len(pairs), 1 / len(pairs)), np.full(len(words), 1 / max(len(words), 1))]
        self.prior /= self.prior.sum()
        self.uses = [set(sum(self.B, ())) | (set(e[2:]) if e[0] == "pair" else set()) for e in self.edits]

    def quantity(self, Z, m, pair, word=None):
        if self.T is None:
            return Z[:, list(pair)]
        j, o = divmod(self.q[m] if word is None else word, 2)
        a, b = pair[::-1] if o else pair
        return (np.clip((swap.read(self.T[j], Z[:, a], Z[:, b]) - self.units[j][0]) / self.units[j][1], -4, 4)).astype(np.float32)[:, None]

    def see(self, edit, Z):
        q = [self.quantity(Z, m, p) for m, p in enumerate(self.B)]
        if edit[0] != "keep":
            m = edit[1]
            new = self.quantity(Z, m, edit[2:]) if edit[0] == "pair" else self.quantity(Z, m, self.B[m], 2 * edit[2] + edit[3])
            q[m] = np.where(Z[:, -1:] > .5, new, q[m])
        return np.concatenate(q, 1)

    def views(self, edits):
        return [lambda Z, e=e: self.see(e, Z) for e in edits]

    def fresh(self, edit, s, uses, rows, y, ask):
        """An ordinary learner on own rows only, inputs under this edit and in the units the belief holds on average"""
        m, Z, c = s.mean(0), self.U.copy(), sorted(uses)
        Z[:, c] = (Z[:, c] - m[:, 0]) * np.exp(-m[:, 1])
        V = self.see(edit, Z)
        return SH.readout(V[rows], y, self.k, V[ask])


def arms(pub, host, g, told=None, banks=FK.BANKS, public=96):
    """Every ordinary arm for the three recipients of group g -> [{name: probabilities [256, k]}] x 3, facts.
      open, all 24     the list of all changes, all replies: the mixture; "crossed": the next recipient's replies weigh the changes, own ones the units; "own 32": the likeliest change, then a fresh learner on own rows
      open, KIND       eight bought replies in two lots of four, the second after the first (F114): "its 16", and after the likeliest change is frozen "law and 32", "own 32"
      menu             the two bindings of the menu, all replies: "likelier", "crossed"; "keep", "rebind" without looking at a reply
      restart          own 32 rows, raw inputs"""
    N, y, fy = 3, host["replies"][g].astype(int), pub["first_y"][g].astype(int)
    label = [np.r_[fy, y[i]] for i in range(N)]
    S = {b: Source(pub, g, pub["bank"][g, FK.BANKS.index(b)]) for b in banks}
    S["no words"] = Source(pub, g)
    if told is not None:
        S["true operations"] = Source(pub, g, np.stack([f(*GRID) for f in told]).astype(np.float32))
    out, facts = tuple({} for _ in range(N)), tuple({} for _ in range(N))
    for name, s in S.items():
        n, first = s.n, list(range(FK.FIRST))
        ask, every = np.arange(n, len(s.U)), list(range(n))
        some = ask[np.random.default_rng(0).permutation(len(ask))[:public]]                  # the questions' inputs are public
        O = BU.Open(s.views(s.edits), s.prior, s.law, s.U, n, s.uses, s.d)
        say = lambda e, w, top: [[*s.edits[j], round(float(a), 4)] for j, a in sorted(zip(top, w), key=lambda v: -v[1])[:5]]
        whole = [O.told(every, label[i]).settle() for i in range(N)]
        # the menu
        other = next(b for b in host["menu"][g].tolist() if tuple(map(tuple, b)) != s.B)
        m = next(q for q in (0, 1) if tuple(other[q]) != s.B[q])
        pair = [KEEP, ("pair", m, *other[m])] + ([("pair", m, *other[m][::-1])] if s.T is not None else [])                 # a word may read the new pair in either order
        M = BU.Open(s.views(pair), np.r_[.5, np.full(len(pair) - 1, .5 / (len(pair) - 1))], s.law, s.U, n, [set(sum(s.B, ())) | set(e[2:] if e[0] == "pair" else ()) for e in pair], s.d)
        menu = [M.told(every, label[i]).settle() for i in range(N)]
        moves = lambda W: float(sum(a for j, a in zip(*W[:2]) if j))
        # the first lot is the same for all three: nothing has told them apart
        O.told(first, fy)
        lot = {q: BU.pick(O, q, range(FK.FIRST, n), some) for q in BU.KINDS}
        out_ = lambda i, a, p: out[i].__setitem__(f"{name}: {a}", p)
        for i in range(N):
            o, f = (i + 1) % N, facts[i].setdefault(name, dict(s.facts))
            O.told(every, label[i])
            out_(i, "open, all 24", O.forecast(ask, whole[i]))
            f["all 24"] = say(s, whole[i][1], whole[i][0])
            draws = {int(j): v for j, v in zip(whole[i][0], whole[i][2])}

            def under(j):
                """Units of recipient i under change j, all 32 rows"""
                if j not in draws:
                    draws[j] = UB.posterior(O.views[j], s.law, s.U[every], label[i], n, O.uses[j], draws=64)[0]
                return draws[j]
            law32 = lambda j: UB.averaged(O.views[j], s.law, s.U[ask], under(j), O.uses[j], most=24)
            fresh = {}

            def own32(j):
                if j not in fresh:
                    fresh[j] = s.fresh(s.edits[j], under(j), O.uses[j], every, label[i], ask)
                return fresh[j]
            best = int(whole[i][0][int(whole[i][1].argmax())])
            out_(i, "open, all 24: law and 32", law32(best)), out_(i, "open, all 24: own 32", own32(best))
            top, w, _ = whole[o]
            out_(i, "open, all 24, crossed", sum(a * law32(int(j)) for j, a in zip(top, w) if a > .01) / sum(a for a in w if a > .01))
            for q in BU.KINDS + ("worth, second lot crossed",):
                a = q.split(",")[0]
                heard, rest = label[o] if "crossed" in q else label[i], [r for r in range(FK.FIRST, n) if r not in lot[a]]
                rows = first + lot[a]
                rows = rows + BU.pick(O.told(rows, heard[rows]), a, rest, some)
                R = O.told(rows, label[i][rows]).settle()
                out_(i, f"open, {q}: its 16", O.forecast(ask, R))
                j = int(R[0][int(R[1].argmax())])
                out_(i, f"open, {q}: law and 32", law32(j)), out_(i, f"open, {q}: own 32", own32(j))
                f[q] = dict(rows=[int(r) for r in rows[FK.FIRST:]], edits=say(s, R[1], R[0]))
            # the menu
            M.told(every, label[i])
            P = {j: UB.averaged(M.views[j], s.law, s.U[ask], v, M.uses[j], most=24) for j, v in zip(menu[i][0].tolist(), menu[i][2])}
            new = [j for j in menu[i][0].tolist() if j]
            v = np.array([dict(zip(menu[i][0].tolist(), menu[i][1]))[j] for j in new])
            moved = sum(a * P[j] for a, j in zip(v / v.sum() if v.sum() > 0 else np.full(len(new), 1 / len(new)), new))
            for a, p in (("keep", P[0]), ("rebind", moved), ("likelier", moved if moves(menu[i]) > .5 else P[0]), ("crossed", moved if moves(menu[o]) > .5 else P[0])):
                out_(i, f"menu: {a}", p)
            f["menu"] = round(moves(menu[i]), 4)
    U, n = s.U, s.n
    for i in range(N):
        out[i]["restart"] = SH.readout(U[:n, :-1], label[i], int(pub["k"][g]), U[n:, :-1])
    return out, facts


def own(public, replies, out, *groups):
    pub, host = BK.opened(dict(np.load(public))), dict(np.load(replies))
    at, names, P, F = [int(g) for g in groups] or list(range(len(pub["k"]))), None, None, []
    for j, g in enumerate(at):
        three, facts = arms(pub, host, g)
        for i, (a, f) in enumerate(zip(three, facts)):
            if names is None:
                names = list(a)
                P = np.zeros((len(names), len(at), 3, 2 * FK.HALF, 4), np.float32)
            for c, q in enumerate(names):
                P[c, j, i, :, :a[q].shape[1]] = a[q]
            F.append(dict(group=g, recipient=i, **f))
        print(g, flush=True)
    P = np.maximum(P, 1e-6)
    np.savez_compressed(out, arms=np.array(names), groups=np.array(at), logp=np.log(P / P.sum(-1, keepdims=True)).astype(np.float16), facts=json.dumps(F))


def together(files, G):
    """Files of parts of the groups, or of other arms -> names, log probabilities [arms, groups, 3, questions, 4], facts"""
    L, F = {}, {}
    for z in map(np.load, files):
        lp, at = z["logp"].astype(np.float32), z["groups"] if "groups" in z.files else np.arange(G)
        for a, v in zip(z["arms"].tolist(), lp):
            L.setdefault(a, np.full((G, *v.shape[1:]), np.nan, np.float32))[at] = v
        for f in json.loads(str(z["facts"])) if "facts" in z.files else ():
            F[f["group"], f["recipient"]] = f
    lp = np.stack(list(L.values()))
    if np.isnan(lp).any():
        raise RV.Refused("groups are missing")
    return list(L), lp - np.logaddexp.reduce(lp, -1, keepdims=True), F


def right(edit, pub, prv, g, i):
    """Is this the change that was made? A word counts by the operation it stands for in most of its uses: asked of the judge's names only for the true operations, so here only pairs and keep are judged by name"""
    kind, m = FK.KINDS[int(prv["kind"][g, i])], int(prv["node"][g])
    if kind == "stable":
        return edit[0] == "keep"
    if kind == "rebound":
        return edit[0] == "pair" and edit[1] == m and set(edit[2:4]) == set(prv["other"][g][m].tolist())
    return edit[0] == "word" and edit[1] == m


def contrasts(pub, prv, names, logp, F):
    L, h = FK.judge(pub, prv, logp), pub["history"]                                          # [arms, groups, kinds, sides]
    H, at = sorted(set(h.tolist())), {a: L[i] for i, a in enumerate(names)}
    kinds = [("all", None)] + [(q, i) for i, q in enumerate(FK.KINDS)]

    def over(a, b):
        d = (at[b] - at[a])[..., 2]
        return {q: RV.interval([(d[h == i].mean() if j is None else d[h == i][:, j].mean()) for i in H]) for q, j in kinds}
    out = {"histories": len(H), "groups": len(h), "loss of all questions (stable, rebound, swapped, all)": {a: [round(float(v[:, j, 2].mean()), 4) for j in range(3)] + [round(float(v[..., 2].mean()), 4)] for a, v in at.items()}}
    for s in sorted({a.split(":")[0] for a in names if ": open, all 24" in a}):
        q = out[s] = {}
        m = lambda a: f"{s}: {a}"
        q["replies: open over crossed"], q["open over keep"], q["open over restart"] = over(m("open, all 24"), m("open, all 24, crossed")), over(m("open, all 24"), m("menu: keep")), over(m("open, all 24"), "restart")
        q["menu: likelier over keep"], q["menu: likelier over crossed"] = over(m("menu: likelier"), m("menu: keep")), over(m("menu: likelier"), m("menu: crossed"))
        for end in ("its 16", "law and 32", "own 32"):
            for a in ("chance", "disagree", "worth, second lot crossed"):
                q[f"asking, {end}: worth over {a}"] = over(m(f"open, worth: {end}"), m(f"open, {a}: {end}"))
        q["what the other 16 labels are worth"] = over(m("open, all 24"), m("open, worth: its 16"))
        if F:
            q["share of belief on the right change (stable, rebound, any other word at the right place)"] = {
                a: [round(float(np.mean([sum(e[4] for e in (f[s][a] if a == "all 24" else f[s][a]["edits"]) if right(e, pub, prv, g, i)) for (g, i), f in F.items() if s in f and prv["kind"][g, i] == j])), 3) for j in range(3)] for a in ("all 24",) + BU.KINDS}
    for a in ("open, all 24", "open, all 24: own 32", "open, worth: its 16", "menu: likelier"):
        out[f"new words, {a}"] = {f"over {b}": over(f"new: {a}", f"{b}: {a}") for b in ("four", "replay", "foreign", "no words") if f"{b}: {a}" in at and f"new: {a}" in at}
    return out


if __name__ == "__main__":
    receipt, a = pins.preflight(), sys.argv[1:]
    if a[0] == "practice":
        practice(*a[1:])
    elif a[0] == "own":
        own(*a[1:])
    else:
        pub, prv = BK.opened(dict(np.load(a[1]))), dict(np.load(a[2]))
        prv = {q[4:]: v for q, v in prv.items() if q.startswith("key_")} or prv
        print(json.dumps({"read_with": receipt, **contrasts(pub, prv, *together(a[3:], len(pub["k"])))}, indent=1))
