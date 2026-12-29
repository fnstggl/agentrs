"""Packet V8 (results/swm3/v3cpu/DESIGN_FORK.md)
  fork.py practice OUT DIR SALT KEY EACH          an open packet with all keys from the lives in DIR (founder.py), operations POPULATION_<SALT>.json
  fork.py own PUBLIC REPLIES OUT.npz [GROUP ...]  my ordinary arms, from what is open and the replies
  fork.py replay PUBLIC REPLIES SUBMISSION OUT.npz [GROUP ...]   somebody else's changes carried out by this judge
  fork.py replay PUBLIC REPLIES open=FILE,open=FILE,knowing=FILE,... OUT.npz [GROUP ...]   the same with decisions and tables of two banks crossed; fork.py crossing PUBLIC PRIVATE OUT.npz ... reads it
  fork.py judge PUBLIC PRIVATE FILE.npz ...       losses of all arms in the files (parts of the groups or other arms), contrasts of mine"""
import glob
import itertools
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
    np.savez_compressed(out, **FK.compact(pub), **host, **{f"key_{q}": v for q, v in prv.items()})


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


class Reading:
    """One source and one recipient's rows: what a change decided by anybody is worth when it is carried out with these tables. Units under a change come from all 32 rows; the donor's reading is frozen before any decision"""

    def __init__(self, s, O, y):
        self.s, self.O, self.y, self.every, self.ask = s, O, y, np.arange(s.n), np.arange(s.n, len(s.U))
        self.units, self.at, self.laws = {}, {}, {}

    def draws(self, j):
        if j not in self.units:
            self.units[j] = UB.posterior(self.O.views[j], self.s.law, self.s.U[self.every], self.y, self.s.n, self.O.uses[j], draws=64)[0]
        return self.units[j]

    def read(self, j):
        """The donor's law under change j, units from the common 32 rows"""
        if j not in self.laws:
            self.laws[j] = UB.averaged(self.O.views[j], self.s.law, self.s.U[self.ask], self.draws(j), self.O.uses[j], most=24)
        return self.laws[j]

    def early(self, edit, rows):
        """The same change carried out with nothing but the labels bought so far: units under it and a fresh learner from ``rows`` alone (R000071/F119)"""
        j, rows = self.s.edits.index(tuple(edit)), [int(r) for r in rows]
        if (j, *rows) not in self.at:
            s = UB.posterior(self.O.views[j], self.s.law, self.s.U[rows], self.y[rows], self.s.n, self.O.uses[j], draws=64)[0]
            self.at[j, *rows] = self.s.fresh(edit, s, self.O.uses[j], rows, self.y[rows], self.ask)
        return self.at[j, *rows]

    def played(self, edit):
        """A frozen change -> forecasts of the law it leaves, and of a fresh learner on the own 32 rows"""
        j = self.s.edits.index(tuple(edit))
        if j not in self.at:
            self.at[j] = (self.read(j), self.s.fresh(edit, self.draws(j), self.O.uses[j], self.every, self.y, self.ask))
        return self.at[j]


def knowing(s):
    """The prior of somebody who knows how such problems are made (R000070/F118): nine tenths on the word of the donor's other quantity and on pairs without a column of the donor, one tenth as before"""
    p, used = s.prior.copy(), set(sum(s.B, ()))
    if s.T is not None and s.q[0] // 2 != s.q[1] // 2:
        copy_ = np.array([e[0] == "word" and e[2] == s.q[1 - e[1]] // 2 for e in s.edits])
        word = np.array([e[0] == "word" for e in s.edits])
        if copy_.any():
            p[word] = p[word].sum() * (.1 / word.sum() + .9 * copy_[word] / copy_.sum())
    pair = np.array([e[0] == "pair" for e in s.edits])
    free = np.array([e[0] == "pair" and not used & set(e[2:]) for e in s.edits])
    if free.any():
        p[pair] = p[pair].sum() * (.1 / pair.sum() + .9 * free[pair] / free.sum())
    return p


def arms(pub, host, g, told=None, banks=FK.BANKS, public=96):
    """Every ordinary arm for the three recipients of group g -> [{name: probabilities [256, k]}] x 3, facts.
      open, all 24        the list of all changes, all replies: the mixture; "crossed": the next recipient's replies weigh the changes, own ones the units
      open, KIND          eight bought replies in two lots of four, the second after the first (F114); "second lot crossed": bought after the next recipient's first replies
      knowing, KIND       the same with the prior of somebody who knows how the problems are made (F118)
        ... its 16        the mixture after the own 16 labels
        ... shares, ...   the shares of all changes are frozen instead of one change
        ... law and 32    the likeliest change is frozen; the law it leaves, units from the common 32 rows
        ... own 16, own 32   the same change carried out twice: a fresh learner, and the units under it, on the own 16 rows alone and on the common 32
      A decides, B plays  change chosen with the words of bank A after the first eight offers (own replies, or the next recipient's: "crossed"), carried out with the tables of bank B (F116)
      menu                the two bindings of the menu, all replies: "likelier", "crossed"; "keep", "rebind" without looking at a reply
      restart             own 32 rows, raw inputs"""
    N, y, fy = 3, host["replies"][g].astype(int), pub["first_y"][g].astype(int)
    label = [np.r_[fy, y[i]] for i in range(N)]
    S = {b: Source(pub, g, pub["bank"][g, FK.BANKS.index(b)]) for b in banks}
    S["no words"] = Source(pub, g)
    if told is not None:
        S["true operations"] = Source(pub, g, np.stack([f(*GRID) for f in told]).astype(np.float32))
    out, facts, decided, plays = tuple({} for _ in range(N)), tuple({} for _ in range(N)), {}, {}
    for name, s in S.items():
        n, first = s.n, list(range(FK.FIRST))
        ask, every = np.arange(n, len(s.U)), list(range(n))
        some = ask[np.random.default_rng(0).permutation(len(ask))[:public]]                  # the questions' inputs are public
        O = BU.Open(s.views(s.edits), s.prior, s.law, s.U, n, s.uses, s.d)
        say = lambda top, w: [[*s.edits[j], round(float(a), 4)] for j, a in sorted(zip(top, w), key=lambda v: -v[1])[:5]]
        whole = [O.told(every, label[i]).settle() for i in range(N)]
        put = lambda i, a, p: out[i].__setitem__(f"{name}: {a}", p)
        play = plays[name] = [Reading(s, O, label[i]) for i in range(N)]
        for i in range(N):
            play[i].units.update({int(j): v for j, v in zip(whole[i][0], whole[i][2])})

        def frozen(i, a, R, rows=None):
            e = s.edits[int(R[0][int(R[1].argmax())])]
            law, fresh = play[i].played(e)
            top = [(int(j), w) for j, w in zip(*R[:2]) if w > .01]
            put(i, f"{a}: shares, law and 32", sum(w * play[i].read(j) for j, w in top) / sum(w for _, w in top))
            put(i, f"{a}: law and 32", law), put(i, f"{a}: own 32", fresh)
            if rows is not None:
                put(i, f"{a}: own 16", play[i].early(e, rows))
            return e
        # the menu
        other = next(b for b in host["menu"][g].tolist() if tuple(map(tuple, b)) != s.B)
        m = next(q for q in (0, 1) if tuple(other[q]) != s.B[q])
        pair = [KEEP, ("pair", m, *other[m])] + ([("pair", m, *other[m][::-1])] if s.T is not None else [])                 # a word may read the new pair in either order
        M = BU.Open(s.views(pair), np.r_[.5, np.full(len(pair) - 1, .5 / (len(pair) - 1))], s.law, s.U, n, [set(sum(s.B, ())) | set(e[2:] if e[0] == "pair" else ()) for e in pair], s.d)
        menu = [M.told(every, label[i]).settle() for i in range(N)]
        moved = lambda W: float(sum(a for j, a in zip(*W[:2]) if j))
        for i in range(N):
            o, f = (i + 1) % N, facts[i].setdefault(name, dict(s.facts))
            O.told(every, label[i])
            put(i, "open, all 24: mixture", O.forecast(ask, whole[i])), frozen(i, "open, all 24", whole[i])
            f["open, all 24"] = dict(edits=say(*whole[i][:2]))
            top = [(int(j), a) for j, a in zip(*whole[o][:2]) if a > .01]
            put(i, "open, all 24, crossed: mixture", sum(a * play[i].played(s.edits[j])[0] for j, a in top) / sum(a for _, a in top))
            w = np.array([dict(zip(menu[i][0].tolist(), menu[i][1])).get(j, 0.) for j in range(len(pair))])
            P = [play[i].played(e)[0] for e in pair]
            new = sum(a * p for a, p in zip(w[1:] / w[1:].sum() if w[1:].sum() > 0 else np.full(len(pair) - 1, 1 / (len(pair) - 1)), P[1:]))
            for a, p in (("keep", P[0]), ("rebind", new), ("likelier", new if moved(menu[i]) > .5 else P[0]), ("crossed", new if moved(menu[o]) > .5 else P[0])):
                put(i, f"menu: {a}", p)
            f["menu"] = round(moved(menu[i]), 4)
        for who, L, kinds in (("open", O, BU.KINDS + ("worth, second lot crossed",)), ("knowing", O.other(knowing(s)), ("chance", "worth"))):
            L.told(first, fy)                                                                # the first lot is the same for all three: nothing has told them apart
            lot = {q: BU.pick(L, q, range(FK.FIRST, n), some) for q in BU.KINDS if q in kinds}
            for i, q in itertools.product(range(N), kinds):
                a, o = q.split(",")[0], (i + 1) % N
                rows = first + lot[a]
                heard = label[o] if "crossed" in q else label[i]
                rows = rows + BU.pick(L.told(rows, heard[rows]), a, [r for r in range(FK.FIRST, n) if r not in lot[a]], some)
                R = L.told(rows, label[i][rows]).settle()
                put(i, f"{who}, {q}: its 16", L.forecast(ask, R))
                e = frozen(i, f"{who}, {q}", R, rows)
                facts[i][name][f"{who}, {q}"] = dict(edits=say(*R[:2]), change=list(e), lots=[int(r) - FK.FIRST for r in rows[FK.FIRST:]])
                if q == "chance" and who == "open":
                    decided[name, i, "own"] = e
                    R = L.told(rows, label[o][rows]).settle()
                    decided[name, i, "crossed"] = s.edits[int(R[0][int(R[1].argmax())])]
    for a, b in itertools.product(("new", "replay"), repeat=2):
        for i, q in itertools.product(range(N), ("own", "crossed")):
            if (a, i, q) in decided and b in plays:
                e = decided[a, i, q]
                e = KEEP if e not in plays[b][i].s.edits else e                              # another bank's change that is the present state of this one
                law, fresh = plays[b][i].played(e)
                for end, v in (("law and 32", law), ("own 32", fresh), ("own 16", plays[b][i].early(e, range(2 * FK.FIRST)))):          # chance rows: the first eight offers
                    out[i][f"{a} decides, {b} plays, {q} replies: {end}"] = v
    U, n = s.U, s.n
    for i in range(N):
        out[i]["restart"] = SH.readout(U[:n, :-1], label[i], int(pub["k"][g]), U[n:, :-1])
    return out, facts


KIND = ("keep", "pair", "word")


def submitted(file, G):
    """What an investigator hands over: ``change`` [groups, recipients, 4] = (0 keep, 1 pair, 2 word; quantity; a; b), ``lots`` [groups, recipients, 2, 4] = offers by number 0 to 23, ``bank`` whose tables carry it out; the same with
    ``_crossed`` for decisions from the next recipient's replies. Nothing is judged without them (R000073/F121)"""
    z = np.load(file)
    out = {}
    for tail in ("", "_crossed"):
        if not tail or f"change{tail}" in z.files:
            for q, shape in (("change", (G, 3, 4)), ("lots", (G, 3, 2, 4))):
                if q + tail not in z.files or z[q + tail].shape != shape:
                    raise RV.Refused(f"{q}{tail} is missing or has another shape")
            c, l = z["change" + tail].astype(int), z["lots" + tail].astype(int).reshape(G, 3, 8)
            if l.min() < 0 or l.max() >= FK.PAID or any(len(set(v)) != 8 for v in l.reshape(-1, 8).tolist()):
                raise RV.Refused("eight different offers are bought")
            out[tail] = c, l
    if "bank" not in z.files or str(z["bank"]) not in FK.BANKS:
        raise RV.Refused("which bank carries the change out?")
    return str(z["bank"]), out


def seat(pub, host, g, bank):
    """One bank ready to carry changes out for the three recipients: the donor read with it, frozen; true labels"""
    y, fy = host["replies"][g].astype(int), pub["first_y"][g].astype(int)
    s = Source(pub, g, pub["bank"][g, FK.BANKS.index(bank)])
    O = BU.Open(s.views(s.edits[:1]), [1.], s.law, s.U, s.n, s.uses[:1], s.d)
    O.views, O.uses = s.views(s.edits), [sorted(u) for u in s.uses]
    return s, [Reading(s, O, np.r_[fy, y[i]]) for i in range(3)]


def meant(s, c):
    """Four numbers -> a change as this reading of the donor names it"""
    e = KEEP if c[0] == 0 else (KIND[c[0]], *map(int, c[1:]))
    e = KEEP if e not in s.edits and e[0] == "word" and 2 * e[2] + e[3] == s.q[e[1]] else e
    if e not in s.edits:
        raise RV.Refused(f"no such change: {e}")
    return e


def carried(r, e, offers):
    """-> the change on the own 16 rows, on the common 32, and the donor's law under it"""
    law, fresh = r.played(e)
    return ("own 16", r.early(e, list(range(FK.FIRST)) + [FK.FIRST + int(j) for j in offers])), ("own 32", fresh), ("law and 32", law)


def replayed(pub, host, g, bank, what):
    """The submitted changes carried out by this judge: own units and fresh learners on the bought 16 and on the common 32 rows, true labels everywhere -> [{name: probabilities}] x 3"""
    s, R = seat(pub, host, g, bank)
    out = tuple({} for _ in range(3))
    for tail, (change, lots) in what.items():
        for i in range(3):
            for end, v in carried(R[i], meant(s, change[g, i]), lots[g, i]):
                out[i][f"submitted{tail.replace('_', ', ')}: {end}"] = v
    return out, tuple({} for _ in range(3))


def firsts(file, G):
    """Changes decided on the first eight offers, own and crossed replies (R000075/F123) -> {"own": [groups, 3, 4], "crossed": ...}"""
    z, out = np.load(file), {}
    for q, name in (("own", "change_first_eight"), ("crossed", "change_first_eight_crossed")):
        if name not in z.files or z[name].shape != (G, 3, 4):
            raise RV.Refused(f"{name} is missing or has another shape")
        out[q] = z[name].astype(int)
    return out


def crossing(pub, host, g, files):
    """``files``: {(prior, bank): (submitted changes, first-eight changes)}. In every bank as the fixed executor: the live change and keep on its own purchases; the changes decided with either bank on offers 0 to 7, own and crossed
    replies, and keep on the same rows (R000075/F123)"""
    out, eight, facts = tuple({} for _ in range(3)), range(8), tuple({} for _ in range(3))
    for b in sorted({b for _, b in files}):
        s, R = seat(pub, host, g, b)
        for i, r in enumerate(R):
            facts[i][b] = s.facts
            put = lambda name, e, offers: out[i].update({f"{name}: {end}": v for end, v in carried(r, e, offers)})
            put(f"first eight, {b} plays, keep", KEEP, eight)
            for (prior, a), (live, first) in files.items():
                if a == b:
                    for tail, (change, lots) in live.items():
                        put(f"{prior}, {b}{tail.replace('_', ', ')}", meant(s, change[g, i]), lots[g, i])
                    put(f"{prior}, {b}, keep on its rows", KEEP, live[""][1][g, i])
                for q, change in first.items():
                    put(f"first eight, {prior}: {a} decides, {b} plays, {q}", meant(s, change[g, i]), eight)
    return out, facts


def restored(pub, host, g, bank, what, stored=None):
    """Real decisions of one group played, exchanged for the next recipient's and put back (R000077/F123) -> per recipient and end: largest difference of the probabilities after putting back, the mean difference while
    exchanged, whether the exchange changed the decision at all; ``stored``: {name: [3, questions, 4] log probabilities} of an earlier run"""
    c, l = what[""]
    turn = lambda v: np.concatenate([v[:g], np.roll(v[g:g + 1], -1, 1), v[g + 1:]])
    a, b, z = (replayed(pub, host, g, bank, {"": q})[0] for q in ((c, l), (turn(c), turn(l)), (c, l)))
    out = []
    for i in range(3):
        same = [bool((c[g, i] == c[g, (i + 1) % 3]).all()), bool((np.sort(l[g, i]) == np.sort(l[g, (i + 1) % 3])).all())]
        out.append({"group": g, "recipient": i, "same change": same[0], "same lots": same[1], **{end: [float(np.abs(z[i][q] - a[i][q]).max()), float(np.abs(b[i][q] - a[i][q]).mean())] for q in a[i] for end in (q.split(": ")[1],)}})
    return out


def own(public, replies, out, *groups, submission=None):
    """``submission``: one file, or several "PRIOR=FILE" joined by commas for the crossing of decisions and tables"""
    pub, host = FK.opened(dict(np.load(public))), dict(np.load(replies))
    G, many = len(pub["k"]), {}
    if submission and "=" in submission:
        for q in submission.split(","):
            prior, f = q.split("=")
            bank, what = submitted(f, G)
            many[prior, bank] = what, firsts(f, G)
    given = submitted(submission, G) if submission and not many else None
    at, names, P, F = [int(g) for g in groups] or list(range(len(pub["k"]))), None, None, []
    for j, g in enumerate(at):
        three, facts = crossing(pub, host, g, many) if many else replayed(pub, host, g, *given) if given else arms(pub, host, g)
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


def crossed_read(pub, prv, names, logp):
    """R000075/F123: is it the decision or the tables that experience improves? Changed recipients apart from stable ones; intervals over histories"""
    L, h = FK.judge(pub, prv, logp)[..., 2], pub["history"]
    at, H = {a: L[i] for i, a in enumerate(names)}, sorted(set(h.tolist()))
    unit = lambda d: {q: RV.interval([float(v[h == i].mean()) for i in H]) for q, v in (("changed", d[:, 1:].mean(1)), ("rebound", d[:, 1]), ("swapped", d[:, 2]), ("stable", d[:, 0]))}
    out = {"histories": len(H), "loss (stable, rebound, swapped)": {a: [round(float(v[:, j].mean()), 4) for j in range(3)] for a, v in at.items()}}
    for prior in sorted({a.split(":")[0].split(", ")[1] for a in names if a.startswith("first eight, ") and "decides" in a}):
        for end in ("own 16", "own 32", "law and 32"):
            c = lambda a, b, q: at[f"first eight, {prior}: {a} decides, {b} plays, {q}: {end}"]
            keep = lambda b: at[f"first eight, {b} plays, keep: {end}"]
            two = ("new", "replay")
            out[f"{prior}, first eight, {end}"] = {
                "decision: new over replay, tables fixed": unit(sum(c("replay", b, "own") - c("new", b, "own") for b in two) / 2),
                **{f"decision: new over replay, {b} plays": unit(c("replay", b, "own") - c("new", b, "own")) for b in two},
                "the same beyond crossed replies": unit(sum(c("replay", b, "own") - c("new", b, "own") - c("replay", b, "crossed") + c("new", b, "crossed") for b in two) / 2),
                "tables: new over replay, decision fixed": unit(sum(c(a, "replay", "own") - c(a, "new", "own") for a in two) / 2),
                "tables: new over replay, keep": unit(keep("replay") - keep("new")),
                "change over keep, new decides and plays": unit(keep("new") - c("new", "new", "own")),
                "change over keep, replay decides and plays": unit(keep("replay") - c("replay", "replay", "own")),
                "own over crossed replies, new decides and plays": unit(c("new", "new", "crossed") - c("new", "new", "own"))}
            live = {f"{b}: over keep on its rows": unit(at[f"{prior}, {b}, keep on its rows: {end}"] - at[f"{prior}, {b}: {end}"]) for b in two}
            live |= {f"{b}: over crossed replies": unit(at[f"{prior}, {b}, crossed: {end}"] - at[f"{prior}, {b}: {end}"]) for b in two if f"{prior}, {b}, crossed: {end}" in at}
            live["new over replay"] = unit(at[f"{prior}, replay: {end}"] - at[f"{prior}, new: {end}"])
            live["what the change adds to it"] = unit((at[f"{prior}, new, keep on its rows: {end}"] - at[f"{prior}, new: {end}"]) - (at[f"{prior}, replay, keep on its rows: {end}"] - at[f"{prior}, replay: {end}"]))
            out[f"{prior}, live, {end}"] = live
    return out


def right(edit, prv, g, i, bank=None):
    """Is this the change that was made? A word counts if a function of it explains more than half of the operation in force (``like``)"""
    kind, m = FK.KINDS[int(prv["kind"][g, i])], int(prv["node"][g])
    if kind == "stable":
        return edit[0] == "keep"
    if kind == "rebound":
        return edit[0] == "pair" and edit[1] == m and set(edit[2:4]) == set(prv["other"][g][m].tolist())
    return edit[0] == "word" and edit[1] == m and (bank is None or prv["like"][g, bank, edit[2], 2] > .5)


def contrasts(pub, prv, names, logp, F):
    L, h = FK.judge(pub, prv, logp)[..., 2], pub["history"]                                  # all questions: [arms, groups, kinds]
    H, at, copied = sorted(set(h.tolist())), {a: L[i] for i, a in enumerate(names)}, prv["copied"].astype(bool)
    pick = {"all": lambda d: d.mean(1), **{q: (lambda d, i=i: d[:, i]) for i, q in enumerate(FK.KINDS)}, "swapped, donor's other operation": lambda d: np.where(copied, d[:, 2], np.nan), "swapped, a stranger's": lambda d: np.where(copied, np.nan, d[:, 2])}

    def unit(d):
        out = {}
        for q, f in pick.items():
            v = f(d)
            by = [np.nanmean(v[h == i]) for i in H if not np.isnan(v[h == i]).all()]
            out[q] = RV.interval(by) if len(by) > 1 else None
        return out
    over = lambda a, b: unit(at[b] - at[a])
    out = {"histories": len(H), "groups": len(h), "groups with a stranger's operation": int((~copied).sum()),
           "loss of all questions (stable, rebound, swapped, all)": {a: [round(float(v[:, j].mean()), 4) for j in range(3)] + [round(float(v.mean()), 4)] for a, v in at.items()}}
    ends = ("its 16", "own 16", "own 32", "law and 32", "shares, law and 32")
    for s in sorted({a.split(":")[0] for a in names if ": open, all 24" in a}):
        q, m = {}, lambda a: f"{s}: {a}"
        out[s] = q
        q["replies: open over crossed"], q["open over keep"], q["open over restart"] = over(m("open, all 24: mixture"), m("open, all 24, crossed: mixture")), over(m("open, all 24: mixture"), m("menu: keep")), over(m("open, all 24: mixture"), "restart")
        q["menu: likelier over keep"], q["menu: likelier over crossed"] = over(m("menu: likelier"), m("menu: keep")), over(m("menu: likelier"), m("menu: crossed"))
        for end in ends:
            for a in ("chance", "disagree", "worth, second lot crossed"):
                q[f"asking, {end}: worth over {a}"] = over(m(f"open, worth: {end}"), m(f"open, {a}: {end}"))
            q[f"knowing how problems are made, {end}: over open"] = over(m(f"knowing, worth: {end}"), m(f"open, worth: {end}"))
        q["what the other 16 labels are worth"] = over(m("open, all 24: law and 32"), m("open, worth: law and 32"))
        if F and s in FK.BANKS + ("no words",):
            bank = FK.BANKS.index(s) if s in FK.BANKS else None
            q["share of belief on the right change (stable, rebound, swapped)"] = {a: [round(float(np.mean([sum(e[4] for e in f[s][a]["edits"] if right(e, prv, g, i, bank)) for (g, i), f in F.items() if s in f and prv["kind"][g, i] == j])), 3) for j in range(3)]
                                                                                 for a in ("open, all 24", "open, chance", "open, disagree", "open, worth", "knowing, chance", "knowing, worth")}
    for a in ("open, all 24: mixture", "open, all 24: own 32", "open, worth: its 16", "open, chance: its 16", "menu: likelier"):
        out[f"new words, {a}"] = {f"over {b}": over(f"new: {a}", f"{b}: {a}") for b in ("four", "replay", "foreign", "no words") if f"{b}: {a}" in at and f"new: {a}" in at}
    if "submitted: own 32" in at:                                                            # R000073/F121: only what was carried out here counts for a change
        for end in ("own 16", "own 32"):
            q = out[f"submitted change, {end}"] = {f"over {b}": over(f"submitted: {end}", f"new: {b}: {end}") for b in ("open, worth", "knowing, worth", "open, chance") if f"new: {b}: {end}" in at}
            q["over restart"] = over(f"submitted: {end}", "restart") if "restart" in at else None
            if "submitted, crossed: own 32" in at:
                q["over the change decided from the next recipient's replies"] = over(f"submitted: {end}", f"submitted, crossed: {end}")
    c = lambda a, b, q, end: at[f"{a} decides, {b} plays, {q} replies: {end}"]
    if "new decides, new plays, own replies: own 32" in at:
        for end in ("own 16", "own 32", "law and 32"):                                       # R000068/F116: the decision and the tables that carry it out, apart
            out[f"decision and execution apart, {end}"] = {
                "cells (decides, plays)": {f"{a}, {b}, {q}": round(float(c(a, b, q, end).mean()), 4) for a, b, q in itertools.product(("new", "replay"), ("new", "replay"), ("own", "crossed"))},
                "decision: new over replay, tables fixed (mean of both)": unit(sum(c("replay", b, "own", end) - c("new", b, "own", end) for b in ("new", "replay")) / 2),
                "the same beyond crossed replies": unit(sum(c("replay", b, "own", end) - c("new", b, "own", end) - c("replay", b, "crossed", end) + c("new", b, "crossed", end) for b in ("new", "replay")) / 2),
                "execution: new over replay, decision fixed (mean of both)": unit(sum(c(a, "replay", "own", end) - c(a, "new", "own", end) for a in ("new", "replay")) / 2),
                "own over crossed replies, new decides and plays": unit(c("new", "new", "crossed", end) - c("new", "new", "own", end))}
    return out


if __name__ == "__main__":
    receipt, a = pins.preflight(), sys.argv[1:]
    if a[0] == "practice":
        practice(*a[1:])
    elif a[0] == "own":
        own(*a[1:])
    elif a[0] == "crossing":
        pub, prv = FK.opened(dict(np.load(a[1]))), dict(np.load(a[2]))
        prv = {q[4:]: v for q, v in prv.items() if q.startswith("key_")} or prv
        print(json.dumps({"read_with": receipt, **crossed_read(pub, prv, *together(a[3:], len(pub["k"]))[:2])}, indent=1).replace("\n    ", " "))
    elif a[0] == "restore":
        pub, host = FK.opened(dict(np.load(a[1]))), dict(np.load(a[2]))
        bank, what = submitted(a[3], len(pub["k"]))
        with open(a[4], "a") as f:
            for g in map(int, a[5:]):
                for q in restored(pub, host, g, bank, what):
                    f.write(json.dumps({"bank": bank, **q}) + "\n")
                f.flush()
    elif a[0] == "replay":
        own(a[1], a[2], a[4], *a[5:], submission=a[3])
    else:
        pub, prv = FK.opened(dict(np.load(a[1]))), dict(np.load(a[2]))
        prv = {q[4:]: v for q, v in prv.items() if q.startswith("key_")} or prv
        print(json.dumps({"read_with": receipt, **contrasts(pub, prv, *together(a[3:], len(pub["k"])))}, indent=1).replace("\n    ", " "))
