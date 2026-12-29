"""One stream of origins made with several operations the learner has no word for, in random order and without a label. Which origins belong together has to come out of prediction (results/swm3/v3cpu/DESIGN_STREAM.md).

  given, within, told    as in cultures.py
  stream     words of a Memory: every origin leaves its own invention as a candidate, a candidate becomes a word when it predicts a later origin better than all that is known
  grouped    one Memory for every operation, the host sorts the origins (diagnostic)
  pooled     the rule of cultures.py on the unsorted stream
  recent     the last four inventions, unjudged
  long       like stream, but a word is searched for anew over all of its origins whenever they have doubled (V68, V70)
  swap       as many slots under the same names as in stream, filled from the partner stream, whose operations are the others"""
import math

import numpy as np
import torch

from ..investigation import sources as SO
from . import cultures as CU
from . import invent as IN
from . import lives as LI
from . import programs as PG
from . import space as SP

ARMS = ("given", "within", "stream", "grouped", "pooled", "recent", "swap", "told")
# For the confirmation only (FRESH_OPERATIONS.json, fixed on 2026-12-28 before any result with a richer space; never used in development). They get names in a job's own process, see campaigns.Stream
FRESH = {"ring": lambda a, b: np.abs(np.sqrt(a * a + b * b) - 1.2), "leader": lambda a, b: np.where(np.abs(a) > np.abs(b), np.sign(a), np.sign(b)), "damped": lambda a, b: a / (1 + b * b) + .5 * b,
         "stairs": lambda a, b: np.round(a) + .5 * np.round(b), "beat": lambda a, b: np.cos(2 * a * b), "corner": lambda a, b: np.maximum(a, 0) * np.maximum(b, 0) - np.maximum(-a, 0)}
FRESH_PAIRS = ((("ring", "leader"), ("damped", "stairs")), (("ring", "damped"), ("leader", "stairs")), (("ring", "stairs"), ("beat", "corner")), (("ring", "beat"), ("leader", "corner")),
               (("leader", "beat"), ("damped", "corner")), (("damped", "beat"), ("stairs", "corner")))                # every operation in four streams, never twice with the same other one
CONFIRM = ("given", "within", "stream", "long", "recent", "swap", "told")
PAIRS = ((("length", "angle"), ("wave", "nearer")), (("length", "nearer"), ("wave", "angle")))


class Memory:
    """Candidates and words, and what became of every one. ``log`` counts the stages: propose, promote, revise"""

    def __init__(self, space, most=12, look=4, again=False):
        """``again``: whenever the kin of a word have doubled (2, 4, 8 ...) it is searched for a second time with the evidence of all of the last ``look`` kin (space.refind); otherwise a revision only climbs from what the word is"""
        self.space, self.most, self.look, self.again = space, most, look, again
        self.words, self.kin, self.next, self.candidates, self.origins, self.log, self.count = {}, {}, {}, [], [], [], 0

    @staticmethod
    @torch.no_grad()
    def on(op, o):
        return float(IN.gains(op, o, IN.both(o.pairs)).max())

    @staticmethod
    def base(o):
        """The best of the operations people gave, on this origin, or knowing nothing (the frequencies of the classes): where labels say nothing every operation loses, and one that is all but constant loses least"""
        return max([0.0, *o.given.values()])

    def _again(self, op, kin):
        if self.again and len(kin) > 1 and len(kin) & (len(kin) - 1) == 0:
            return SP.refind(self.space, [self.origins[i] for i in kin[-self.look:]], op, seed=len(self.origins))[0]
        return SP.find(self.space, [self.origins[i] for i in kin[-self.look:]], start=op.z, steps=20, lr=0.03)[0]

    def live(self, library, here=None):
        """An origin has been lived through. ``here``: the operation invented there, if the library does not hold it itself"""
        o, j = IN.Origin(library), len(self.origins)
        o.given = {}
        for p, g in library.record.items():
            if PG.size(p) == 1 and len(PG.uses(p)) == 2 and p[0] in PG.BINARY:
                q = tuple(sorted(PG.uses(p)))
                o.given[q] = max(o.given.get(q, -1e9), sum(g))
        self.origins.append(o)
        base, on = self.base(o), {n: self.on(w, o) for n, w in self.words.items()}
        owner = max(on, key=on.get) if on else None
        if owner is not None and on[owner] - base <= math.log(len(on)) + 1:
            owner = None                                                                     # no word explains it
        if owner is not None:
            if owner in self.next:
                better = self.on(self.next[owner], o)
                self.log.append(dict(stage="revise", word=owner, origin=j, worth=round(better - on[owner], 1), kept=better > on[owner]))
                if better > on[owner]:
                    self.words[owner], on[owner] = self.next[owner], better
            self.kin[owner].append(j)
            self.next[owner] = self._again(self.words[owner], self.kin[owner])
        known = max(base, on[owner]) if owner is not None else base
        if self.candidates:
            w = [self.on(c["op"], o) - known for c in self.candidates]
            i = int(np.argmax(w))
            ok = w[i] > math.log(len(w)) + 1
            self.log.append(dict(stage="promote", origin=j, born=self.candidates[i]["born"], worth=round(w[i], 1), kept=ok))
            if ok:
                self._promote(i, j, owner)
        op = here if here is not None else library.words.get("here")
        if op is not None:
            worth = self.on(op, o) - max([base] + [self.on(v, o) for v in self.words.values()]) - 0.5 * float((op.z ** 2).sum()) - 0.5 * self.space.d
            self.log.append(dict(stage="propose", origin=j, worth=round(worth, 1), kept=worth > 0))
            if worth > 0:
                self.candidates = self.candidates[-self.most + 1:] + [dict(op=op, born=j)]

    def _promote(self, i, j, owner):
        self.count += 1
        n, c = f"new{self.count}", self.candidates.pop(i)
        if owner is not None:                                                                # the origin belongs to the one that explains it better
            self.kin[owner].remove(j)
            if self.kin[owner]:
                self.next[owner] = self._again(self.words[owner], self.kin[owner])
        self.words[n], kin, rest = c["op"], [c["born"], j], []
        for d in self.candidates:
            o = self.origins[d["born"]]
            if self.on(c["op"], o) - self.base(o) > 0.5 * (self.on(d["op"], o) - self.base(o)):       # most of what that candidate knew about its own origin is known now
                kin.append(d["born"])
            else:
                rest.append(d)
        self.candidates, self.kin[n] = rest, sorted(set(kin))
        self.next[n] = self._again(c["op"], self.kin[n])


def orders(key, S, ops, N):
    """Which operation every origin of every stream has [S][N]"""
    r = SO.rng("v3 stream", *key)
    return [[ops[s][i] for i in r.permutation(np.arange(N) % len(ops[s]))] for s in range(S)]


def partner_words(own, other):
    """As many slots as ``own`` has words, under the same names, with what the partner stream has: its words, then its candidates"""
    have = list(other.words.values()) + [c["op"] for c in other.candidates[::-1]]
    return {n: have[i % len(have)] for i, n in enumerate(own.words)} if have else {}


def live(m, space, key, ops, N=16, T=9, fams=None, arms=ARMS, D=20, effort=None, say=None, again=False, keep=False):
    """``ops`` [streams][operations], partner streams next to each other (0 and 1, 2 and 3 ...) -> rows {stream, origin, operation, arm, loss [T - 1][cuts], words, kept}, logs of the memories. ``keep``: also the logs, and instead the memories, of *long*"""
    S, rows, kinds = len(ops), [], orders(key, len(ops), ops, N)
    taste = {a: [PG.Taste() for _ in range(S)] for a in arms}
    mem, longer = [Memory(space, again=again) for _ in range(S)], [Memory(space, look=N, again=True) for _ in range(S)]
    group = [{o: Memory(space, again=again) for o in ops[s]} for s in range(S)]
    old, last = [IN.Vocabulary(space=space, seed=s) for s in range(S)], [[] for _ in range(S)]
    for g in range(N):
        P = [CU.problems(key, s, g, T, fams, kinds[s][g]) for s in range(S)]
        words = {"given": lambda s: {}, "within": lambda s: {}, "stream": lambda s: mem[s].words, "long": lambda s: longer[s].words, "grouped": lambda s: group[s][kinds[s][g]].words, "pooled": lambda s: old[s].words,
                 "recent": lambda s: {f"last{i}": w for i, w in enumerate(last[s][-4:])}, "swap": lambda s: partner_words(mem[s], mem[s ^ 1]), "told": lambda s: {"true": LI.UNKNOWN[kinds[s][g]]}}
        L = {}
        for a in arms:                                                                       # the invention of this origin is the same for all arms that have one
            L[a] = [PG.Library(m, taste=taste[a][s], words=words[a](s), space=None if a in ("given", "told") else space, effort=effort, like=L["within"][s] if a not in ("given", "within", "told") else None) for s in range(S)]
        loss = {a: [] for a in L}
        for t in range(T):
            eps = [P[s][t] for s in range(S)]
            for a, l in L.items():
                if t:
                    loss[a].append(CU.judged(m, eps, [l[s].quantities(np.concatenate([ep["raw"][0], ep["rawq"][0]]), D) for s, ep in enumerate(eps)]))
                if t < T - 1:
                    for s, ep in enumerate(eps):
                        l[s].rest(ep["raw"][0], ep["y"][0].numpy(), int(ep["k"][0]), ep["sd"][0].numpy() > 0)
        for s in range(S):
            for a in arms:
                rows.append(dict(stream=s, operation=kinds[s][g], origin=g, arm=a, loss=[[round(x, 5) for x in r[s]] for r in loss[a]], kept=[repr(p) for p in L[a][s].kept], words=len([w for w in L[a][s].words if w != "here"])))
                taste[a][s].learn(L[a][s].kept)
            here = L["within"][s].words["here"]
            mem[s].live(L["within"][s], here)
            if "long" in arms:
                longer[s].live(L["within"][s], here)
            if "grouped" in arms:
                group[s][kinds[s][g]].live(L["within"][s], here)
            if "pooled" in arms:
                old[s].live(L["pooled"][s])
                old[s].consolidate(most=1)
            last[s].append(here)
        if say:
            say(g, rows)
    logs = [dict(log=v.log, kin={n: [kinds[s][i] for i in k] for n, k in v.kin.items()}) for s, v in enumerate(mem)]
    return rows, logs + ([dict(long=s, log=v.log, kin={n: [kinds[s][i] for i in k] for n, k in v.kin.items()}) for s, v in enumerate(longer)] if keep else []), longer if keep else mem
