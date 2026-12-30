"""One life through a book of problems (DESIGN_FORMULAS.md). Every problem is met once: first forecast from its first few labels with what the learner knows by then, then lived through with all its labels: the learner scores its own forecasts
(``Trust``: how far to believe the memory and each ordinary learner, by number of labels; ``edits.Habit``: how computations are reused), finds the number behind the answers (``values.find``) and stores it. Nothing says that anything returns.
Several memories and parts of a memory are lived with side by side, each with a trust and a habit of its own"""
import time
import zlib

import numpy as np
import torch

from . import edits as ED, formulas as FM, panel as PA, reader as RD, readers as RE, rivals, sharp as SP, sharpen as SH, single as SI, sums as SU, values as VA

AT, LABELS, OWN, JUDGE = (16, 24, 32, 64, 128), 1024, slice(512, 1024), slice(1024, 1536)
MOST = {16: 999, 24: 999, 32: 999, 64: 40, 128: 24}                                          # items looked at again when there are more labels


def unit(X):
    return ((X - X[:256].mean(0)) / X[:256].std(0)).astype(np.float32)


def soft(p):
    p = np.sqrt(p)
    return p / p.sum(1, keepdims=True)


class Trust:
    """Weights of several forecasters by number of labels, from their scores on problems lived through (every problem counts as ``worth`` labels)"""

    def __init__(self, worth=20.):
        self.past, self.worth = {}, worth

    def note(self, n, P, y):
        """P [forecasters, rows, k], y [rows]"""
        self.past.setdefault(n, []).append(np.maximum(P[:, np.arange(len(y)), y], 1e-4))

    def weights(self, n, c):
        w = np.full(c, 1 / c)
        if n not in self.past:
            return w
        Q = np.stack(self.past[n], 1)                                                        # [forecasters, problems, rows]
        for _ in range(100):
            r = w[:, None, None] * Q
            w = (r / r.sum(0)).mean(2).sum(1) * self.worth + 1.
            w = w / w.sum()
        return w

    def mix(self, n, P):
        return np.tensordot(self.weights(n, len(P)), P, 1)


class Belief:
    """What one memory says about one problem as labels come. ``reader`` "sharp": the exact chance of the labels (``sharp.py``); "smooth": a smooth surface over the number (``edits.py``).
    Every part of the memory (an arm) has its own shortlist, starts and bill: what else is asked in the same run changes nothing (R000099/F150). A computation dropped earlier ranks behind all that were looked at with more labels: a score from fewer
    labels is always higher and says nothing against them. ``speak``: items of a part -> what it says about scales (``sums.Language``) or nothing: then sums stand beside the whole computations under the same belief"""

    def __init__(self, items, U, y, k, habit, seed, ask, reader="sharp", blur=None, speak=None):
        self.items, self.U, self.y, self.k, self.habit, self.seed, self.ask, self.reader, self.blur, self.found, self.blurs, self.tried = items, U, y, k, habit, seed, ask, reader, blur, {}, {}, {}
        self.speak, self.said = speak if reader == "sharp" else None, {}

    def forecast(self, n, parts):
        """parts {name: items it may use} -> {part: (probabilities at the rows asked, hypotheses)}; None where a part is empty"""
        R = SP.Sharp(self.items, self.U[:n], self.y[:n], self.k, seed=self.seed, habit=self.habit, blur=self.blur) if self.reader == "sharp" else ED.Recall(self.items, self.U[:n], self.y[:n], self.k, seed=self.seed, habit=self.habit)
        done, out = {}, {}

        def look(q, seeds):                                                                  # the same question asked by two parts is answered once; its random draws belong to the item alone
            if (q, seeds) not in done:
                R.r = np.random.default_rng([self.seed, zlib.crc32(q.encode())])
                done[q, seeds] = R.search([q], {q: list(seeds)} if seeds else None)[q]
            return done[q, seeds]
        for name, p in parts.items():
            old = self.found.setdefault(name, {})
            short = sorted((q for q in old if q in p), key=lambda q: (-old[q][0], -old[q][1][0][0]))[:MOST[n]] if old else sorted(p)
            new = {q: look(q, tuple(dict.fromkeys(h[2] for h in old[q][1]))[:4] if old else ()) for q in short}
            old.update({q: (n, H) for q, H in new.items()})
            H = ED.merged(new) if new else None
            self.tried[name, n] = len(short)
            if H and self.speak:
                lang, start = self.said.get(name) or (self.speak({q: self.items[q] for q in p}), ())
                M = SI.Mind.of(R, lang)
                all_ = M.search(H, start)
                self.said[name] = lang, tuple(h[1] for _, h in all_ if h[0] == "sum")[:12]
                w, P = M.forecasts(all_, self.ask)
                out[name] = np.einsum("h,hrk->rk", w, P), H
                continue
            out[name] = (R.answer(H, self.ask), H) if H else None
            if H and self.reader == "sharp":
                self.blurs[name] = R.blurs
        return out


def bottleneck(U, y, k, A, members=8, width=32, steps=400, lr=2e-2, seed=0):
    """The conventional way to use what the sharp reader knows: small nets whose only way to the classes is one number, ordered along it, from random starts on these labels alone, each with its own rows kept back -> [rows, k]"""
    n, g = len(y), torch.Generator().manual_seed(seed)
    x, a, t = torch.as_tensor(U, dtype=torch.float32), torch.as_tensor(A, dtype=torch.float32), torch.as_tensor(np.asarray(y)).long()
    back = max(n // 8, 2)
    o = torch.stack([torch.randperm(n, generator=g) for _ in range(members)])
    kept, use, d = o[:, :back], o[:, back:], x.shape[1]
    P = [(torch.randn(members, *s, generator=g) * f).requires_grad_(True) for s, f in (((d, width), 1 / d ** .5), ((1, width), 1.), ((width, width), 1 / width ** .5), ((1, width), .5), ((width, 1), 1 / width ** .5), ((1, k), 1.), ((1, k), .1))]
    out = lambda z: (torch.tanh(torch.tanh(z @ P[0] + P[1]) @ P[2] + P[3]) @ P[4]) * P[5] + P[6]
    ce = lambda q, i: torch.nn.functional.cross_entropy(q.reshape(-1, k), t[i].reshape(-1), reduction="none").reshape(members, -1).mean(1)
    opt = torch.optim.AdamW(P, lr=lr, weight_decay=.03)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1)
    best, state = torch.full((members,), float("inf")), [p.detach().clone() for p in P]
    for i in range(steps):
        opt.zero_grad()
        ce(out(x[use]), use).sum().backward()
        opt.step()
        plan.step()
        if i % 20 == 19:
            with torch.no_grad():
                l = ce(out(x[kept]), kept)
                b = l < best
                best = torch.where(b, l, best)
                for s, p in zip(state, P):
                    s[b] = p[b]
    with torch.no_grad():
        for s, p in zip(state, P):
            p.copy_(s)
        q = torch.softmax(out(a.expand(members, -1, -1)), -1).mean(0).numpy().astype(float)
    return .97 * q + .03 / k


def ordinary(U, y, k, n, A):
    """The strongest conventional learner in six parts: nets, the tuned mixture, boosted trees, forest and kernel, nets with one number before the classes, and weighted sums of a few plain columns under the exact chance of the labels
    (the form of the learner's own sums with nothing learned in it) -> [6, rows, k]"""
    M = SI.Mind({}, SU.plain(), U[:n], y[:n], k)
    w, P = M.forecasts(M.search(), A)
    return np.stack([RD.networks(U[:n], y[:n], k, A), rivals.forecast(U[:n], y[:n], k, A, PA.chosen("mech", 128 if n >= 128 else 32)[0]), RD.boosted(U[:n], y[:n], k, A), SH.readout(U[:n], y[:n], k, A), bottleneck(U[:n], y[:n], k, A), np.einsum("h,hrk->rk", w, P)])


PARTS = 6


class Life:
    """The memories, each with its habit and blur, and the trusts of one life. ``forecast`` a problem from its first labels, ``score`` it once the other labels are there, then ``store`` what is behind it"""

    def __init__(self, known, twins=(), counting=False):
        """known {memory: items}; twins: "NAME, smooth reader" uses the memory NAME with the other reader, "NAME, wholes" without sums. ``counting`` of reuse and blur gave nothing in six practice lives and is off"""
        self.know, self.trust = known, {}
        for q in twins:
            self.know[q] = known[q.split(",")[0]]
        self.habit = {a: ED.Habit(learn=counting) for a in self.know}
        self.blur = {a: RE.Blur(learn=counting) for a in self.know}

    def forecast(self, U, y, k, ask, parts=None, seed=0, at=AT, also=()):
        """U rows in units of the rows seen, y labels (only the first ``at`` are read), ask: rows asked. parts {memory: {name: items}} -> yields n, {arm: [forecasters, rows, k] or None}, {arm: hypotheses}, seconds; ``also``: arms reported when empty"""
        parts = {a: (parts or {}).get(a) or {a: set(v)} for a, v in self.know.items() if v}
        belief = {a: Belief(self.know[a], U, y, k, self.habit[a], seed, ask, "smooth" if "smooth" in a else "sharp", self.blur[a], None if "wholes" in a else (lambda _: SU.person()) if a == "person" else SU.language) for a in parts}
        for n in at:
            O = ordinary(U, y, k, n, ask)
            arms, tops, sec = {"conventional": np.concatenate([O, soft(O.mean(0))[None]])}, {}, {}
            for a, B in belief.items():
                z = time.process_time()
                for q, v in B.forecast(n, parts[a]).items():
                    if v is not None:
                        arms[q], tops[q] = np.concatenate([O, v[0][None], soft(v[0])[None]]), v[1]
                sec[a] = time.process_time() - z
            self.blurs = {a: B.blurs.get(a) for a, B in belief.items()}
            yield n, {**dict.fromkeys(q for q in also if q not in arms), **arms}, tops, sec

    def mix(self, arm, n, P):
        return self.trust.setdefault(arm, Trust()).mix(n, P)

    def score(self, n, arms, tops, rows, y, d, last):
        """The rows of the asked ones whose labels came later, y their labels; d columns; ``last``: the largest number of labels, where habit and blur are counted"""
        for q, P in arms.items():
            if P is not None:
                self.trust.setdefault(q, Trust()).note(n, P[:, rows], y)
        if last:
            for a in self.know:
                if a in tops:
                    self.habit[a].note(tops[a], d, extra=0 if "smooth" in a else 1)
                    if self.blurs.get(a) is not None:
                        self.blur[a].note(self.blurs[a])


def store(items, name, X, y, k, labels=LABELS):
    f, c, l = VA.find(unit(X)[:labels], y[:labels], k)
    items[name] = (f, len(c))
    return c, l


def blank(m, seed):
    """A computation nobody taught: the same small net from its random start"""
    f = VA.Value(m, 7000 + seed)
    return f.settle(torch.as_tensor(np.random.default_rng(seed).uniform(-1.732, 1.732, (2048, m)), dtype=torch.float32)), m


def truth(name):
    """The formula itself, by rank (privileged)"""
    m = FM.F[name][0]
    o = np.sort(FM.standard(name, np.random.default_rng(1).uniform(-1.732, 1.732, (4096, m))))
    return (lambda x: torch.tensor(np.nan_to_num(FM.norm.ppf(np.clip((np.searchsorted(o, FM.standard(name, x.numpy())) + .5) / 4097, .004, .996))), dtype=torch.float32)), m


def person():
    """Primitive computations a person would write down first (inputs back in their range)"""
    back = lambda x: (3 + 2 / 3 ** .5 * x).unbind(-1)

    def q(f, m):
        v = f(*back(torch.as_tensor(np.random.default_rng(2).uniform(-1.732, 1.732, (4096, m)), dtype=torch.float32)))
        return lambda x: (f(*back(x)) - v.mean()) / v.std()
    P = {"column": (1, lambda a: a), "a + b": (2, lambda a, b: a + b), "a - b": (2, lambda a, b: a - b), "a b": (2, lambda a, b: a.abs().log() + b.abs().log()), "a / b": (2, lambda a, b: a.abs().clamp(min=.1).log() - b.abs().clamp(min=.1).log()),
         "a b^2": (2, lambda a, b: a.abs().clamp(min=.1).log() + 2 * b.abs().clamp(min=.1).log()), "a / b^2": (2, lambda a, b: a.abs().clamp(min=.1).log() - 2 * b.abs().clamp(min=.1).log()), "a b c": (3, lambda *x: sum(v.abs().clamp(min=.1).log() for v in x)),
         "a b / c": (3, lambda a, b, c: a.abs().clamp(min=.1).log() + b.abs().clamp(min=.1).log() - c.abs().clamp(min=.1).log()), "a b / (c d)": (4, lambda a, b, c, d: sum(s * v.abs().clamp(min=.1).log() for s, v in ((1, a), (1, b), (-1, c), (-1, d)))),
         "a sin b": (2, lambda a, b: a * b.sin()), "a cos b": (2, lambda a, b: a * b.cos()), "sin(a b)": (2, lambda a, b: (a * b).sin()), "a^2 + b^2": (2, lambda a, b: a ** 2 + b ** 2), "(a - b)^2": (2, lambda a, b: (a - b) ** 2), "exp(-a b / c)": (3, lambda a, b, c: torch.exp(-a * b / c.abs().clamp(min=.1)))}
    return {n: (q(f, m), m) for n, (m, f) in P.items()}
