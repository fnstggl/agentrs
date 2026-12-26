"""Choosing queries (E2a, PROTOCOL.md). A chooser only produces an ordered sequence of queried vectors and answers; any learner can then be
replayed on exactly that sequence, so choosing and learning from evidence are measured separately.

Choosers:
    random         uniform over the pool (all vectors except the scoring vectors)
    diverse        answer-independent: the candidate farthest (Hamming) from every asked vector, among c random candidates
    disagreement   vote entropy of eight randomised trees, among 512 random candidates
    disagreement+  the same over 512 random candidates and 512 one-input changes of asked vectors
    probe          binary search between two vectors with different answers finds an input the output depends on; after eight random pairs that agree
                   on the known inputs show no difference, every combination of the known inputs is asked (hand-designed junta algorithm)
    learned        a scorer fitted on training circuits ranks the candidates of disagreement+ (k = 0: disagreement over the same candidates)
Every chooser on a task starts from the same eight random pool vectors (task seed). A vector already asked or a scoring vector is never asked;
a "don't care" answer costs one query. Nothing about unrevealed answers or scoring vectors reaches a chooser or a learner.
"""
from __future__ import annotations

import numpy as np

from .boolean import Feats, TableOracle, fit, fit_vote, relevant, scores

BUDGETS = (8, 16, 32, 64, 128, 256, 512, 1024, 2048)
CHOOSERS = ("random", "diverse", "disagreement", "disagreement+", "probe", "learned")


class State:
    def __init__(self, oracle, rng):
        self.o, self.rng, self.n = oracle, rng, oracle.n
        self.table = isinstance(oracle, TableOracle)
        self.X, self.Y, self.known = [], [], set()
        if self.table:
            self.perm, self.pi = rng.permutation(oracle.pool), 0

    @property
    def count(self) -> int:
        return len(self.Y)

    def exhausted(self) -> bool:
        return self.table and self.count >= len(self.o.pool)

    def ask(self, Xq: np.ndarray) -> int:
        """Ask the allowed vectors not asked before; returns how many queries that cost."""
        if not len(Xq):
            return 0
        ok = self.o.allowed(Xq)
        new, seen = [], set()
        for x, a in zip(Xq, ok):
            k = x.tobytes()
            if a and k not in self.known and k not in seen:
                seen.add(k)
                new.append(x)
        if not new:
            return 0
        A = np.array(new, dtype=np.uint8)
        for x, v in zip(A, self.o.ask(A)):
            self.known.add(x.tobytes())
            self.X.append(x)
            self.Y.append(int(v))
        return len(new)

    def answer_of(self, x: np.ndarray) -> int:
        """For the probe: the answer to x (asking it if allowed and new); -1 for a scoring vector, which is never asked."""
        k = x.tobytes()
        if k not in self.known:
            if not self.o.allowed(x[None])[0]:
                return -1
            self.ask(x[None])
        return self.Y[self._index(k)]

    def _index(self, k):
        if not hasattr(self, "_idx") or len(self._idx) != len(self.Y):
            self._idx = {x.tobytes(): i for i, x in enumerate(self.X)}
        return self._idx[k]

    def labelled(self, upto: int | None = None):
        if not self.Y:
            return np.zeros((0, self.n), np.uint8), np.zeros(0, np.uint8)
        X, Y = np.array(self.X[:upto], dtype=np.uint8), np.array(self.Y[:upto])
        m = Y >= 0
        return X[m], Y[m].astype(np.uint8)

    def random_new(self, k: int) -> np.ndarray:
        if self.table:
            out = []
            while len(out) < k and self.pi < len(self.perm):
                c = int(self.perm[self.pi])
                self.pi += 1
                x = self.o.vectors([c])[0]
                if x.tobytes() not in self.known:
                    out.append(x)
            return np.array(out, dtype=np.uint8).reshape(-1, self.n)
        X = self.rng.integers(0, 2, (k, self.n), dtype=np.uint8)
        return X[self.o.allowed(X)]

    def candidates(self, C: int, neighbours: bool):
        """Random unasked pool vectors, plus (optionally) one-input changes of asked vectors. Returns (vectors, flipped input or -1)."""
        if self.table:
            R = self.o.vectors(self.rng.choice(self.o.pool, min(len(self.o.pool), 2 * C), replace=False))
        else:
            R = self.rng.integers(0, 2, (2 * C, self.n), dtype=np.uint8)
        R = R[self.o.allowed(R)]
        R = np.array([x for x in R if x.tobytes() not in self.known][:C], dtype=np.uint8).reshape(-1, self.n)
        flip = [-1] * len(R)
        if neighbours and self.X:
            Xa = np.array(self.X, dtype=np.uint8)
            src = Xa[self.rng.integers(0, len(Xa), 3 * C)]
            var = self.rng.integers(0, self.n, 3 * C)
            src[np.arange(len(src)), var] ^= 1
            al = self.o.allowed(src)
            keep = [i for i in range(len(src)) if al[i] and src[i].tobytes() not in self.known][:C]
            R = np.concatenate([R, src[keep]])
            flip += [int(var[i]) for i in keep]
        return R, np.array(flip, dtype=int)


def _entropy(p):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))


FEATURES = ("disagreement", "committee mean", "distance to asked", "distance to positives", "distance to negatives", "one-input change",
            "change of a known relevant input", "change of an unknown input", "disagreement x change", "log2 asked", "share positive",
            "known relevant inputs / n")


def _mindist(cand: np.ndarray, Z: np.ndarray, rng, cap: int = 512) -> np.ndarray:
    if not len(Z):
        return np.full(len(cand), float(cand.shape[1]))
    if len(Z) > cap:
        Z = Z[rng.choice(len(Z), cap, replace=False)]
    a, b = cand.astype(np.float32), Z.astype(np.float32).T
    return (cand.shape[1] - (a @ b + (1 - a) @ (1 - b))).min(1)


def cand_features(st: State, cand: np.ndarray, flip: np.ndarray, p: np.ndarray) -> np.ndarray:
    X, Y = st.labelled()
    n = st.n
    S = set(relevant(X, Y)) if len(Y) > 1 else set()
    ent = _entropy(p)
    d = [_mindist(cand, Z, st.rng) / n for Z in (X, X[Y == 1], X[Y == 0])]
    nb = (flip >= 0).astype(float)
    known = np.array([f in S for f in flip], float) * nb
    m = max(1, len(Y))
    return np.stack([ent, p, d[0], d[1], d[2], nb, known, nb - known, ent * nb, np.full(len(cand), np.log2(m)),
                     np.full(len(cand), Y.mean() if len(Y) else 0.5), np.full(len(cand), len(S) / n)], 1)


def take_committee(st: State, k: int, neighbours: bool = False, scorer=None, C: int = 512) -> None:
    sub = max(1, -(-k // 4))
    while k > 0 and not st.exhausted():
        b = min(sub, k)
        X, Y = st.labelled()
        cand, flip = st.candidates(C, neighbours or scorer is not None)
        if not len(cand):
            got = st.ask(st.random_new(b))
            k -= max(got, 1)
            continue
        if len(Y) and Y.min() != Y.max():
            p = fit_vote(X.astype(bool), Y, st.rng).frac(cand.astype(bool))
        else:
            p = np.full(len(cand), float(Y.mean()) if len(Y) else 0.5)
        s = scorer(cand_features(st, cand, flip, p)) if scorer is not None else _entropy(p)
        pick = np.argsort(-(s + 1e-9 * st.rng.random(len(s))))[:b]
        st.picked = getattr(st, "picked", 0) + len(pick)
        st.picked_nb = getattr(st, "picked_nb", 0) + int((flip[pick] >= 0).sum())
        k -= max(st.ask(cand[pick]), 1)


def take_diverse(st: State, k: int, c: int = 512) -> None:
    """Answer-independent: greedily the candidate farthest from every asked vector, candidates redrawn per batch of up to 64."""
    while k > 0 and not st.exhausted():
        b = min(k, 64)
        cand, _ = st.candidates(max(c, 2 * b), False)
        if not len(cand):
            k -= max(st.ask(st.random_new(b)), 1)
            continue
        Xa = np.array(st.X, dtype=np.uint8) if st.X else np.zeros((0, st.n), np.uint8)
        dmin = _mindist(cand, Xa, st.rng)
        chosen = []
        for _ in range(min(b, len(cand))):
            i = int(np.argmax(dmin + 1e-6 * st.rng.random(len(dmin))))
            chosen.append(i)
            dmin = np.minimum(dmin, (cand != cand[i]).sum(1))
            dmin[i] = -1
        k -= max(st.ask(cand[chosen]), 1)


def probe_gen(n: int, rng, trials: int = 8):
    """Yields query vectors; receives their answers (1, 0, or -1 for "don't care" or a vector that may not be asked)."""
    S, fails, base, done = [], 0, rng.integers(0, 2, n).astype(np.uint8), set()
    while True:
        x = rng.integers(0, 2, n).astype(np.uint8)
        y = rng.integers(0, 2, n).astype(np.uint8)
        y[S] = x[S]
        if (x == y).all():                                                    # every input is known to matter: ask random vectors
            yield x
            continue
        lx = yield x
        ly = yield y
        if lx < 0 or ly < 0 or lx == ly:
            fails += 1
        else:
            fails = 0
            a, la, b = x, lx, y
            D = np.flatnonzero(a != b)
            ok = True
            while len(D) > 1:
                half = D[:len(D) // 2]
                z = a.copy()
                z[half] = b[half]
                lz = yield z
                if lz < 0:
                    ok = False
                    break
                if lz != la:
                    b, D = z, half
                else:
                    a, D = z, D[len(D) // 2:]
            if ok and len(D) == 1 and int(D[0]) not in S:
                S.append(int(D[0]))
        if fails >= trials and S:
            fails = 0
            m = min(len(S), 20)
            for c in rng.permutation(1 << m):
                if (tuple(S), int(c)) in done:
                    continue
                done.add((tuple(S), int(c)))
                z = base.copy()
                z[S[:m]] = (int(c) >> np.arange(m)) & 1
                yield z


def take_probe(st: State, k: int, guard: int = 200000) -> None:
    if not hasattr(st, "gen"):
        st.gen = probe_gen(st.n, st.rng)
        st.pending = next(st.gen)
    spent, steps = 0, 0
    while spent < k and not st.exhausted() and steps < guard:
        before = st.count
        v = st.answer_of(st.pending)
        spent += st.count - before
        st.pending = st.gen.send(v)
        steps += 1
    if spent < k and not st.exhausted():                                         # the probe found nothing new to ask: random for the rest
        st.ask(st.random_new(k - spent))


def choose(oracle, chooser: str, task_seed, run_seed, budgets=BUDGETS, scorer=None, c: int = 512) -> State:
    """The whole query sequence of one chooser on one task. Same first eight observations for every chooser (task_seed)."""
    st = State(oracle, np.random.default_rng(task_seed))
    st.ask(st.random_new(8))
    st.rng = np.random.default_rng(run_seed)
    if st.table:
        st.perm, st.pi = st.rng.permutation(oracle.pool), 0
    for m in budgets:
        need = m - st.count
        if need <= 0 or st.exhausted():
            continue
        if chooser == "random":
            while need > 0 and not st.exhausted():
                need -= max(1, st.ask(st.random_new(need)))
        elif chooser == "diverse":
            take_diverse(st, need, c)
        elif chooser == "disagreement":
            take_committee(st, need)
        elif chooser == "disagreement+":
            take_committee(st, need, neighbours=True)
        elif chooser == "learned":
            take_committee(st, need, neighbours=True, scorer=scorer)
        elif chooser == "probe":
            take_probe(st, need)
        else:
            raise ValueError(chooser)
    return st


def fallback(Y: np.ndarray, size: int) -> np.ndarray:
    """Deterministic prediction with one class or none observed: the majority observed label, ties 0."""
    v = int(len(Y) > 0 and 2 * int(Y.sum()) > len(Y))
    return np.full(size, v, np.uint8)


def replay(oracle, X: np.ndarray, Y: np.ndarray, kinds, rng_seed, budgets=BUDGETS, feats: Feats | None = None, combos: dict | None = None,
           combo_kinds=None) -> dict:
    """Score learners on the first b queries of a fixed sequence, for every budget b.
    combos: name -> weights over `combo_kinds` (default: all `kinds`), then a bias."""
    combo_kinds = list(kinds if combo_kinds is None else combo_kinds)
    feats = feats or Feats(oracle.n)
    Fe = feats.compute(oracle.eval_X)
    out = {k: [] for k in list(kinds) + list(combos or {})}
    for b in budgets:
        m = Y[:b] >= 0
        Xb, Yb = X[:b][m], Y[:b][m].astype(np.uint8)
        preds = {}
        for kind in kinds:
            if not len(Yb) or Yb.min() == Yb.max():
                pr = fallback(Yb, len(oracle.eval_y))
            else:
                pr = fit(kind, Xb, Yb, feats, np.random.default_rng(rng_seed)).model.predict_F(Fe)
            preds[kind] = pr
            out[kind].append(scores(pr, oracle.eval_y))
        for name, w in (combos or {}).items():
            Z = np.stack([2.0 * preds[k] - 1 for k in combo_kinds] + [np.ones(len(oracle.eval_y))], 1)
            out[name].append(scores((Z @ np.asarray(w) > 0).astype(np.uint8), oracle.eval_y))
    return out
