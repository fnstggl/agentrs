"""Terminal-bit inference by evidence-driven red/blue state merging."""

from random import Random

# Count attempted congruence closures, including rejected and replayed moves.
# The first greedy path has a separate allowance to preserve an incumbent.
_ALLOW = 8400
_POOL = 96
_WORDS = 128


class _Cap(Exception):
    pass


class _Merge:
    def __init__(self, alphabet, unique, limit, stats):
        self.alphabet, self.limit, self.s = alphabet, limit, stats
        self.label, self.edge = [-1], [[-1] * alphabet]
        self.degree = [0]
        for word, bit in sorted(unique.items()):
            i = 0
            for a in word:
                j = self.edge[i][a]
                if j < 0:
                    j = self.edge[i][a] = len(self.label)
                    self.edge.append([-1] * alphabet)
                    self.label.append(-1)
                    self.degree.append(0)
                i = j
                self.degree[i] += 1
            self.label[i] = bit
        self.parent = list(range(len(self.label)))
        self.red = {0: 0}
        self.undo, self.pool = [], {}
        stats["prefixes"] = len(self.label)

    def find(self, i):
        while i != self.parent[i]:
            i = self.parent[i]
        return i

    def restore(self, mark):
        while len(self.undo) > mark:
            i, j, li, ei, di = self.undo.pop()
            self.parent[j] = j
            self.edge[i], self.label[i], self.degree[i] = ei, li, di

    def fold(self, i, j):
        """Try the entire forced congruence closure. Caller rolls back."""
        s = self.s
        if s["attempts"] >= self.ceiling:
            raise _Cap
        s["attempts"] += 1
        mark, evidence, todo = len(self.undo), 0, [(i, j)]
        while todo:
            x, y = todo.pop()
            x, y = self.find(x), self.find(y)
            if x == y:
                continue
            if x in self.red and y in self.red:
                s["distinct_conflicts"] += 1
                return None
            if y in self.red or x not in self.red and self.degree[y] > self.degree[x]:
                x, y = y, x
            a, b = self.label[x], self.label[y]
            if a >= 0 and b >= 0:
                if a != b:
                    s["bit_conflicts"] += 1
                    return None
                evidence += 1
            old = self.edge[x]
            self.undo.append((x, y, a, old, self.degree[x]))
            self.parent[y] = x
            if a < 0:
                self.label[x] = b
            self.degree[x] += self.degree[y]
            s["unions"] += 1
            self.edge[x] = new = old.copy()
            for letter, target in enumerate(self.edge[y]):
                if target >= 0:
                    if old[letter] >= 0:
                        todo.append((old[letter], target))
                    else:
                        new[letter] = target
        return evidence, len(self.undo) - mark

    def choose(self, greedy):
        """Pick one blue prefix and order all its feasible red folds."""
        blue = {}
        for i in self.red:
            for j in self.edge[i]:
                if j >= 0:
                    t = self.find(j)
                    if t not in self.red:
                        blue.setdefault(t, None)
        best, chosen = None, (None, [])
        mark = len(self.undo)
        for b in blue:
            options = []
            for r, order in self.red.items():
                score = self.fold(r, b)
                self.restore(mark)
                if score is not None:
                    options.append((*score, -order, r))
            if not options:  # Must promote, unless already at the size cap.
                return b, []
            options.sort(reverse=True)
            e, saved = options[0][:2]
            key = (e, -len(options), saved) if greedy else (-len(options), e, saved)
            key = (*key, self.degree[b])
            if best is None or key > best:
                best, chosen = key, (b, [opt[-1] for opt in options])
        return chosen

    def save(self):
        """Store partial reachable machine in breadth-first order."""
        index, queue, flat, labels = {0: 0}, [0], [], []
        for i in queue:
            labels.append(self.label[i])
            for t in self.edge[i]:
                if t >= 0:
                    t = self.find(t)
                    if t not in index:
                        index[t] = len(queue)
                        queue.append(t)
                    t = index[t]
                flat.append(t)
        assert len(index) == len(self.red)
        if not self.pool or len(flat) < len(next(iter(self.pool))):
            self.pool.clear()
        self.pool[tuple(flat)] = labels
        if len(self.pool) == _POOL:
            self.s["pool_capped"] = True
            raise _Cap

    def walk(self, cap, greedy=False):
        self.s["nodes"] += 1
        b, options = self.choose(greedy)
        if b is None:
            self.save()
            return
        mark = len(self.undo)
        for r in options:
            score = self.fold(r, b)
            assert score is not None
            self.s["merges"] += 1
            self.walk(cap, greedy)
            self.restore(mark)
            if greedy:
                return
        if len(self.red) < cap:
            self.red[b] = len(self.red)
            self.s["promotions"] += 1
            self.walk(cap, greedy)
            self.red.pop(b)
        else:
            self.s["size_rejects"] += 1

    def run(self):
        s = self.s
        self.ceiling = _ALLOW
        try:
            self.walk(self.limit, True)
            s["greedy_states"] = len(next(iter(self.pool))) // self.alphabet if self.pool else None
            s["greedy_attempts"] = s["attempts"]
            self.ceiling += s["attempts"]
            for cap in range(1, (s["greedy_states"] or self.limit) + 1):
                self.walk(cap)
                if self.pool and len(next(iter(self.pool))) == cap * self.alphabet:
                    break
                s["excluded_through"] = cap
        except _Cap:
            s["work_capped"] = not s["pool_capped"]
            if not s["greedy_attempts"]:
                s["greedy_attempts"] = s["attempts"]


def _medoid(alphabet, pool, fallback, stats):
    """Choose a complete table agreeing with the pool on unlabelled probes."""
    if len(pool) == 1 and -1 not in next(iter(pool)):
        stats["candidates"] = 1
        return list(next(iter(pool)))
    rng = Random(3207337)
    repetitions = min(16, max(2, _POOL // len(pool)))
    probes = [[rng.randrange(alphabet) for _ in range(1 + i % 8)] for i in range(_WORDS)]
    votes = [0] * len(probes)
    candidates = []
    for partial, bits in pool.items():
        k = len(bits)
        read = [fallback if bit < 0 else bit for bit in bits]
        # Complete unobserved edges independently. No paid path uses them.
        copies = repetitions if -1 in partial else 1
        for _ in range(copies):
            table = [rng.randrange(k) if t < 0 else t for t in partial]
            guess = []
            for j, word in enumerate(probes):
                s = 0
                for a in word:
                    s = table[s * alphabet + a]
                votes[j] += read[s] * (repetitions // copies)
                guess.append(read[s])
            candidates.append((table, guess))
    stats["candidates"] = len(candidates)
    return max(candidates, key=lambda pair: sum((2 * v - repetitions * len(pool)) * g
                                                for v, g in zip(votes, pair[1])))[0]


def fit(alphabet, rows, limit=16):
    """Infer transitions from (word, terminal bit) rows. No readout is returned."""
    if type(alphabet) is not int or type(limit) is not int or min(alphabet, limit) < 1:
        raise ValueError("positive integer alphabet and limit required")
    unique = {}
    s = dict(attempt_cap_per_phase=_ALLOW, pool_cap=_POOL, prefixes=0, attempts=0, unions=0,
             nodes=0, bit_conflicts=0, distinct_conflicts=0, merges=0, promotions=0,
             size_rejects=0, excluded_through=0, work_capped=False, pool_capped=False,
             greedy_states=None, greedy_attempts=0, states=None, pool=0, candidates=0)
    rows = list(rows)
    for word, bit in rows:
        if not 1 <= len(word) <= 32 or any(type(a) is not int or not 0 <= a < alphabet for a in word):
            raise ValueError("invalid word")
        if type(bit) is not int or bit not in (0, 1):
            raise ValueError("invalid bit")
        key = tuple(word)
        if unique.setdefault(key, bit) != bit:
            return dict(table=None, stats=dict(s, status="contradiction"))
    search = _Merge(alphabet, unique, limit, s)
    search.run()
    s["pool"] = len(search.pool)
    if not search.pool:
        return dict(table=None, stats=dict(s, status="capped" if s["work_capped"] else "infeasible"))
    majority = int(2 * sum(bit for _, bit in rows) > len(rows))
    table = _medoid(alphabet, search.pool, majority, s)
    s["states"] = len(table) // alphabet
    seen = {}
    for word, bit in rows:
        state = 0
        for a in word:
            state = table[state * alphabet + a]
        if seen.setdefault(state, bit) != bit:
            raise RuntimeError("terminal conflict after replay")
    s.update(status="ok", checked=len(rows))
    return dict(table=table, stats=s)
