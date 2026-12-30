"""Bounded conventional identification by Boolean constraints on global mechanisms."""
from itertools import combinations, permutations, product
from pysat.solvers import Minisat22

POS = range(8)
KEY = range(3)
MODES = (('plain', -1, -1),) + tuple(('memory', s, t) for s,t in permutations(KEY, 2)) + tuple(
    ('load', s, p) for s,p in product(KEY, POS))


def _normalize(rows):
    obs = {}
    bad = False
    n = 0
    for mask, buttons, replies in rows:
        if (type(mask) is not int or not 0 <= mask < 256 or len(buttons) != 4 or
                len(replies) != 4 or any(type(x) is not int or x not in KEY for x in buttons)
                or any(type(y) is not int or y not in (0,1) for y in replies)):
            raise ValueError('invalid four-press record')
        n += 1
        for i,y in enumerate(replies):
            w = (mask, tuple(buttons[:i+1]))
            bad |= obs.setdefault(w, y) != y
    return obs, n, bad


def _agrees(spec, obs):
    kind, perm, special, trigger, flip = spec
    rev = tuple(tuple(row.index(i) for i in POS) for row in perm)
    for (mask, word), y in obs.items():
        if len(word) != 4:
            continue
        state = [(mask >> i) & 1 for i in POS]
        memory = 0
        for j,b in enumerate(word):
            gate = state[trigger] if kind == 'load' else memory
            row = rev[b] if b == special and gate else perm[b]
            state = [state[i] for i in row]
            if state[0] ^ flip != obs[mask, word[:j+1]]:
                return False
            memory ^= b == trigger
    return True


class _Problem:
    def __init__(self, obs):
        self.variables, self.cnf = 1, [[1]]  # 1 means True, -1 means False.
        self.flip = self.var()
        self.mode = [self.var() for _ in MODES]
        self.one(self.mode)
        self.active = [self.var() for _ in KEY]
        for b, v in enumerate(self.active):
            relevant = []
            for m, (_,s,_) in zip(self.mode,MODES):
                self.cnf.append([-m, v if b == s else -v])
                if b == s:
                    relevant.append(m)
            self.cnf.append([-v, *relevant])
        self.p = [[[self.var() for j in POS] for i in POS] for b in KEY]
        for matrix in self.p:
            for row in matrix:
                self.one(row)
            for column in zip(*matrix):
                self.one(list(column))
        self.initial(obs)
        reached = {}
        for (mask,w), bit in sorted(obs.items()):
            if mask in (0,255):
                self.cnf.append([self.flip if bit != bool(mask) else -self.flip])
                continue
            if len(w) == 1:
                old = [1 if mask>>i & 1 else -1 for i in POS]
            else:
                old = reached[mask, w[:-1]]
            gate = self.gate(old, w)
            new = [self.flip if bit == 0 else -self.flip]
            if len(w) < 4:
                new.extend(self.var() for _ in range(7))
                reached[mask,w] = new
                self.conserve(new, mask.bit_count())
            matrix = self.p[w[-1]]
            for i, dest in enumerate(new):
                for j, source in enumerate(old):
                    forward, inverse = -matrix[i][j], -matrix[j][i]
                    if abs(source) == 1:
                        self.cnf.append([gate, forward, dest*source])
                        self.cnf.append([-gate, inverse, dest*source])
                    else:
                        self.cnf.append([gate, forward, -source, dest])
                        self.cnf.append([gate, forward, source, -dest])
                        self.cnf.append([-gate, inverse, -source, dest])
                        self.cnf.append([-gate, inverse, source, -dest])

    def var(self):
        self.variables += 1
        return self.variables

    def one(self, xs):
        self.cnf.append(xs)
        self.cnf.extend([-a,-b] for a,b in combinations(xs,2))

    def conserve(self, bits, count):
        self.cnf.extend(list(v) for v in combinations(bits, 9-count))
        self.cnf.extend([-x for x in v] for v in combinations(bits,count+1))

    def gate(self, old, w):
        b = w[-1]
        g = self.var()
        self.cnf.append([-g, self.active[b]])
        for mode, (kind,s,t) in zip(self.mode, MODES):
            if s != b:
                continue
            if kind == 'memory':
                self.cnf.append([-mode, g if w[:-1].count(t) % 2 else -g])
            else:
                self.cnf.extend(([-mode, g,-old[t]], [-mode,-g,old[t]]))
        return g

    def initial(self, obs):
        # For a given mode the first press has a known direction. Intersect
        # allowed source positions for output zero across all such presses.
        starts = [(m,w[0],y) for (m,w),y in sorted(obs.items()) if len(w) == 1]
        for mode, (kind,s,t) in zip(self.mode, MODES):
            for flip in (0,1):
                possible = {}
                for m,b,y in starts:
                    backward = kind == 'load' and s == b and bool((m>>t)&1)
                    key = b,backward
                    possible[key] = possible.get(key,255) & (m if y ^ flip else 255-m)
                for (b,backward), mask in possible.items():
                    mat = self.p[b]
                    src = [mat[j][0] if backward else mat[0][j] for j in POS if mask>>j&1]
                    self.cnf.append([-mode, -self.flip if flip else self.flip, *src])

    def read(self, solution):
        positive = {x for x in solution if x>0}
        def chosen(xs):
            a, = [i for i,x in enumerate(xs) if x in positive]
            return a
        which = chosen(self.mode)
        kind,s,t = MODES[which]
        perm = tuple(tuple(chosen(row) for row in mat) for mat in self.p)
        flip = int(self.flip in positive)
        block = [-self.mode[which], -self.flip if flip else self.flip]
        block.extend(-self.p[b][i][perm[b][i]] for b in KEY for i in POS)
        return (kind,perm,s,t,flip), block, self.mode[which]


def solve(rows, count=16, budget=50000):
    """Return complete fitting mechanisms, plus accumulated work and stop reason."""
    if type(count) is not int or type(budget) is not int or count < 1 or not 1 <= budget < 2**31:
        raise ValueError('positive model count and conflict budget required')
    obs, n, bad = _normalize(rows)
    problem = _Problem(obs)
    if bad:
        problem.cnf.append([])
    found, avoid, used = [], [], set()
    calls = diversity_calls = 0
    stop = 'count'
    seek_modes = True
    # MiniSat checks its conflict budget between propagation chains. Each
    # immediate new conflict strictly lowers the level or ends search. A
    # level has either an assigned variable or an assumption, so reserve
    # that many conflicts plus one before entering the solver.
    guard = problem.variables + len(MODES) + 1
    with Minisat22(bootstrap_with=problem.cnf) as sat:
        while len(found)<count:
            assumptions = avoid if seek_modes else []
            left = budget - sat.accum_stats()['conflicts'] - guard
            if bad:
                stop = 'exhausted'
                break
            if left <= 0:
                stop = 'budget'
                break
            sat.conf_budget(left)
            calls += 1
            diversity_calls += int(bool(assumptions))
            ok = sat.solve_limited(assumptions=assumptions)
            if ok is None:
                stop = 'budget'
                break
            if not ok:
                if assumptions:
                    seek_modes = False
                    continue
                stop = 'exhausted'
                break
            spec, block, mode = problem.read(sat.get_model())
            if not _agrees(spec, obs):
                raise RuntimeError('inconsistent reconstructed mechanism')
            found.append(spec)
            sat.add_clause(block)
            if seek_modes:
                avoid.append(-mode)
            # Prefer unexplored permutation arcs without constraining them.
            used.update(-x for x in block[2:])
            sat.set_phases([x if x not in used else -x
                            for matrix in problem.p for row in matrix for x in row])
        stats = sat.accum_stats()
    if stats['conflicts'] > budget or len(set(found)) != len(found):
        raise RuntimeError('conflict accounting or duplicate model')
    stats.update(rows=n,prefixes=len(obs),variables=problem.variables,clauses=len(problem.cnf),
                 count=count,budget=budget,guard=guard,calls=calls,models=len(found),stop=stop,
                 complete=stop=='exhausted',unique=stop=='exhausted' and len(found)==1,
                 diversity_calls=diversity_calls,distinct_modes=len(avoid))
    return found, stats
