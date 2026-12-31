"""Adversarial histories and a constructive high-price reference. Synthetic examples only."""
from random import Random
if __package__:
    from .phrase_bounds import GLYPHS, quote, hidden_pair, policy_word
else:
    from phrase_bounds import GLYPHS, quote, hidden_pair, policy_word

OPEN = [[0]*28, [1]+[0]*27]


def pairs_word(seq):
    w = [q for i,j in seq for q in (i,j,0)]
    assert len(w) <= 28
    return w+[0]*(28-len(w))


def fixed_collision(orders):
    observed = {(a,b) for w in orders for a,b in zip(w,w[1:])}
    for a in GLYPHS:
        missing = [j for j in GLYPHS if (a,j) not in observed]
        if len(missing) >= 2:
            j, k = missing[:2]
            return hidden_pair(a,j,k), [a,j]
    return None


class Adversary:
    """Maintain a product of possible legal losses and gains. No underlying panel object."""
    def __init__(self, law, common=range(1,13)):
        self.common = set(common)
        assert len(self.common) == 12 and self.common <= set(GLYPHS)
        self.law = law
        self.live = {(i,u):self.common.copy() if u else set(GLYPHS)-self.common
                     for i in GLYPHS for u in (False, True)}
        self.bill = [0,0]
        self.checked = [0,0]

    def resolve(self, i, j):
        if not (i and j):
            return False
        inside = j in self.common
        choices = self.live[i,inside]
        if len(choices) > 1 and j in choices:
            choices.remove(j)
            self.checked[inside] += 1
        return inside != (j in choices)

    def step(self, w):
        assert len(w) == 28 and all(type(j) is int and 0 <= j <= 24 for j in w)
        for t in range(1, len(w)):
            column = w[t]
            if not column:
                continue
            inside = column in self.common
            self.bill[inside] += 1
            before = self.checked[inside]
            if self.resolve(w[t-1],column) and t+1 < len(w):
                self.resolve(w[t+1],column)
            assert self.checked[inside]-before <= 1+inside
        return quote((self.law,self.one(),1), w)

    def one(self, alternative=None):
        def candidate(i, b):
            return sorted(self.live[i,b])[int((i,b)==alternative)]
        return {i:self.common-{candidate(i,True)}|{candidate(i,False)} for i in GLYPHS}

    def witness(self):
        unresolved = next(k for k,v in self.live.items() if len(v) > 1)
        p, q = self.one(), self.one(unresolved)
        i = unresolved[0]
        return (p,q), [i, min(p[i]^q[i])]


def direct(answer):
    """Excess-work thought experiment. Isolate 23/24 entries per row plus a policy test."""
    count = 0
    def send(w):
        nonlocal count
        count += 1
        out = answer(w)
        assert len(w) == len(out) == 28
        return out
    sign = send(OPEN[0])[0]//4
    assert sign in (1, -1)
    send(OPEN[1])
    results = {i:set() for i in GLYPHS}
    queries = [(i,j) for i in GLYPHS for j in GLYPHS[:-1]]
    key = None

    def record(batch, y):
        nonlocal key
        for t,(i,j) in enumerate(batch):
            if sign*y[3*t] == 3:
                key = i
            if sign*y[3*t+1] == 1:
                results[i].add(j)

    for t in range(0,549,9):
        batch = queries[t:t+9]
        record(batch, send(pairs_word(batch)))
    if key is not None:
        return ('key', key, sign), count
    if not any(results.values()):
        return ('line', None, sign), count
    for i in GLYPHS[:-1]:
        if len(results[i]) == 11:
            results[i].add(24)
        assert len(results[i]) == 12
    # The 23 known rows and 20 known entries of row 24 already certify a reciprocal pair.
    witness = policy_word(results)
    tail = queries[549:]
    w = pairs_word(tail)
    w[9:13] = witness
    y = send(w)
    record(tail, y)
    if len(results[24]) == 11:
        results[24].add(24)
    assert len(results[24]) == 12
    assert sign*y[12] in (2,4)
    return ('optimal' if sign*y[12] == 2 else 'suffix', results, sign), count


def audit():
    # The next synthetic order depends on the previous replies. Every branch remains legal.
    r = Random(7308)
    outcomes = {}
    for law in ('optimal', 'suffix'):
        unknown = Adversary(law)
        x, y = [], []
        for j in range(16):
            w = OPEN[j] if j < 2 else [1+(v+r.randrange(24))%24 for v in y[-1]]
            x.append(w)
            y.append(unknown.step(w))
        candidates, probe = unknown.witness()
        runs = [quote((law, a, 1), probe) for a in candidates]
        assert runs[0] != runs[1]
        for a in candidates:
            assert [quote((law, a, 1), w) for w in x] == y
        others, second = fixed_collision(x)
        responses = [[quote((law, a, 1), w) for w in x] for a in others]
        assert responses[0] == responses[1]
        assert quote((law,others[0],1), second) != quote((law,others[1],1), second)
        outcomes[law] = dict(centers=unknown.bill, informative=unknown.checked,
                             shortest=probe, answers=runs, fixed_word_for_same_design=second)
    tests = 0
    for _ in range(24):
        m = {}
        for base in range(1,25,4):
            u = set(r.sample(GLYPHS, 12))
            for i in range(base, base+4):
                m[i] = u-{r.choice(sorted(u))}|{r.choice(sorted(set(GLYPHS)-u))}
        for name in ('optimal','suffix'):
            for s in (1,-1):
                env = name,m,s
                got,n = direct(lambda w: quote(env, w))
                assert got == env and n == 64
                tests += 1
    return dict(examples=outcomes, high_price_structural_recovered=tests)
