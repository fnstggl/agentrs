"""Finite-family and prefix checks for the development tile model."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
import json
from math import comb, factorial, log2, perm
from random import Random


GLYPHS = list(range(1, 25))
ABCDE = ('Line', 'Flip', 'Key', 'Optimal', 'Suffix')


def price(m):
    return dict(resets=m, symbols=28*m, requests=m, replies=28*m, actions=30*m)


def edits(u):
    return [u-{a}|{b} for a in u for b in set(GLYPHS)-u]


def fixture(g):
    r = Random(g)
    seq = GLYPHS.copy()
    r.shuffle(seq)
    mat = {}
    groups = []
    for i in range(0, 24, 4):
        u = set(r.sample(GLYPHS, 12))
        bank = sorted(set(GLYPHS)-u)
        group = seq[i:i+4]
        groups.append((tuple(sorted(group)), u))
        for j in group:
            old = r.choice(sorted(u))
            new = r.choice(bank)
            mat[j] = u.symmetric_difference((old, new))
    return mat, r.randrange(1, 25), 1-2*r.getrandbits(1), groups


def rules(mat, key, sign):
    return [('line', None, 1), ('line', None, -1), ('key', key, sign),
            ('optimal', mat, sign), ('suffix', mat, sign)]


def quote(env, word):
    """Value of each last change. Forward segmentation vs independent right scans."""
    mode, t, sign = env
    if mode == 'line':
        return [4*sign]*len(word)
    if mode == 'key':
        return [sign*(4-(z == t)) for z in word]
    allowed = t
    ends = [1]*len(word)
    starts = [[] for _ in word]
    for i, (a, b) in enumerate(zip(word, word[1:])):
        if b in allowed.get(a, ()):
            starts[i].append(2)
            ends[i+1] = max(ends[i+1], 2)
            if i+2 < len(word) and b in allowed.get(word[i+2], ()):
                starts[i].append(3)
                ends[i+2] = 3
    if mode == 'optimal':
        # From each start relax outgoing arcs in order of increasing position.
        savings = [0]*(len(word)+1)
        for i, bigger in enumerate(starts):
            savings[i+1] = max(savings[i+1], savings[i])
            for j in bigger:
                savings[i+j] = max(savings[i+j], savings[i]+j+1)
    else:
        assert mode == 'suffix'
        savings = [0]
        for j in range(1, len(word)+1):
            value = 0
            while j:
                width = ends[j-1]
                if width > 1:
                    value += width+1
                j -= width
            savings.append(value)
    return [sign*(4+a-b) for a,b in zip(savings, savings[1:])]


def policy_word(m):
    for a in GLYPHS:
        for b in sorted(m[a]):
            if a in m[b]:
                return [a,b,a,b]
    raise AssertionError('missing reciprocal relation')


def hidden_pair(a, j, k):
    """Two supported matrices differing only in row a at j,k."""
    assert j != k and all(i in GLYPHS for i in (a,j,k))
    common = (set(GLYPHS)-{j,k})
    u = set(sorted(common)[:12])
    h = max(common-u)
    def make(b):
        return {i:u-{min(u)}|{b if i == a else h} for i in GLYPHS}
    return make(j), make(k)


def mask_example():
    # Glyphs 2 and 3 are absent from all ordinary rows. Glyph 1 may attach to either.
    u = {1, *range(4, 15)}
    matrices = [{i:u-{1 if i == 2 else 4}|{z if i == 1 else 15} for i in GLYPHS} for z in (2, 3)]
    examples = {}
    for mode in ('optimal', 'suffix'):
        def run(w):
            return [quote((mode, m, 1), w) for m in matrices]
        exposed, hidden = run([1,2]), run([4,1,2])
        assert exposed == [[4,1], [4,4]] and hidden == [[4,1,4]]*2
        examples[mode] = dict(exposed=exposed, masked=hidden)
    return examples


def centers(rows):
    """Intersection of the exact one-edit neighborhoods."""
    return [u for u in edits(rows[0]) if all(len(r ^ u) == 2 for r in rows[1:])]


def aliases(m):
    """Count all quartet covers and compatible common sets of a fully known matrix."""
    terms = defaultdict(list)
    for block in combinations(GLYPHS, 4):
        if any(len(m[a] ^ m[b]) > 4 for a,b in combinations(block, 2)):
            continue
        witnesses = centers([m[i] for i in block])
        if witnesses:
            mask = sum(1 << (i-1) for i in block)
            terms[mask & -mask].append((mask, len(witnesses)))

    @lru_cache(None)
    def visit(pool):
        if not pool:
            return 1, 1
        partitions = explanations = 0
        for block, number in terms[pool & -pool]:
            if pool & block == block:
                p, q = visit(pool ^ block)
                partitions += p
                explanations += q*number
        return partitions, explanations
    return visit((1 << 24)-1)


def patterns(n):
    # Equality patterns of n choices, represented by a partition into row masks.
    if not n:
        yield []
        return
    mark = 1 << (n-1)
    for p in patterns(n-1):
        yield p+[mark]
        for j in range(len(p)):
            yield p[:j]+[mark+p[j]]+p[j+1:]


def same_centers(a,b):
    # Membership in the deleted and inserted sets across the same four rows.
    deletion = Counter(a + [0]*(12-len(a)))
    addition = Counter(b + [0]*(12-len(b)))
    one = sum(v*addition[15-k] for k,v in deletion.items())
    two = 0
    if len(a) <= 2 and len(b) <= 2:
        two = comb(12-len(a), 2-len(a))*comb(12-len(b), 2-len(b))
    return 1+one+two


def family():
    # Weight assignments by the inverse number of hidden centers they share.
    n = comb(24,12)
    hist = Counter()
    for a,b in product(patterns(4), repeat=2):
        hist[same_centers(a,b)] += perm(12, len(a))*perm(12, len(b))
    assert sum(hist.values()) == 144**4
    quartet = sum(Fraction(n*v, k) for k,v in hist.items())
    assert quartet.denominator == 1
    partitions = factorial(24)//(factorial(4)**6*factorial(6))
    upper = partitions*int(quartet)**6
    # Distinct alternate covers use at least six cross-group pairs within distance two.
    cross = 1+12*12+comb(12,2)**2
    unique = 1-Fraction(240*cross, 6*n)
    lower = (upper*unique.numerator+unique.denominator-1)//unique.denominator
    return dict(centers_per_assignment=hist, quartet=int(quartet), partitions=partitions,
                unique_fraction_lower=str(unique), lower=lower, upper=upper,
                log2_range=[log2(lower), log2(upper)])


def transcripts(mode, length=28):
    # A and X are the prior and current forward permission bits. Y is the reverse bit.
    states = Counter({(0, 4, (0,)):1})
    seen = set(states)
    for _ in range(length-1):
        step = Counter()
        for (u,v,possible), multiplicity in states.items():
            outcomes = defaultdict(set)
            for a,x,y in product(possible, (0,1), (0,1)):
                delta = [4]
                if x:
                    delta.append(5-v)
                if a and y:
                    delta.append(8-u-v)
                z = min(delta) if mode == 'optimal' else delta[-1]
                outcomes[z].add(x)
            for z, flags in outcomes.items():
                step[v,z,tuple(sorted(flags))] += multiplicity
        if set(step) <= seen:
            stable = True
        else:
            stable = False
        seen.update(step)
        states = step
    return sum(states.values()), sorted(seen), stable


def information():
    counts = family()
    summaries = {}
    for law in ('optimal', 'suffix'):
        cap, states, fixed = transcripts(law)
        assert fixed and all(1 <= v <= 4 for _,v,_ in states)
        n = 0
        while cap**n < counts['lower']:
            n += 1
        summaries[law] = dict(max_reply_vectors=cap, state_closure=states, minimum_purchases=n+2)
    return dict(family=counts, transcripts=summaries,
                prices={m:price(m) for m in (14,16,17,23,32,64,67)}, masked=mask_example())


def goals(g):
    r = Random(200000+g)
    for i in range(128):
        bank = GLYPHS if i < 64 else r.sample(GLYPHS,8)
        yield [bank[r.randrange(len(bank))] for _ in range(44)]


def test_goals():
    # Only the differential through identical public worlds and goals uses claim modules.
    from phrases import host, port
    for n in range(33):
        assert price(n) == port.prices(n)
    out = []
    for g in range(438800,438808):
        x = list(goals(g))
        assert x == host.goals(g)
        m, key, sign, groups = fixture(g)
        candidate = policy_word(m)
        costs = [quote((v,m,1), candidate) for v in ('optimal','suffix')]
        assert costs == [[4,1,3,2],[4,1,3,4]]
        cases = {}
        for k, env in zip(ABCDE, rules(m, key, sign)):
            assert env == host.install(g,k)
            h = Counter()
            same = final = sub = iid = 0
            witness = None
            first = None
            for j, u in enumerate(x):
                y = quote(env, u)
                assert y == host.evaluate(env,u)
                h.update(y)
                straight = y.count(4*env[2])
                same += int(straight == 44)
                final += int(sum(y) == 176*env[2])
                if j < 64:
                    iid += straight
                else:
                    sub += straight
                if first is None:
                    first = (j,0,y[0])
                if witness is None:
                    witness = next(([first, (j,t,v)] for t,v in enumerate(y) if v != first[2]), None)
            cases[k] = dict(counts={str(a):n for a,n in h.items()}, min_error=5632-max(h.values()),
                            line_error=5632-iid-sub, iid_hits=iid, subset_hits=sub, full_words=same,
                            terminal=final, collision=witness)
        part, explanation = aliases(m)
        out.append(dict(g=g, shortest_policy_word=candidate, signed_key=sign*key, covers=part,
                        centers=explanation, quartet_centers=[len(centers([m[i] for i in block]))
                        for block,_ in groups], scores=cases))
    return out


if __name__ == '__main__':
    if __package__:
        from .phrase_limits import audit
    else:
        from phrase_limits import audit
    print(json.dumps(dict(bounds=information(), synthetic=audit(), groups=test_goals()), sort_keys=True, separators=(',', ':')))
