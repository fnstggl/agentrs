"""The integer-set domain: every operation against its definition, and search accounting."""
import numpy as np

from swm2.sl import nums as N

S = lambda *k: sum(1 << i for i in k)
rng = np.random.default_rng(0)


def rand(p):
    return N.num(np.concatenate([[False], rng.random(N.M) < p]))


def test_operations_match_their_definitions():
    for p, q in ((0.02, 0.3), (0.2, 0.05), (0.6, 0.01)):
        s, t = rand(p), rand(q)
        A, B, U = set(N.members(s)), set(N.members(t)), range(1, N.M + 1)
        got = {k: set(N.members(f(s, t))) for k, f in N.BI.items()} | {k: set(N.members(f(s))) for k, f in N.UN.items()}
        a = sorted(A)
        dv = lambda n: sum(n % d == 0 for d in A if d <= n)
        want = {"and": A & B, "or": A | B, "plus": {x + y for x in A for y in B}, "minus": {x - y for x in A for y in B}, "times": {x * y for x in A for y in B},
                "at": {a[i - 1] for i in B if i <= len(a)}, "ndiv": {n for n in U if dv(n) in B}, "not": set(U) - A, "up": {x + 1 for x in A}, "down": {x - 1 for x in A},
                "sq": {x * x for x in A}, "sqrt": {n for n in U if n * n in A}, "twosum": {x + y for x in A for y in A}, "twoprod": {x * y for x in A for y in A},
                "mult": {x * k for x in A for k in range(1, N.M // x + 1)}, "dsum": {n for n in U if sum(map(int, str(n))) in A}, "drev": {n for n in U if int(str(n)[::-1]) in A},
                "dall": {n for n in U if all(int(d) in A for d in str(n))}, "dany": {n for n in U if any(int(d) in A for d in str(n))}, "bits": {n for n in U if bin(n).count("1") in A}}
        for k, w in want.items():
            assert got[k] == {x for x in w if 1 <= x <= N.M}, k


def test_primes_are_expressible_but_not_given():
    p = N.value(("ndiv", ("all",), ("2",)), N.View(), {})
    assert N.members(p)[:10] == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
    assert N.value(("r1",), N.View(), {"r1": ("ndiv", ("all",), ("2",))}) == p and p not in N.ATOMS.values()


def test_search_counts_every_rule_and_stops_on_a_hit():
    seen = []
    n, stop = N.search([N.View()], N.costs(N.INNATE, {}), {}, 500, lambda e, v, ev: seen.append(v) and False)
    assert n == 500 and not stop and len(set(seen)) == len(seen)
    n, stop = N.search([N.View()], N.costs(N.INNATE, {}), {}, 5000, lambda e, v, ev: v[0] == S(4))
    assert stop and n < 5000
