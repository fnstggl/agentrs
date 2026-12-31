"""Human-supplied designs and numerical integration, independent of paid cases."""
from random import Random


def pair(k, i=0, j=1):
    assert 0 <= k < 5 and 0 <= i < 4 and 0 <= j < 4 and i != j
    return 8+16*k+4*i+j


def simple(k,b,reverse=False):
    # Hold a row or column fixed and require both values on its other axis.
    a,b1 = ((1,0),(2,0)) if reverse else ((0,1),(0,2))
    return [b,2,5,pair(k,*a),pair(k,*b1)]


def conflict(k):
    return [0,5,pair(k,0,1),pair(k,2,1)]


def random_words(seed, n, goal):
    rng = Random(seed)
    out = []
    for i in range(n):
        low, high = (7,10) if goal and i>=n//2 else (3,6)
        size = rng.randint(low,high)
        w = [2*a+rng.getrandbits(1) for a in rng.sample(range(4),rng.randrange(3))]
        for _ in range(size-len(w)):
            w.append(pair(rng.randrange(5),*rng.sample(range(4),2)))
        rng.shuffle(w)
        out.append(w)
    return out


def fixed(buyer):
    x = [[], [0,1]]
    if buyer == 'blind':
        return x + random_words(481724,30,False)
    if buyer == 'coverage':
        # Five parity checks and five row checks, plus a mode test,
        # a rewire test and two calibrations before the freeze.
        one = [[0,2,pair(k)] for k in range(5)] + [simple(k,0) for k in range(5)]
        two = [simple(k,b,r) for k in range(5) for b,r in
               ((1,False),(0,True),(1,True))]
        return x + one + [conflict(0),[3,4],[],[0,1]] + two + [conflict(1)]
    raise ValueError(buyer)


def proposals():
    words = [[],[0,1],[3,4]]
    for k in range(5):
        words.append(conflict(k))
        for b in (0,1):
            for j in (0,1):
                words.append(simple(k,b,bool(j)))
                words.append([b,2+j,pair(k)])
    words.extend(random_words(387190,384,False))
    return words
