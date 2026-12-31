"""Synthetic assembly bench. No solvers, code generation or application priors."""
from itertools import product
from random import Random
from .interface import validate

LAWS = ('Plain', 'Reverse', 'Rewire', 'Mesh', 'Stop')
POSITIONS = list(product((0, 1), repeat=4))


def world(g, k):
    if k not in LAWS:
        raise ValueError(k)
    r = Random(g)
    gear = [r.getrandbits(1) for _ in range(5)]
    block = [r.randrange(4) for _ in range(5)]
    f, m = r.choice((1,3,5)), r.choice((1,3,5))
    flip = r.getrandbits(1)
    if 341200 <= g < 341208:
        # Recipient rates and display change deterministically from the paired donor.
        _, _, _, f, m, flip = world(g-1000, k)
        f, m, flip = (f+2)%6, (m+2)%6, 1-flip
    elif k in ('Plain', 'Reverse'):
        flip = int(k=='Reverse')
    return k, gear, block, f, m, flip


def fits(world, word):
    k, gear, block = world[:3]
    possible = POSITIONS
    for t in word:
        if t < 8:
            i, b = divmod(t, 2)
            if k=='Rewire' and b and i:
                i = i%3 + 1
            possible = [p for p in possible if p[i] == b]
        elif k in ('Mesh', 'Stop'):
            part, pos = divmod(t-8, 16)
            i, j = divmod(pos, 4)
            if k=='Mesh':
                possible = [p for p in possible if p[i]^p[j] == gear[part]]
            else:
                possible = [p for p in possible if 2*p[i]+p[j] != block[part]]
        if not possible:
            return False
    return True


def rate(world, word):
    p = 20-world[4] if fits(world, word) else world[3]
    return 20-p if world[5] else p


def sensor(g, k):
    env = world(g, k)
    random = Random(g+100000)
    n = 0

    def ask(word):
        nonlocal n
        validate(word)
        if n >= 32:
            raise ValueError('budget exceeded')
        n += 1
        return int(random.random() < rate(env, word)/20)
    return ask


def goals(g, banned):
    rng = Random(g+200000)
    used = set()

    def next_word(i, exclude):
        while True:
            size = rng.randint(3,6) if i < 128 else rng.randint(7,10)
            w = [2*j + rng.getrandbits(1) for j in rng.sample(range(4),rng.randrange(3))]
            while len(w) < size:
                k = rng.randrange(5)
                a,b = rng.sample(range(4),2)
                w.append(8+16*k+4*a+b)
            rng.shuffle(w)
            key = tuple(w)
            if key not in used and key not in exclude:
                used.add(key)
                return w
    initial = [next_word(i, set()) for i in range(256)]
    excluded = [i for i,w in enumerate(initial) if tuple(w) in banned]
    x = initial.copy()
    for i in excluded:
        x[i] = next_word(i, banned)
    return initial, x, excluded
