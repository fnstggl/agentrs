"""Blind schedules. No installation or judge imports."""
from random import Random
from .interface import PAIRS, OPEN


def design(name):
    x = list(map(list,OPEN))
    rng = Random({'blind':365100,'cover':365101,'mixed':365102}[name])
    bank = list(PAIRS)
    if name=='cover':
        rng.shuffle(bank)

    def subset(k):
        return sum(1<<j for j in rng.sample(range(16),k))

    for i in range(30):
        if name=='cover':
            w = [v for e in bank[4*i:4*i+4] for v in (e,0)]
        elif name=='blind' or i%3==1:
            last = 0
            w = []
            for _ in range(8):
                last ^= subset(3)
                w.append(last)
        elif i%3==0:
            w = [1<<j for j in rng.sample(range(16),8)]
        else:
            w = [v for _ in range(4) for v in (subset(4),0)]
        x.append(w)
    return x
