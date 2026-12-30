"""Scorer-only sensor simulator. No learner imports or syntax labels on the port."""
from random import Random
from itertools import permutations

KINDS = ('latch','reset','keep','relabel')


def offers(seed, step):
    rng = Random(133703 + seed*100+step)
    # Match terminal input in pairs, change the preceding trajectory.
    words = []
    for _ in range(16):
        terminal = rng.randrange(64)
        for _ in range(2):
            words.append([rng.randrange(64) for _ in range(7)] + [terminal])
    return words


def wiring(group,side,recipient):
    # Same tape for both structural mechanisms, no ID or seed on the port.
    # Disjoint assignments by entire ordered binding.
    triples = [p for p in permutations(range(1,6),3) if p[0]<p[1]]
    Random(49911).shuffle(triples)
    u,v,g = triples[(group*2+side)%30]
    if recipient:
        u,v,g = (x-1 for x in (g,v,u))
    return u,v,g,5 if recipient else 0


class Device:
    def __init__(self,group,kind,side,recipient=False):
        self.key = wiring(group,side,recipient)
        self.group,self.kind,self.side = group,kind,side
        self.recipient = recipient
        self.flip = int(recipient) ^ int(kind=='relabel')

    def answer(self,word):
        a,b,c,d = self.key
        high = lambda x, j: bool(x & (1<<j))
        present = high(word[-1],d)
        previous = word[:-1]
        if self.kind=='latch':
            active = next((high(x,a)!=high(x,b) for x in reversed(previous) if high(x,c)),False)
        elif self.kind=='reset':
            last = max((i for i,x in enumerate(previous) if high(x,c)),default=-1)
            active = sum(high(x,a) and high(x,b) for x in previous[last+1:])%2
        else:
            active = False
        return int(present != active) ^ self.flip

    def initial(self):
        r = Random(51600+self.group)
        words = [[r.choice([0,63]) for _ in range(7)]+[63*(j%2)] for j in range(8)]
        return [(x,self.answer(x)) for x in words]

    def witness(self):
        a,b,c,_ = self.key
        event = (1<<a) | (1<<(c if self.kind=='latch' else b))
        return [0]*8,[0]*6+[event,0]

    def reference(self):
        # Only for a privileged representability check.
        return (*self.key,0,0,0) if self.kind=='latch' else (*self.key,1,1,0)

    def test(self):
        r = Random(741239+10*self.group+int(self.recipient))
        p = .34 if self.recipient else .5
        words = [[sum((r.random()<p)<<i for i in range(6)) for _ in range(12)] for _ in range(128)]
        if len(set(map(tuple,words)))!=128:
            raise ValueError('duplicate')
        return words
