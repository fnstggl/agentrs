"""Local random version selection. No access to the inference path."""
from random import Random
from .interface import validate

LAWS = ('Plain','Flip','Solo','Choose','Revise')


def site(g,k):
    if k not in LAWS:
        raise ValueError('version')
    r = Random(g)
    sets = [sorted(r.sample(range(10),3)) for _ in range(3)]
    reverse = r.getrandbits(1)
    return dict(law=k,sets=sets,reverse={'Plain':0,'Flip':1}.get(k,reverse))


def reply(s,w,i):
    validate(w,18)
    k = s['law']
    if k in ('Plain','Flip'):
        t = w[0]%2 if w else 0
    else:
        support = s['sets'][0 if k=='Solo' else i]
        hits = [(j,b) for j,b in map(lambda a:divmod(a,2),w) if j in support]
        if hits:
            key,t = hits[0]
            if k=='Revise':
                t = [v for j,v in hits if j==key][-1]
        else:
            t = 0
    return t^s['reverse']


def target(s,w):
    return sum(reply(s,w,i) for i in range(3))


def sensor(g,k):
    s = site(g,k)
    r = Random(g+300000)
    n = 0
    def ask(w):
        nonlocal n
        validate(w)
        if n>=32 or (n==0 and w):
            raise ValueError('quota')
        n+=1
        return reply(s,w,r.randrange(3))
    return ask


def goals(g):
    r = Random(g+800000)
    return [[r.randrange(20) for _ in range(r.randint(12,18))] for _ in range(128)]
