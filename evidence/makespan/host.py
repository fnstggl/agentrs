"""The instrument uses reservation logs, never the deployed program interpreter."""
from random import Random
from .interface import validate,opening

LAWS = ('Serial','Invert','Lane','Coupled','Handoff')


def site(g,k):
    if k not in LAWS:
        raise ValueError('law')
    rng = Random(g)
    pairs = [rng.sample(range(8),2) for _ in range(24)]
    bit = rng.randint(0,4)
    offset,rate = rng.uniform(10,18),rng.uniform(1,1.25)
    sign = 1-2*rng.getrandbits(1)
    return dict(law=k,pairs=pairs,bit=bit if k=='Lane' else 0,offset=offset,rate=rate,
                sign={'Serial':1,'Invert':-1}.get(k,sign))


def reservations(s,word):
    validate(word,20)
    books = [[] for _ in range(8)]
    def end(k):
        return books[k][-1][2] if books[k] else 0
    for t,token in enumerate(word):
        j = token//8
        d = 1+token%8
        if s['law'] in LAWS[:3]:
            u = (j>>s['bit'])&1 if s['law']=='Lane' else 0
            start = end(u)
            books[u].append((t,start,start+2*d))
        else:
            u,v = s['pairs'][j]
            if s['law']=='Coupled':
                start = max(end(u),end(v))
                for r in (u,v):
                    books[r].append((t,start,start+2*d))
            else:
                first = end(u)
                books[u].append((t,first,first+d))
                second = max(end(v),first+d)
                books[v].append((t,second,second+d))
    return books


def total(s,w):
    return max((a[-1][2] for a in reservations(s,w) if a),default=0)


def clean(s,w):
    return s['sign']*(s['offset']+s['rate']*total(s,w))


def sensor(g,k):
    s = site(g,k)
    r = Random(g+300000)
    n = 0
    def ask(w):
        nonlocal n
        validate(w)
        if n>=32 or (n<2 and w!=opening()[n]):
            raise ValueError('quota')
        n+=1
        return clean(s,w)+r.gauss(0,.09)
    return ask


def goals(g):
    r = Random(g+800000)
    return [[r.randrange(192) for _ in range(r.randint(14,20))] for _ in range(128)]
