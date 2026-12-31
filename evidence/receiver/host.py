"""Local patch receiver. Membership facts are derived from immutable event records."""
from random import Random

KINDS = ('keep','invert','route','latch','recheck')
TEMPLATES = (
    ((1,2,3,4,2),(0,0,1,3)),
    ((1,2,3,2,4,2),(0,0,1,3)),
    ((4,1,2,3,2,4,3,4),(0,0,1,2)),
    ((1,2,3,4,2,5,3,6,4,2),(0,0,0,1,4,3))
)


def require(ok):
    if not ok:
        raise ValueError('invalid patch history')


def pack(i,parent,metadata,bit):
    require(all(type(c) is int for c in (i,parent,metadata,bit)))
    require(0<=parent<i<=6 and 0<=metadata<32 and 0<=bit<2)
    return ((7*i+parent)*32+metadata)*2+bit


def unpack(x):
    require(type(x) is int and 0<=x<3136)
    rel,a = divmod(x,64)
    i,p = divmod(rel,7)
    require(0<=p<i<=6)
    return i,p,a>>1,a&1


def accepts(rule,p,q):
    prior = format(p,'05b')
    patch = format(q,'05b')
    features = [prior[0]==patch[0],prior[1]==patch[1]]
    for j in (2,3,4):
        features += [int(prior[j]),int(patch[j])]
    return any(features[i]==b and features[j]==c for i,b,j,c in rule)


def trace(model,word):
    mode,approve,renew = model
    require(type(word) is list and 1<=len(word)<=10)
    records = {0:(None,0,0)}
    commits = [0]
    pending,denied = set(),set()
    result = []
    for token in word:
        i,parent,m,v = unpack(token)
        require(records.setdefault(i,(parent,m,v))==(parent,m,v))
        if i not in commits and i not in denied and parent in commits:
            current = commits[-1]
            prev = records[current][1]
            if parent==current:
                commits.append(i)
            elif mode in ('linear','route'):
                denied.add(i)
            elif i in pending and mode=='recheck' and not accepts(renew,prev,m):
                denied.add(i)
            elif accepts(approve,prev,m):
                commits.append(i)
            elif i in pending or accepts(renew,prev,m):
                pending.add(i)
            else:
                denied.add(i)
        last = commits[-1]
        _,meta,z = records[last]
        if last and mode=='route' and not (meta&2):
            z ^= 1
        result.append(z)
    return result


def rule(rng):
    ix = rng.sample(range(8),6)
    terms = [(j,rng.randrange(2)) for j in ix]
    return sorted([u for pair in sorted(terms[j:j+2]) for u in pair] for j in (0,2,4))


def reference(g,k):
    require(type(g) is int and g>=0 and k in KINDS)
    rng = Random(18196350+g)
    a,d = rule(rng),rule(rng)
    flag = rng.randrange(2)
    if k=='route':
        return ['route',[],[]],flag
    if k in ('keep','invert'):
        return ['linear',[],[]],int(k=='invert')
    return [k,a,d],flag


def device(model,flag):
    n = 0
    def buy(word):
        nonlocal n
        require(n<32 and 1<=len(word)<=4)
        if n<2:
            require(word==[pack(1,0,2 if n==0 else 0,1)])
        scored = trace(model,word)[-1]^flag
        n += 1
        return scored
    return buy


def port(g,k):
    return device(*reference(g,k))


def answers(g,k,x):
    m,flag = reference(g,k)
    return [trace(m,q)[-1]^flag for q in x]


def goals(g):
    rng = Random(18296350+g)
    words = []
    for order,parents in TEMPLATES:
        for _ in range(64):
            events = [pack(i,p,rng.randrange(32),rng.randrange(2)) for i,p in enumerate(parents,1)]
            words.append([events[i-1] for i in order])
    return words
