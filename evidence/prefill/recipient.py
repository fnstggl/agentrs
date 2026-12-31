"""Fresh legal form instances with a public slot interface for frozen fragments."""
from random import Random
from infix.host import word,require
from lab.prefill import probe
from .host import NEUTRAL,reference,draw,device,output,KINDS

FAMILIES = ('shared','misleading')


def roles(g):
    rng = Random(17396350+g)
    return rng.sample(range(21),21),rng.sample(range(21),21)


def interface(g):
    w,r = roles(g)
    return [w[:14],r[:7]]


def instance(g,k,family):
    require(k in KINDS and family in FAMILIES)
    donor,sign = reference(g,k)
    if donor[0]=='flat':
        return ['flat',1+donor[1]%6 if k=='route' else 0,[],[]],not sign
    if family=='misleading':
        x,y,_,_ = draw(Random(17596350+g))
    else:
        rng = Random(17496350+g)
        while True:
            x = donor[2][:14]+[rng.randrange(7) for _ in range(7)]
            if len(set(x))==7:
                break
        y = donor[3][:7]
        rest = [j for j in range(7) for _ in range(3-y.count(j))]
        rng.shuffle(rest)
        y = y+rest
    w,r = [None]*21,[None]*21
    iw,ir = roles(g)
    for j in range(21):
        w[iw[j]],r[ir[j]] = x[j],y[j]
    return [k,0,w,r],not sign


def port(g,k,family):
    return device(*instance(g,k,family))


def questions(g):
    rng = Random(17696350+g)
    q = [[1],[1,12]]
    for b in rng.sample(range(21),6):
        w = rng.sample(range(21),3)
        v = (2,4,6) if b%7==5 else (1,2,4)
        q.append(probe(list(zip(w,v)),b))
    return q


def goals(g,family):
    rng = Random((17796350 if family=='shared' else 17896350)+g)
    q = []
    for n in (5,7,9,10):
        for _ in range(32):
            head = word(rng.randrange(7),*((rng.randrange(21),rng.randrange(7)) for _ in range(n)))
            b = rng.randrange(21)
            q.append(head+[NEUTRAL[b%7],154+b])
    return q


def answers(g,k,family,words):
    model,rev = instance(g,k,family)
    z = [output(model,w) for w in words]
    return [6-v for v in z] if rev else z
