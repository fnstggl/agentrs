"""Choose informative questions over all supported installations."""
from random import Random
import numpy as np
from .population import votes,posterior
from work.route import canonical,digest,require


def menu(n):
    r = Random(754829+n)
    a = [[2*j+1] for j in range(10)]+[[2*j,2*j+1] for j in range(10)]
    a += [[2*j+1,2*j] for j in range(10)]
    for _ in range(74):
        a.append([r.randrange(20) for _ in range(r.randint(2,8))])
    for _ in range(76):
        a.append([2*j+r.randrange(2) for j in r.sample(range(10),8)])
    for _ in range(76):
        support = r.sample(range(10),r.randint(2,4))
        a.append([2*r.choice(support)+r.randrange(2) for j in range(8)])
    return a


def entropy(p):
    q = np.clip(p,1e-16,1-1e-16)
    return -q*np.log2(q)-(1-q)*np.log2(1-q)


def design(x,y):
    words = menu(len(x))
    a = votes(x+words)
    m,c,t = posterior(a[:len(x)],np.array(y)^y[0])
    h = a[len(x):].astype(float)
    prior = h@m
    divided = 4.5*(prior-((h@c)*h).sum(1))
    require(divided.min()>=-1.e-10 and divided.max()<=1+1.e-10,'divided')
    gain = entropy(prior)-entropy(1/3)*divided
    require(gain.min()>=-1.e-10,'information')
    i,j = np.argsort(-gain.round(12),kind='stable')[:2]
    forecast = 1-prior if y[0] else prior
    return words[i],dict(n=len(x),offers=digest(canonical(words)),state=t,
              top=int(i),second=int(j),gain=float(gain[i]),gap=float(gain[i]-gain[j]),
              forecasts=forecast.tolist(),divided=divided.tolist(),count=len(words),
              unique=len(set(map(tuple,words))))


def probe(ask):
    x,y,ev = [[]],[ask([])],[dict(opening=True)]
    while len(x)<32:
        w,e = design(x,y)
        ev.append(e)
        x.append(w)
        y.append(ask(w))
    return dict(x=x,y=y,events=ev,work=dict(probes=len(x),ranked=sum(e['count'] for e in ev[1:]),
          tested=sum((e['count']+e['n'])*241 for e in ev[1:]),
          triples=sum(e['state']['triples'] for e in ev[1:])))
