"""Partial linkage witnesses on unrelated synthetic fixtures. No fitting or grading."""
from collections import Counter
from itertools import product
from random import Random
import json
if __package__:
    from .test_structured import apply,fixture,reply,validate
    from . import structured as s
else:
    from test_structured import apply,fixture,reply,validate
    import structured as s


def bounds(x,y):
    """Intersect possible link sets per question under globally possible rules."""
    laws = {'last','total'}
    possibilities = []
    for word,z in zip(x[2:],y[2:],strict=True):
        if y[0]==5:
            z=6-z
        reader=word[-1]-154
        ops = [(token//7-1,token%7) for token in word[1:-2]]
        keys=sorted(set(b for b,_ in ops))
        answers = {}
        for bits in product((False,True),repeat=len(keys)):
            hit={b for b,ok in zip(keys,bits,strict=True) if ok}
            values=[v for b,v in ops if b in hit]
            for mode,v in (('last',values[-1] if values else 0),('total',min(6,sum(values)))):
                if apply(reader%7,word[-2],v)==z:
                    answers.setdefault(mode,[]).append(hit)
        possibilities.append((reader,answers))
        laws.intersection_update(answers)
    if not laws:
        raise ValueError('no surviving mode')
    components=[{i} for i in range(42)]
    for r,answers in possibilities:
        common=set.intersection(*(a for mode in laws for a in answers[mode]))
        for b in common:
            both=components[b+21]|components[r]
            for v in both:
                components[v]=both
    pairs={(r,b) for r in range(21) for b in range(21) if b+21 in components[r]}
    return pairs,laws


def run():
    rng=Random(137294860)
    reports = {}
    for _ in range(256):
        w,r=fixture(rng)
        flip=bool(rng.randrange(2))
        for mode in ('last','total'):
            for strategy in ('fixed','active'):
                if strategy=='fixed':
                    x=s.schedule()
                    y=[reply(w,r,mode,a,flip) for a in x]
                else:
                    x,y,_=validate(w,r,mode,flip)
                stats=reports.setdefault(strategy+'-'+mode,Counter())
                for n in (16,32):
                    edges,laws=bounds(x[:n],y[:n])
                    if mode not in laws or any(r[i]!=w[j] for i,j in edges):
                        raise ValueError('unsupported witness')
                    stats['edges'+str(n)]+=len(edges)
                    stats['single_rule'+str(n)]+=int(len(laws)==1)
                stats.update(forms=1,resets=len(x),replies=len(y),packed=sum(map(len,x)),
                             defaults=30,keys=1+sum(len(a)-2 for a in x[2:]),
                             ratings=3+sum(len(a)-1 for a in x[2:]))
    return reports


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
