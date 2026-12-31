"""Isolated D01 reloads. No search invoked for scoring."""
import sys
import json
from .acquire import restart, path, measure
from .host import source, goals, effects, charges
from lab.aliases import build, execute, fit
from work.route import digest, canonical, require

DEADLINES = (('16',16,16),('frozen',16,32),('cold',32,32))


def bits(v):
    return ''.join(map(str,v))


def grade(raw,x,y,words,target,fail=False):
    # A fresh evaluation per requested deployment. Ignore padded suffix.
    a = execute(raw,x+words)
    paid,z = a[:len(x)],a[len(x):]
    head = fit(paid,y)
    err = int(sum(paid!=y))
    correct = int(sum((z^head)==target))
    return dict(hits=0 if fail else correct,extra=correct,head=head,err=err,
                paid=bits(paid),z=bits(z),hash=digest(raw.encode()),fail=fail)


def over(d):
    return d['cpu']>60 or d['kib']>4194304


def evaluate(inp,out):
    g,k = inp['g'],inp['k']
    tape = inp['data']
    words = goals(g)
    spec = source(g,k)
    target = [effects(spec,w)[1] for w in words]
    oracle = build(k,spec[1] if k in ('Subscribe','Share') else []).dump()
    arms = {}
    for label,a,n in DEADLINES:
        frozen = out['caps'][str(a)]
        x,y = tape['x'][:n],tape['y'][:n]
        require(frozen['prefix']==digest(canonical([x[:a],y[:a]])),'prefix')
        require(tape['prices'][str(n)]==charges(x),'bill')
        for name,raw in {**frozen['raw'],'oracle':oracle}.items():
            fail = over(inp['cost']) or (over(frozen['cost']) and name!='oracle')
            r = grade(raw,x,y,words,target,fail)
            if name!='oracle':
                require(r['hash']==frozen['programs'][name],'changed export')
            if name in frozen['work']['blind']['errors'] and a==n:
                require(r['err']==frozen['work']['blind']['errors'][name],'library error')
            if name=='profile' and a==n:
                require(min(r['err'],n-r['err'])==frozen['work']['profile'],'profile')
            if name=='posterior' and a==n:
                require(r['head']==frozen['work']['reverse'],'fitted polarity')
            arms.setdefault(name,{})[label] = r
    for v in arms.values():
        require(v['16']['hash']==v['frozen']['hash'] and v['16']['z']==v['frozen']['z'],'freeze')
    return arms


def score_unit(buyer,g,k):
    inp,out = [json.loads(path(stage,buyer,g,k).read_bytes()) for stage in ('tapes','fits')]
    arms,cost = measure(evaluate,inp,out)
    return dict(g=g,k=k,buyer=buyer,arms=arms,cost=cost)


if __name__=='__main__':
    restart('scores',sys.argv[1],score_unit)
