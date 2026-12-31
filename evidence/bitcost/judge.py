"""Separate execution, fresh two-parameter fit and pilot witnesses. No solver."""
import sys
import numpy as np
from lab.bitcost import build,execute,refit
from .collect import read,archive,measure
from . import host
from work.route import require,digest,canonical


def budget(c):
    return c['cpu']<=15 and c['kib']<=4194304


def evaluate(raw,x,y,w,target):
    a = execute(raw,x+w)
    h = refit(a[:len(x)],y)
    p = h[0]+a[len(x):]*h[1]
    d = np.abs(p-target)
    return dict(sha=digest(raw.encode()),values=a.tolist(),head=h.tolist(),pred=p.tolist(),
                hits=int(sum(d<=.8)),absolute=float(sum(d)))


def witness(s):
    group = s['groups'][0]
    hit = next(i for i in range(1,36) if s['groups'][i]==group)
    miss = next(i for i in range(1,36) if s['groups'][i]!=group)
    pair = [[3,8],[4,4]]
    test = [[7,16*i+14] for i in (hit,miss)]
    long = [q+[16*miss]*16 for q in pair]
    base = build('Raw',[0]*36,0).dump()
    require(all(len(set(execute(base,a)))==1 for a in (pair,test,long)),'collision')
    proof = {}
    for k in host.LAWS[3:]:
        alt = dict(s,law=k)
        vals = [host.encode(alt,w) for w in pair+test+long]
        expected = [12,8,14,16,28,24] if k=='Delta' else [10,14,8,16,26,30]
        require(vals==expected,'delayed price')
        prices = [host.clean(alt,w) for w in pair+test+long]
        require(all(abs(a-b)>1.6 for a,b in zip(prices[::2],prices[1::2])),'separation')
        proof[k] = dict(values=vals,prices=prices)
    return dict(pair=pair,test=test,long=long,outcomes=proof)


def oracle(t):
    g,k = t['g'],t['k']
    x,y = t['data']['x'],t['data']['y']
    s = host.site(g,k)
    w = host.goals(g)
    require(len({tuple(z) for z in w})==128 and all(len(z)>10 for z in w),'held')
    target = [host.clean(s,z) for z in w]
    model = build(k,s['groups'],s['level'])
    raw = model.dump()
    z = execute(raw,x+w)
    require(z.tolist()==[host.encode(s,line) for line in x+w],'reference')
    exact = s['sign']*(s['fee']+s['unit']*z[32:])
    require(np.array_equal(exact,target) and np.min(abs(exact+target))>.8,'sentinels')
    neg = build(k,[(5*v+1)%6 for v in s['groups']],s['level']).dump()
    require(np.array_equal(execute(neg,x+w),z),'group relabeling')
    scored = {str(n):evaluate(raw,x[:n],y[:n],w,target) for n in (1,2,4,8,16,32)}
    return dict(caps=scored,proof=witness(s) if k in host.LAWS[3:] else None,target=target,
                goal_sha=digest(canonical(w)),exact=128,wrong=0,ops=len(model.ops),
                cells=len(model.initial),bytes=len(raw))


def raw_model(m):
    p = build(m['kind'],m['v'],m['level'])
    raw = p.dump()
    require(len(raw)==m['bytes'] and digest(raw.encode())==m['sha'],'export')
    return raw


def test(t,f):
    g,k = t['g'],t['k']
    x,y = t['data']['x'],t['data']['y']
    s = host.site(g,k)
    w = host.goals(g)
    target = [host.clean(s,z) for z in w]
    caps = {}
    for label,n,m in [('16',16,16),('frozen',16,32),('cold',32,32)]:
        part = f['caps'][str(n)]
        require(part['sha']==digest(canonical([x[:n],y[:n]])),'wrong purchases')
        ok = budget(t['cost']) and budget(part['cost'])
        results = {}
        for name,a in part['models'].items():
            raw = raw_model(a)
            q = evaluate(raw,x[:m],y[:m],w,target)
            if label=='frozen':
                require(q['sha']==caps['16'][name]['sha'],'changed bytes')
            results[name] = dict(**q,eligible=ok,credit=q['hits'] if ok else 0)
        caps[label] = results
    return dict(caps=caps)


def run(a,b):
    tapes = read('tapes',b)
    fits = None if a=='oracle' else read(a,b)
    def unit(g,k):
        t = tapes[g,k]
        out,c = measure(oracle,t) if fits is None else measure(test,t,fits[g,k])
        return dict(g=g,k=k,cost=c,**out)
    archive('grade-'+a,b,unit)


if __name__=='__main__':
    run(*sys.argv[1:])
