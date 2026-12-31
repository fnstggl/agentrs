"""Separate execution, fresh two-parameter fit and pilot witnesses. No solver."""
import sys
import numpy as np
from lab.pulse import build,execute,refit,routes
from .collect import read,archive,measure
from .design import reversals
from . import host
from work.route import require,digest,canonical


def budget(c):
    return c['cpu']<=15 and c['kib']<=4194304


def evaluate(raw,x,y,w,target):
    a = execute(raw,x+w)
    h = refit(a[:len(x)],y)
    p = h[0]+a[len(x):]*(h[1]/1024)
    d = np.abs(p-target)
    return dict(sha=digest(raw.encode()),values=a.tolist(),head=h.tolist(),pred=p.tolist(),
                hits=int(sum(d<=.75)),absolute=float(sum(d)))


def witness(s):
    short = reversals()
    long = [[0,16]*6,[0]+[48]*11]
    initial = build('Plain',[8]*8+[24]*8).dump()
    require(len(set(execute(initial,short)))==len(set(execute(initial,long)))==1,'collision')
    proof = {}
    for k in host.LAWS[3:]:
        alt = dict(s,law=k)
        vals = [host.energy(alt,w) for w in short+long]
        factors = [37,2,45,2] if k=='Follow' else [10,37,12,45]
        require(vals==[q*alt['channels'][0]**2 for q in factors],'memory')
        p = [host.clean(alt,w) for w in short+long]
        require(abs(p[0]-p[1])>1.5 and abs(p[2]-p[3])>1.5,'price separation')
        proof[k] = dict(values=vals,clean=p)
    return dict(short=short,long=long,models=proof)


def oracle(t):
    g,k = t['g'],t['k']
    x,y = t['data']['x'],t['data']['y']
    s = host.site(g,k)
    w = host.goals(g)
    require(len({tuple(z) for z in w})==128 and all(len(z)>10 for z in w),'held')
    target = [host.clean(s,z) for z in w]
    model = build(k,s['channels'])
    raw = model.dump()
    z = execute(raw,x+w)
    require(z.tolist()==[host.energy(s,line) for line in x+w],'reference')
    exact = s['sign']*(s['offset']+s['scale']*(z[32:]/1024))
    require(np.array_equal(exact,target) and np.min(abs(exact+target))>.75,'sentinels')
    neg = build(k,[-v for v in s['channels']]).dump()
    require(np.array_equal(execute(neg,x+w),z),'reversal')
    scored = {str(n):evaluate(raw,x[:n],y[:n],w,target) for n in (1,2,4,8,16,32)}
    return dict(caps=scored,proof=witness(s) if k in host.LAWS[3:] else None,target=target,
                goal_sha=digest(canonical(w)),exact=128,wrong=0,ops=len(model.ops),
                cells=len(model.initial),bytes=len(raw))


def raw_model(m):
    if 'reads' in m:
        p = routes(m['reads'],m['writes'],m['v'],m['edit'])
    else:
        p = build(m['kind'],m['v'])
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
