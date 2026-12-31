"""Separate execution, fresh two-parameter fit and pilot witnesses. No solver."""
import sys
import numpy as np
from lab.makespan import build,execute,refit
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
                hits=int(sum(d<=.45)),absolute=float(sum(d)))


def witness(s):
    pairs = s['pairs']
    disjoint = next(((i,j) for i,a in enumerate(pairs) for j,b in enumerate(pairs)
                     if not set(a)&set(b)),None)
    chain = next(((i,j) for i,(a,b) in enumerate(pairs) for j,(c,d) in enumerate(pairs)
                  if b==c and a!=d),None)
    if disjoint is None:
        return dict(disjoint=None,chain=chain)
    u,v = [8*t+7 for t in disjoint]
    short = [[u,u],[u,v]]
    long = [[u]*14,[u]*7+[v]*7]
    serial = build('Serial',[[0,1]]*24,0).dump()
    require(all(len(set(execute(serial,w)))==1 for w in (short,long)),'collision')
    out = {}
    for k in host.LAWS[3:]:
        alt = dict(s,law=k)
        z = [host.total(alt,q) for q in short+long]
        require(z==([32,16,224,112] if k=='Coupled' else [24,16,120,64]),'repair')
        out[k] = z
    order = None
    if chain is not None:
        a,b = [8*t+7 for t in chain]
        order = {k:[host.total(dict(s,law=k),q) for q in ([a,b],[b,a])] for k in host.LAWS[3:]}
        require(order==dict(Coupled=[32,32],Handoff=[32,16]),'direction')
    return dict(short=short,long=long,disjoint=disjoint,chain=chain,values=out,order=order)


def oracle(t):
    g,k = t['g'],t['k']
    x,y = t['data']['x'],t['data']['y']
    s = host.site(g,k)
    w = host.goals(g)
    require(len({tuple(z) for z in w})==128 and all(len(z)>10 for z in w),'held')
    target = [host.clean(s,z) for z in w]
    model = build(k,s['pairs'],s['bit'])
    raw = model.dump()
    z = execute(raw,x+w)
    require(z.tolist()==[host.total(s,line) for line in x+w],'reference')
    exact = s['sign']*(s['offset']+s['rate']*z[32:])
    require(np.array_equal(exact,target) and np.min(abs(exact+target))>.8,'sentinels')
    neg = build(k,[[(3*v+1)%8 for v in a] for a in s['pairs']],s['bit']).dump()
    require(np.array_equal(execute(neg,x+w),z),'machine relabeling')
    scored = {str(n):evaluate(raw,x[:n],y[:n],w,target) for n in (1,2,4,8,16,32)}
    return dict(caps=scored,proof=witness(s) if k in host.LAWS[3:] else None,target=target,
                goal_sha=digest(canonical(w)),exact=128,wrong=0,ops=len(model.ops),
                cells=len(model.initial),bytes=len(raw))


def raw_model(m):
    p = build(m['kind'],m['v'],m['bit'])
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
