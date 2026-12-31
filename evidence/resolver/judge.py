"""Isolated fresh fits and goal scores. Integer units are sixths of a probability."""
import sys
import numpy as np
from lab.resolver import build,execute,refit
from .collect import read,archive,measure
from . import host
from work.route import require,digest,canonical


def budget(c):
    return c['cpu']<=15 and c['kib']<=4194304


def evaluate(raw,x,y,w,target):
    z = execute(raw,x+w)
    head = refit(x,y)
    p = z[len(x):]
    if head:
        p = 6-p
    err = abs(p-np.array(target))
    return dict(sha=digest(raw.encode()),values=z.tolist(),head=head,pred=p.tolist(),
                hits=int(sum(err<=1)),ss=int(err@err),quality=1-float(err@err)/(128*36))


def witness(s):
    keys = sum(s['sets'],[])
    a = next(i for i in range(10) if i not in keys)
    b = max(range(10),key=keys.count)
    u,v = [2*a+1,2*b],[2*a+1,2*b+1]
    joint = [[2*b],[2*b+1],[2*b,2*b+1]]
    words = [u,v]+joint
    long = [q+[2*a]*(12-len(q)) for q in words]
    orig = build([['Plain',[]]]*6).dump()
    z = execute(orig,words+long).tolist()
    require(z==[6,6,0,6,0]*2,'collision')
    results = {}
    for k in host.LAWS[3:]:
        alt = dict(s,law=k,reverse=0)
        vals = [host.target(alt,w) for w in words+long]
        r = keys.count(b)
        require(vals==[0,r,0,r,r if k=='Revise' else 0]*2,'joint')
        results[k] = vals
    return dict(unavailable=a,shared=b,count=r,words=words+long,prior=z,
                unsigned_thirds=results)


def oracle(t):
    g,k = t['g'],t['k']
    s,w = host.site(g,k),host.goals(g)
    x,y = t['data']['x'],t['data']['y']
    require(len({tuple(z) for z in w})==128 and all(12<=len(z)<=18 for z in w),'held')
    rules = ([['Plain',[]]]*6 if k in ('Plain','Flip') else
             [['Choose',s['sets'][0]]]*6 if k=='Solo' else
             [[k,v] for v in s['sets']]*2)
    p = build(rules)
    raw = p.dump()
    ref = [2*host.target(s,q) for q in x+w]
    signed = execute(raw,x+w)
    require((6-signed if s['reverse'] else signed).tolist()==ref,'reference')
    target = ref[len(x):]
    opposite = [6-v for v in target]
    require(min(abs(a-b) for a,b in zip(target,opposite))>=2,'reversal')
    scores = {str(n):evaluate(raw,x[:n],y[:n],w,target) for n in (1,2,4,8,16,32)}
    require(all(z['ss']==0 for z in scores.values()),'fresh head')
    return dict(caps=scores,proof=witness(s) if k in host.LAWS[3:] else None,
                goal_sha=digest(canonical(w)),rules=rules,target=target,opposite=opposite,
                wrong_ss=sum((a-b)**2 for a,b in zip(target,opposite)),
                nodes=len(p.ops),cells=len(p.initial),bytes=len(raw))


def raw_model(m):
    raw = build(m['rules']).dump() if 'rules' in m else m['raw']
    require(len(raw)==m['bytes'] and digest(raw.encode())==m['sha'],'export')
    return raw


def test(t,f):
    g,k = t['g'],t['k']
    x,y = t['data']['x'],t['data']['y']
    s,w = host.site(g,k),host.goals(g)
    target = [2*host.target(s,z) for z in w]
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
                require(q=={key:v for key,v in caps['16'][name].items()
                            if key in q and key!='values'}|{'values':q['values']},'frozen')
                require(q['values'][:16]+q['values'][32:]==caps['16'][name]['values'],'trace')
            results[name] = dict(**q,eligible=ok,credit=q['quality'] if ok else 0)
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
