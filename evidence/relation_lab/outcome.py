"""Reconstruct predictions and trace every RHS substitution to a donor."""
from audit import predicate
from compare import pairs
from panel import freeze,digest,entries
from host import family,test,opening,passive,check
from synth import compile_graph
from bundle import unpack
from collections import Counter,defaultdict
import json

def recalc(g,i,j,c,d):
    # Independent linear substitution, then drop dominated disjuncts.
    nodes=set()
    for clause in g:
        terms=set()
        for v in clause:
            check(v[j]==0)
            w=tuple(v[i]*c if k==i else v[i]*d if k==j else z for k,z in enumerate(v))
            if (not any(z>0 for z in w[:-1]) and sum(w)<0 or
                    not any(z<0 for z in w[:-1]) and sum(w)>0):break
            terms.add(w if next(z for z in w if z)>0 else tuple(-z for z in w))
        else:nodes.add(frozenset(terms))
    return tuple(sorted(tuple(sorted(a)) for a in nodes if not any(b<a for b in nodes)))

def one(r,item):
    seed,kind=r['seed'],r['task']
    twins=family(kind,seed)
    f=twins[item['side']]
    w,bill=opening(twins,seed+28000)
    check(r['screen']==bill)
    arms=item['arms']
    late=passive(seed+80001,16,[tuple(x) for a in arms.values() for x in a['x'][:16]])
    for m,a in arms.items():
        x=list(map(tuple,a['x']))
        check(x[:8]==w and x[16:]==late and list(map(f,x))==a['y'] and len(set(x))==32)
        for i,e in enumerate(a['events']):
            check(tuple(e['x'])==x[i+8])
            for g,b,inv in zip(e['two'],e['bits'],e['orientation'],strict=True):
                check(predicate(freeze(g),tuple(e['x']))^inv==b)
        for h in [a['initial'],*a['log'],a['late']]:
            z=freeze(h['g'])
            check(h['depth']==len(h['trace']))
            for parent,i,j,c,d in h['trace']:
                parent=freeze(parent)
                check(recalc(parent,i,j,c,d)==z)
                z=parent
            check(z in initial)
            b=h['bill']
            check(h['support']==len(initial)+b.get('proposed',0)-b.get('duplicate',0)-b.get('invalid',0))
    q,y,calls=test(f,seed+36000)
    a,b,t=pairs(f,seed+41000) if kind not in ('product','inverse') else ([],[],0)
    check(item['calls']==calls and t==item['diagnosticCalls'])
    def signature(x):
        return tuple((x+(1,)).index(v) for v in x+(1,))
    check(all(signature(u)==signature(v) for u,v in zip(a[::2],a[1::2],strict=True)))
    live=arms['live']
    for name,mode,n,h,op in list(entries(arms))+[('initialFixed','live',8,live['startFixed'],'live')]:
        g=freeze(h['g'])
        samples=arms[mode]
        votes=[Counter(),Counter()]
        def judge(x):return predicate(g,tuple(x),op=='cut')
        for x,z in zip(samples['x'][:n],samples['y'][:n],strict=True):votes[judge(x)][z]+=1
        head=[int(v[1]>v[0]) for v in votes]
        misses=[head[judge(x)]!=z for x,z in zip(q+a,y+b,strict=True)]
        mask=sum(k<<i for i,k in enumerate(misses))
        sha=digest(compile_graph(g,op))
        if name==mode+str(n):check(sha==samples['lock'])
        correct=sum(not (l or u) for l,u in zip(misses[128::2],misses[129::2],strict=True))
        check(item['scores'][name]==[128-sum(misses[:128]),head,hex(mask),sha,correct])
    return len(a)//2

def report(records):
    from rewrite import Prior
    global initial
    initial=set(Prior().first)
    counts=Counter()
    tests=Counter()
    hits=defaultdict(Counter)
    twins=defaultdict(Counter)
    changes=defaultdict(Counter)
    total=0
    for r in records:
        k=r['task']
        for item in r['pair']:
            tests[k]+=one(r,item)
            counts[k]+=1
            for name,v in item['scores'].items():
                hits[name][k]+=v[0]
                twins[name][k]+=v[4]
                total+=1
            a=item['arms']['live']
            lock=a['log'][-1]
            changes[k].update(depth=lock['depth'],grown=int(lock['depth']>0),
                changed=int(a['initial']['g']!=lock['g']),zero=int(lock['loss']==0),
                distinct=sum(v['bits'][0]!=v['bits'][1] for v in a['events']),
                rows=lock['bill']['graphRows'],proposals=lock['bill']['proposed'],support=lock['support'])
    print('regraded',total,'sides',dict(counts),'pairs',dict(tests))
    for name in hits:print(name,*(hits[name][k] for k in counts),'|',*(twins[name][k] for k in counts))
    for k,c in changes.items():print(k,dict(c))
if __name__=='__main__':
    import sys
    report(list(map(json.loads,unpack(sys.argv[1]).splitlines())))
