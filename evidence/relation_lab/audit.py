"""Second implementation: integer sums, Boolean clauses, no calls to learner search."""
import json
from collections import Counter,defaultdict
from bundle import unpack
from panel import entries,digest,freeze
from host import family,opening,passive,test,check
from synth import compile_graph

def predicate(g,x,cut=False):
    t=x+(1,)
    broken=sorted({a for clause in g for a in clause},key=lambda a:(-sum(map(abs,a)),a))[0] if cut and g else None
    def true(a):
        positive=[v for v,s in zip(t,a) if s>0]
        negative=[v for v,s in zip(t,a) if s<0]
        if a==broken:
            if len(positive)>1:positive.pop()
            elif len(negative)>1:negative.pop()
            else:return True
        return sum(positive)==sum(negative)
    return int(any(all(true(a) for a in clause) for clause in g))

def ceiling(q,y):
    bins=defaultdict(Counter)
    for row,label in zip(q,y,strict=True):
        ids={}
        pattern=tuple(ids.setdefault(v,len(ids)) for v in (1,)+row)
        bins[pattern][label]+=1
    return sum(max(c.values()) for c in bins.values())

def audit(r,verify_buys=True):
    twins=family(r['task'],r['seed'])
    start,b=opening(twins,r['seed']+28000)
    check(b==r['screen'])
    for item in r['pair']:
        arms=item['arms']
        f=twins[item['side']]
        late=passive(r['seed']+80001,16,[tuple(x) for a in arms.values() for x in a['x'][:16]])
        q,y,calls=test(f,r['seed']+36000)
        check(calls==item['calls'])
        for name,a in arms.items():
            w=list(map(tuple,a['x']))
            check(w[:8]==start and w[16:]==late and len(set(w))==32)
            check(a['y']==list(map(f,w)))
            if not verify_buys:continue
            labels=list(a['y'][:8])
            for i,e in enumerate(a['events']):
                check(tuple(e['x'])==w[8+i] and e['choice']<e['count'])
                inv=(a['initial'] if not i else a['log'][i-1])['inv']
                possible={0,1} if name=='blind' and i else {inv}
                for raw,t in zip(e['two'],e['bits'],strict=True):
                    g=freeze(raw)
                    bins=[Counter(),Counter()]
                    for x,u in zip(w,labels):bins[predicate(g,x)][u]+=1
                    z=predicate(g,w[8+i])
                    def outcome(flip):
                        head=[int(c[1^flip]>c[flip]) for c in bins]
                        return (z if head[0]==head[1] else head[z])^flip
                    possible={v for v in possible if outcome(v)==t}
                    check(possible)
                labels.append(e['bits'][0] if name=='blind' else a['y'][8+i])
        rows={}
        for name,mode,n,entry,edit in entries(arms):
            g=freeze(entry['g'])
            raw=compile_graph(g,edit)
            if name in (mode+'16',mode+'32'):check(digest(raw)==arms[mode]['lock'])
            bins=[Counter(),Counter()]
            a=arms[mode]
            for x,z in zip(a['x'][:n],a['y'][:n],strict=True):
                bins[predicate(g,tuple(x),edit=='cut')][z]+=1
            head=[int(c[1]>c[0]) for c in bins]
            mask=sum((head[predicate(g,x,edit=='cut')]!=u)<<j for j,(x,u) in enumerate(zip(q,y,strict=True)))
            check([len(q)-mask.bit_count(),head,hex(mask),digest(raw)]==item['scores'][name])
            rows[name]=len(q)-mask.bit_count()
        check(set(rows)==set(item['scores']))
        rows['equalityCeiling']=ceiling(q,y)
        yield rows

def show(records,verify_buys=True):
    sums=defaultdict(Counter)
    counts=Counter()
    for r in records:
        for row in audit(r,verify_buys):
            k=r['task']
            counts[k]+=1
            sums[k].update(row)
    print('totals',dict(counts))
    for metric in next(iter(sums.values())):
        print(metric,*(s[metric] for s in sums.values()))
if __name__=='__main__':
    import sys
    records=list(map(json.loads,unpack(sys.argv[1]).splitlines()))
    show(records)
