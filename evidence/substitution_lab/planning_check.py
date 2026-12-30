"""Post-hoc work comparison on committed forecasts. Never queries a target."""
from .diagnostic_test import donors
from .bindings import catalog,table,predict
from collections import Counter,deque
from random import Random
from time import process_time_ns as clock
import sys,json

def equal(g,h):
    seen={(0,0)}
    todo=deque(seen)
    while todo:
        i,j=todo.popleft()
        for (a,p),(b,q) in zip(g[i],h[j],strict=True):
            if a!=b:return False
            if (p,q) not in seen:seen.add((p,q));todo.append((p,q))
    return True

def test(commit,baseline):
    models=[catalog(d) for d in donors()]
    bank=[table(models,a) for a in commit['support']]
    weights=[k[2] for k in commit['support']]
    offer=commit['offer']
    assert baseline['before']==commit['prefix']
    assert offer['predictions']==[predict(g,offer['word']) for g in bank]
    groups=[next(j for j,h in enumerate(bank) if equal(g,h)) for g in bank]
    def score(w):
        mass=Counter()
        best={}
        outputs=Counter()
        for j,(g,m) in enumerate(zip(bank,weights)):
            y=tuple(predict(g,w))
            outputs[y]+=m
            mass[y,groups[j]]+=m
            k=best.get(y)
            if k is None or weights[k]<m:best[y]=j
        v=sum(weights)**2-sum(x**2 for x in outputs.values())
        success=sum(mass[y,groups[j]] for y,j in best.items())
        return dict(word=w,value=v,classes=len(outputs),success_mass=success)
    source=score(baseline['word'])
    plan=score(offer['word'])
    assert source['value']==baseline['value'] and plan['value']==offer['utility']
    per=len(bank)*len(offer['word'])
    n=offer['counts']['transitions']//per
    out=[]
    start=clock()
    for seed in range(32):
        rng=Random(f'counterfactual/random/{seed}')
        offers=(tuple(rng.randrange(6) for _ in range(12)) for _ in range(n))
        winner=max(map(score,offers),key=lambda x:x['value'])
        out.append(winner)
    return dict(source=source,plan=plan,total_mass=sum(weights),class_count=len(set(groups)),
                n=n,transitions=per*n,random=out,total_ns=clock()-start)

if __name__=='__main__':
    with open(sys.argv[1]) as f:commit=json.load(f)
    with open(sys.argv[2]) as f:
        row=next(r for r in map(json.loads,f) if r.get('seed')==211 and r['kind']=='csv')
    print(json.dumps(test(commit,row['story']['events'][-1]),indent=1))
