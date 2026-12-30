"""Direct scoring, fresh binary refits and product verification against a carry recurrence."""
import json,sys
from collections import deque,Counter
from random import Random
from .world import oracle,sample,KINDS
from .algebra import request

def require(ok):
    if not ok:raise ValueError('bad record')

def prove(graph,head,seed):
    rng=Random(f'suffix/device/{seed}')
    keys=rng.sample(range(4),4)
    p,q=rng.choice([(u,v) for u in range(2,10) for v in range(2,10) if u!=v])
    todo=deque([(0,0,())])
    seen={(0,0)}
    while todo:
        state,carry,w=todo.popleft()
        for a,x in enumerate(keys):
            # Exactly one digit extracted, remaining higher digits carry on.
            h,b=divmod(carry+p*(x%2)+q*(x//2),2)
            u,j=graph[state][a]
            if head[u]!=b:return dict(equal=False,witness=w+(a,))
            if (j,h) not in seen:
                seen.add((j,h));todo.append((j,h,w+(a,)))
    return dict(equal=True,pairs=len(seen))

def stream(g,w):
    s=0
    for a in w:
        f,s=g[s][a]
        yield f

def verify(r):
    seed,kind=r['seed'],r['kind']
    host=oracle(seed,kind)
    goals=sample(seed,36,128,'held')
    truth=[host(w) for w in goals]
    common=None
    results={}
    for arm in ('live','passive','broken'):
        d=r['arms'][arm]
        info={}
        data=[(tuple(w),tuple(y)) for w,y in d['paid']]
        require(len(data)==len(set(w for w,y in data))==32 and all(host(w)==y for w,y in data))
        if common is None:common=data[:8]
        require(common==data[:8])
        at=8
        for i,step in enumerate(d['log']):
            asked,event=request(data[:at],i,arm=='broken')
            if not asked:
                require(step['reason']=='stop')
                break
            subset=data[at:at+2]
            require([w for w,_ in subset]==asked and step['forecasts']==event['forecasts'])
            require(step['answers']==[list(y) for _,y in subset])
            require(step['words']==[list(w) for w,_ in subset])
            at+=2
        if arm!='passive':require(at==d['issued'])
        require(d['graphs']['16']['held']==d['graphs']['32']['held'])
        for n in ('16','32'):
            for name,g in d['graphs'][n].items():
                s=d['scores'][n][name]
                counts=[[0,0],[0,0]]
                for w,y in data[:int(n)]:
                    for u,v in zip(stream(g,w),y,strict=True):counts[u][v]+=1
                head=[int(j>i) for i,j in counts]
                require(head==s['head'] and counts==s['counts'])
                answers=[tuple(head[u] for u in stream(g,w)) for w in goals]
                require(s['final']==sum(a[-1]==b[-1] for a,b in zip(answers,truth)))
                require(s['whole']==sum(a==b for a,b in zip(answers,truth)))
                require(s['bits_right']==sum(x==y for a,b in zip(answers,truth) for x,y in zip(a,b)))
                if kind=='integer':info[n+name]=prove(g,head,seed)
        results[arm]=info
    return results

def report(rows):
    require([(r['seed'],r['kind']) for r in rows]==[(i,k) for i in range(3100,3108) for k in KINDS])
    final={'cases':len(rows),'receipts':{},'exact':{},'fits':0}
    evidence=[verify(r) for r in rows]
    for kind in KINDS:
        group=[r for r in rows if r['kind']==kind]
        for arm in ('live','broken','passive'):
            g=[r['arms'][arm] for r in group]
            out={'issued':[a['issued'] for a in g], 'operations':[a['stats'][0]['operation'] for a in g],
                 'paid_checks':sum(len(a['log']) for a in g),
                 'disproofs':sum(t.get('disproved',False) for a in g for t in a['log'])}
            for n in ('16','32'):
                out[n]={}
                for name in g[0]['scores'][n]:
                    final['fits']+=len(g)
                    out[n][name]={k:sum(a['scores'][n][name][k] for a in g) for k in ('final','whole','bits_right')}
            final['receipts'][kind+'/'+arm]=out
    for r,t in zip(rows,evidence):
        if r['kind']=='integer':final['exact'][r['seed']]=t
    return final

if __name__=='__main__':
    with open(sys.argv[1]) as f:print(json.dumps(report(list(map(json.loads,f))),indent=1))
