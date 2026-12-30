from photo_check import direct,canonical,source
from photo import examples,process
import json,sys
from collections import Counter

def values(path,x):
    a=set(range(256))
    for op,j in reversed(path):
        z=x[j]
        a={(min(z,b),max(z,b),abs(z-b),min(255,z+b),max(0,z-b),(z+b)//2,max(0,b-z))[op] for b in a}
    return a

def mask(arr):
    i=int.from_bytes(bytes.fromhex(arr),'big')
    return {j for j in range(256) if i&(1<<(255-j))}

def main():
    cases=list(map(json.loads,open('second.jsonl')))
    assert [r['i'] for r in cases]==[i for i in range(4050,4056) for j in range(2)]
    stats=Counter()
    agree=Counter()
    cost=Counter()
    support=Counter()
    attempts=Counter()
    count=Counter()
    errors=Counter()
    paid=Counter()
    cuts=Counter()
    for row in cases:
        i,s=row['i'],row['side']
        origin=source(i,s)
        q=examples(i)[-1]
        truth=process(i,s,q)
        locks=row['locks'].copy()
        for arm in ['active','uniform','passive']:
            stages=row[arm]
            a='live' if arm=='active' else arm
            locks[a]=stages[-1]
            cost[a]+=sum(e['cpu']+e.get('offer',{}).get('cpu',0.) for e in stages)
            attempts[a]+=sum(e['first']['leaf_checks']+e['last'].get('checks',0) for e in stages)
            assert len(stages)==3
            for e in stages[:-1]:
                event=e['offer']
                X=event['x']
                assert e['y']==[direct(origin,x) for x in X]
                if event['indices']!=[0,1,2,3]:paid[a]+=1
                if 'support' not in event:
                    assert a=='passive' or not e['solutions'] and not [p for p in e['retained'] if len(p)>=2]
                    continue
                if not e['solutions']:support[a]+=1
                for j,(word,y) in enumerate(zip(X,e['y'])):
                    H=[values(path,word) for path in event['partials']]
                    H.extend([{direct(g,word)} for g in e['solutions']])
                    assert H==[mask(p[j]) for p in event['support']]
                    count[a]+=len(H)
                    errors[a]+=not any(y in h for h in H)
                    cuts[a]+=sum(y not in h for h in H)
        for a,g in row['locks'].items():
            cost[a]+=g['cpu']
            attempts[a]+=g['first']['leaf_checks']+g['last'].get('checks',0)
        if not s:prior=row['active'][0]['offer']
        else:assert row['active'][0]['offer']['x']==prior['x'] and row['active'][0]['offer']['support']==prior['support']
        for a,v in row['grades'].items():
            g=locks.get(a,locks['live'])['chosen']
            if a=='cut' and type(g)!=int:g=g[1]
            correct=sum(direct(g,x)==y for x,y in zip(q,truth))
            assert v==[correct,correct]
            stats[a]+=correct
            agree[a]+=canonical(g)==canonical(origin)
        print(i,s,'live passive original fresh mass full',*[row['grades'][k][0] for k in ('live','passive','original','fresh','mass','full')],
            'same fresh',locks['live']['chosen']==locks['fresh']['chosen'])
    print('arm exact /3072 structural /12 CPU leaves')
    for k in stats:print(k,stats[k],agree[k],round(cost[k],4),attempts[k])
    print('nondefault batches',dict(paid),'batches with no solution but forecasts',dict(support))
    print('supports checked',dict(count),'refuted',dict(cuts),'outcomes missed by all',dict(errors))
if __name__=='__main__':main()
