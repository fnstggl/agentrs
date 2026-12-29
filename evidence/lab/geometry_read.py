"""Check all stored choices without importing the editor or its execution engine."""
from itertools import product
import sys,json
from random import Random
from collections import Counter


def visit(graph,w):
    s=0
    for a in w:
        s=graph[s][a]
    return s


def check(groups):
    assert [g['group'] for g in groups]==list(range(8))
    n=0
    for g in groups:
        assert len(g['rows'])==48
        for i,z in enumerate(g['rows']):
            j=('novel','keep','relabel').index(z['kind'])
            assert i//16==j and z['side']==i%2
            seed=931000000+10000*g['group']+100*j+(i%16)//2
            assert z['seed']==seed
            r=Random(seed)
            a,b,c,d=r.sample(range(4),4)
            label=r.randint(1,3)
            def truth(w):
                s=False
                for u in w:
                    s=(u==a) if not s else (j==0 and z['side']==1 and u==b)
                return label if s else 0
            initial=[(a,),(a,a),(a,c),(a,d),(b,),(c,),(d,),(b,c)]
            offers=[(c,d),(a,b)]
            r.shuffle(offers)
            action=max(range(3),key=z['logits'].__getitem__)
            paid=tuple(z['selected']) if z['selected'] else None
            assert paid==(None if action==2 else offers[action])
            if paid:
                assert z['reply']==[truth(paid[:t]) for t in range(len(paid)+1)]
            starts=initial+[paid or initial[0]]
            possible=list(product(range(4),repeat=3))
            starts+=r.sample([w for w in possible if w[:2]!=(a,b) and w[1:]!=(a,b)],7)
            starts+=r.sample([w for w in possible if w not in starts],16)
            graph=json.loads(z['geometry'])
            for k in (16,32):
                cnt=[Counter() for _ in graph]
                for w in starts[:k]:
                    for t in range(len(w)+1):
                        cnt[visit(graph,w[:t])][truth(w[:t])]+=1
                labels=[max(range(4),key=lambda v:row[v]) for row in cnt]
                exam=list(product(range(4),repeat=4))
                live=sum(labels[visit(graph,w)]==truth(w) for w in exam)/256
                row=z[str(k)]
                assert row['live']==live==row['restart']==row['restore']
                if j==0:
                    old=sum(labels[0]==truth(w) for w in exam)/256
                    assert row['edge']==old
                n+=1
    return n


if __name__=='__main__':
    with open(sys.argv[1]) as f:
        print(check(list(map(json.loads,f))),'fresh fits and restart ties verified')
