"""Check channel optimization by enumerating noisy replies and future labels."""
from channel import plan
from packing import Program,fit,reply
from itertools import product
from collections import Counter
from math import prod,isclose
import json

def solve():
    fs=[[0,0,0,1,1],[0,0,1,1,1],[0,1,1,1,1]]
    bank=[Program(dict(initial=[],nodes=[['input'],['gather',0,v]],out=1)) for v in fs]
    # A deliberately contradictory history, impossible under perfect consistency.
    tape=[(0,0),(0,2),(4,1)]
    pay=[([i],y) for i,y in tape]
    goals=[[i] for i in range(5)]
    nxt=[1,3]
    offers=[None,1,2,3]
    est=plan(bank,pay,goals,[[i] for i in nxt],[[i] for i in offers[1:]],.001)
    def prob(x,y):return .7 if x==y else .15
    def vote(ys):return max(range(3),key=ys.count)
    def total(out,t):
        pred=[vote([y for a,y in t if out[a]==dest]) for dest in out]
        return sum(prob(p,q) for p,q in zip(pred,truth))/5
    # The three nested thresholds supply four distinct input signatures.
    # Restrict to the actual compiler family of all pairs of components.
    possible=set()
    for i,j in [(0,1),(0,2),(1,2)]:
        keys=list(zip(fs[i],fs[j]))
        for mapping in product(range(3),repeat=len(set(keys))):
            lookup=dict(zip(sorted(set(keys)),mapping))
            possible.add(tuple(lookup[k] for k in keys))
    tested=0
    for action,z in zip(offers,est['options'],strict=True):
        values=0
        for branch in z['branches']:
            y=branch['y']
            pairs=tape+([] if action is None else [(action,y)])
            vm=Program.load(branch['lock'])
            state=tuple(reply(vm,[j]) for j in range(5))
            assert state in possible
            scores=Counter()
            for truth in fs:
                weight=(1 if y is None else prob(truth[action],y))/3
                for future in product(range(3),repeat=len(nxt)):
                    p=prod(prob(truth[t],a) for t,a in zip(nxt,future))
                    for out in possible:
                        scores[out]+=weight*p*(total(out,pairs)+total(out,pairs+list(zip(nxt,future))))/2
            assert isclose(scores[state],max(scores.values()),abs_tol=1e-12)
            assert isclose(scores[state],branch['value']*branch['mass'],abs_tol=1e-12)
            values+=scores[state]
            tested+=1
        assert isclose(values,z['score'],abs_tol=1e-12)
        print(action,values)
    print('checked',tested,'optima',len(possible),'distinct maps')
if __name__=='__main__':solve()
