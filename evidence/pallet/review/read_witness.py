"""Finite synthetic contact and geometry checks, disjoint from development histories."""
from itertools import product
import json
import numpy as np
if __package__:
    from .read_world import BLOCK,BOTTOM,execute,lower,machine,require,scalar
else:
    from read_world import BLOCK,BOTTOM,execute,lower,machine,require,scalar


def exercise(spec,words):
    q=execute(machine(lower(spec)),spec,words)
    for w,z in zip(words,q):
        require([a for a,_,_ in scalar(spec,w)]==z.tolist())
    return q.tolist()


def hidden():
    rows=[BLOCK[:6]+[1,1],BLOCK[:6]+[1,2]]+[BLOCK[:6]+[1,1]]*9
    spec=[3,rows]
    x=[[q,8,8,8,8,p] for p in (30,34) for q in (14,24)]
    first=scalar(spec,x[0])[-2]
    second=scalar(spec,x[1])[-2]
    require(first[:2]==second[:2] and first[-1]!=second[-1])
    predictions=exercise(spec,x)
    require(predictions[0][:-1]==predictions[1][:-1])
    require([a[-1] for a in predictions]==[8,9,24,24])
    reverse=[3,[a[:6]+[3-a[6],3-a[7]] for a in rows]]
    require(exercise(reverse,x)==predictions)
    return dict(jobs=x,values=predictions)


def joint():
    x=[[10,20,8,8,8,8]]
    values=[]
    for t,b in product((3,4),(1,0)):
        a=[0,0,0,t,5,3,0,0]
        q=[b,2,0,4,4,4,0,0]
        values.append(exercise([2,[a,q]+[BLOCK]*9],x)[0])
    require([v[1] for v in values]==[7,7,7,8])
    require(len(set(v[0] for v in values))==1)
    return values


def limits():
    highest=[3,[[0,0,0,5,5,5,2,1]]*11]
    v=lower(highest)
    q=exercise(highest,[[10]*16])
    require(q[0]==list(range(5,96,6)))
    return dict(heights=q[0],nodes=v['nodes'],cells=v['cells'],charge=v['charge'])


def middle():
    # Enumerate every supplier top, both orientations, keys and overlap.
    count=changed=0
    for top in product((3,4,5),repeat=3):
        observable=(max(top[0],top[2])-top[1]==2 or top[1]-max(top[0],top[2])==2)
        for key in (1,2):
            a=[0]*3+list(top)+[1,key]
            words=[[14+r,20+q] for r in (0,1) for q in range(10)]
            y=[]
            for b in (1,2):
                profiles=[a,[0,b,0,4,4,4,1,1]]+[BLOCK[:6]+[1,1]]*9
                y.append(exercise([3,profiles],words))
            require((y[0]!=y[1])==observable)
            count+=1
            changed+=observable
    return dict(checks=count,distinguished=changed)


def isolate():
    # Unknown i is type 1. P=2 and Q=3 are known calibrated profiles.
    commands=[21,14,39,26,14,32]
    count=0
    for b,t,ki,ko,pk,qk in product(BOTTOM,product((3,4,5),repeat=3),
                                    (1,2),(1,2),(1,2),(1,2)):
        i=b+list(t)+[ki,ko]
        p=[2,1,0,5,3,3,2,pk]
        q=[1,2,0,5,4,4,qk,2]
        rows=[i,p,q]+[BLOCK[:6]+[1,1]]*8
        y=[a for a,_,_ in scalar([3,rows],commands)]
        lift=[v-z for v,z in zip(y,[5,max(t),5,5,max(t),5])]
        pi=lift[1]+b[0]-5
        iq=lift[2]-lift[1]-t[2]
        guessed=(pi,iq,5+pi+lift[3]-lift[4],lift[5]-lift[4]-iq)
        require(guessed==(int(pk!=ki),int(ko!=qk),b[1],t[1]))
        count+=1
    return dict(checks=count,commands=commands)


def check():
    return dict(delay=hidden(),two_edits=joint(),upper=limits(),middle=middle(),isolation=isolate())


if __name__=='__main__':
    print(json.dumps(check(),sort_keys=True,indent=2))
