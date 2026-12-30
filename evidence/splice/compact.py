"""Exact coordinate audit plus reloaded D01 traces. Stress inputs only."""
import hashlib
import json
import random
from lab.continuations import exact,Limit
from lab.polarity import compile_relation,read
from lab.graph import Program,check
from .review.polarity_check import rotating,responders,reg


def reverse(n):
    t=[j for i in range(n) for j in ((i+1)%n,1-i if i<2 else i,min(i,n-2))]
    return [(t,[1]+[0]*(n-1))]


def audit(family,c,q):
    a=len(c.emission)
    machine=Program.load(c.program().dump())
    check(machine.initial==c.initial)
    proofs=0
    heads=[]
    for t,y in family:
        def result(state,w):
            for x in w:
                state=t[a*state+x]
            return y[state]
        head=[None]*c.slots
        # Recover a decoding from reset behaviour, then prove the relation
        # for each coordinate separately. Literal rules may add new slots.
        def bind(tag,b):
            j=tag//2
            value=b^(tag&1)
            check(head[j] in (None,value))
            head[j]=value
        for tag,w in zip(c.initial,q,strict=True):
            bind(tag,result(0,w))
        for w,row in zip([(),*q],[c.emission,*c.update],strict=True):
            for x,k in enumerate(row):
                if k<0:
                    bind(-1-k,result(0,(x,)+w))
        check(None not in head)
        heads.append(head)
        states=[0]
        for s in states:
            values=[result(s,w) for w in q]
            for x in range(a):
                j=t[a*s+x]
                if j not in states:
                    states.append(j)
                for w,row in zip([(),*q],[c.emission,*c.update],strict=True):
                    k=row[x]
                    implied=read(-1-k,head) if k<0 else values[k//2]^(k&1)
                    check(implied==result(j,w))
                    proofs+=1
    columns={tuple(h[i]^b for h in heads) for i in range(c.slots) for b in (0,1)}
    check(len(columns)==2*c.slots)
    rng=random.Random(8120)
    steps=0
    digest=hashlib.sha256()
    for _ in range(32):
        z=machine.initial
        sources=[0]*len(family)
        for _ in range(128):
            x=rng.randrange(a)
            after,tag=machine.step(z,x)
            check((after,tag)==c.step(z,x))
            z=after
            digest.update(bytes([x,tag,*z]))
            for i,(t,y) in enumerate(family):
                sources[i]=t[a*sources[i]+x]
                check(read(tag,heads[i])==y[sources[i]])
            steps+=1
    return dict(equations=proofs,steps=steps,trace=digest.hexdigest(),
                program=hashlib.sha256(machine.dump().encode()).hexdigest())


def inspect(family):
    try:
        _,flat=compile_relation(3,family,state_cap=256)
    except Limit as e:
        flat=dict(e.seen,stop=e.kind)
    try:
        c,words,stats=exact(3,family)
    except Limit as e:
        stats=dict(e.seen,stop=e.kind)
    else:
        stats.update(audit(family,c,words))
    return dict(flat=flat,predictive=stats)


def run():
    records={'regression':inspect(responders(reg.fixture(12)[0]))}
    for n in range(3,17):
        records['addressed'+str(n)]=inspect(rotating(n))
        if n<=8 or n in (12,15,16):
            records['broadcast'+str(n)]=inspect(rotating(n,True))
    for n in range(2,9):
        records['reverse'+str(n)]=inspect(reverse(n))
    return records


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
