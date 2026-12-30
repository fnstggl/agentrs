"""Exact bounds for the reach of a four-press experiment. No pilot inputs."""
from collections import Counter,defaultdict
from fractions import Fraction
from math import comb
import json


def check(f):
    if not f:
        raise ValueError("ambiguity certificate")


def mass():
    # State (s,d): old exposed sources, then currently reached sources.
    law={(0,1):Fraction(1)}
    sizes=[]
    for _ in range(4):
        after=defaultdict(Fraction)
        for (s,d),weight in law.items():
            f=d-s
            volume=comb(8-s,f)**3
            check(weight>0)
            for k in range(9-d):
                choices=comb(8-d,k)*sum((-1)**(k-j)*comb(k,j)*comb(f+j,f)**3 for j in range(k+1))
                check(choices>=0)
                if choices:
                    after[d,d+k]+=weight*Fraction(choices,volume)
        law=after
        check(sum(law.values())==1)
        sizes.append([str(sum(w for (s,d),w in law.items() if d==x)) for x in range(1,9)])
    miss=Fraction()
    fifth=Fraction()
    for (s,d),w in law.items():
        r=8-s
        if r>=2 and d>s:
            miss+=w
            loss=Fraction(sum(comb(r,j)*min(j,r-j) for j in range(r+1)),r*2**r)
            fifth+=w*Fraction(d-s,3**4)*loss
    check(miss==Fraction(88519,2150400))
    return dict(frontier=sizes,ambiguous=str(miss),whole_loss_min=str(fifth),
                final_loss_min=str(fifth*Fraction(2,3)**7))


def transitions(kind,maps):
    # Within the fixtures button 1 is special, button 2 is the trigger,
    # and old mark zero controls a load reaction.
    output=[]
    for value in range(512 if kind=="memory" else 256):
        u=value&255
        latch=value>>8
        row=[]
        for x,mapping in enumerate(maps):
            if x==1 and ((kind=="memory" and latch) or (kind=="load" and u&1)):
                mapping=tuple(mapping.index(j) for j in range(8))
            v=sum(((u>>j)&1)<<i for i,j in enumerate(mapping))
            row.append(v+256*(latch^int(kind=="memory" and x==2)))
        output.append(row)
    return output


def compare(first,second,u,w):
    # Count all loads and words by merging equal pairs of joint states.
    l,r=transitions(*first),transitions(*second)
    dist=Counter({(i,i):1 for i in range(256)})
    wrong=[]
    for n in range(1,13):
        after=Counter()
        for (a,b),number in dist.items():
            for x in range(3):
                after[l[a][x],r[b][x]]+=number
        check(sum(after.values())==256*3**n)
        wrong.append(sum(v for (a,b),v in after.items() if (a^b)&1))
        dist=after
    check(wrong[:4]==[0]*4 and wrong[-1]>0 and len(w)==12)
    def trace(g):
        state=u
        reply=[]
        for x in w:
            state=g[state][x]
            reply.append(state&1)
        return reply
    a,b=trace(l),trace(r)
    check(a[-1]!=b[-1])
    return dict(disagreements=wrong,mask=u,presses=w,left=a,right=b)


def run():
    shift=(1,2,3,4,5,6,7,0)
    changed=(1,2,3,4,5,7,6,0)
    high=(0,1,2,3,5,6,4,7)
    low=(1,2,0,3,4,5,6,7)
    stay=tuple(range(8))
    same=(shift,high,stay)
    plain,memory,load=[(k,same) for k in ("plain","memory","load")]
    latch=(2,1,0,0,0,0)+(2,)*6
    old=(1,0,0,0,0)+(2,)*7
    pairs={
        "plain_memory":compare(plain,memory,32,latch),
        "plain_load":compare(plain,load,33,old),
        "memory_load":compare(memory,load,32,latch)}
    for k in ("plain","memory","load"):
        pairs[k]=compare((k,(shift,low,stay)),(k,(changed,low,stay)),16,(0,)*12)
    return dict(probability=mass(),legal=256*3**4,journeys=256*3**12,pairs=pairs)


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
