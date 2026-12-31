"""Bound mean score for schedules using a fixed 28 keys at lock."""
import json
from math import sqrt,log
from random import Random


def word(r):
    x=[]
    for _ in range(56):
        k=r.randrange(48)
        lag=r.randint(1,7)
        if r.randrange(5)==0 and lag<=len(x):
            k=x[-lag]
        x.append(k)
    return x


def both(x,layout):
    count=[0]*49
    count[0]=1
    a=b=u=v=0
    for k in x:
        j=layout[k]
        u=(u+j//7)%7
        v=(v+j)%7
        pos=7*u+v
        a=2*a+(count[pos]>0)
        b=2*b+count[pos]%2
        count[pos]+=1
    return a,b


def sample(n=32768,seed=308921654):
    r=Random(seed)
    pairs=[0,0]
    old=list(range(1,49))
    for _ in range(n):
        r.shuffle(old)
        rest=old[28:]
        r.shuffle(rest)
        x=word(r)
        a=both(x,old)
        b=both(x,old[:28]+rest)
        for i in range(2):
            d=(a[i]^b[i]).bit_count()
            pairs[i]+=min(d,56-d)
    # Paired differences folded about one half are in [0, 1/2].
    margin=sqrt(log(40)/(8*n))
    report={}
    for name,total in zip(('Paint','Toggle'),pairs):
        mean=total/(n*56)
        report[name]=dict(folded_bits=total,mean=mean,
                          upper_mean_score_95=min(1,1-(mean-margin)/2))
    return dict(seed=seed,world_pairs=n,simultaneous_margin=margin,laws=report)


if __name__=='__main__':
    print(json.dumps(sample(),sort_keys=True,separators=(',',':')))
