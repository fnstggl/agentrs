"""Fresh-word Monte Carlo in a known frame. Diagnostic estimates only."""
import json
from random import Random
from math import sqrt,log

def extension(i):
    return i|(i.bit_count()%2)<<6


def word(r):
    x=[]
    for j in range(56):
        u=r.randrange(64)
        lag=r.randrange(1,7)
        x.append(x[-lag] if r.randrange(10)<3 and lag<=j else extension(u))
    return x


def transcript(x):
    old=rep=x[0]
    reps=[rep]*7
    for y in x[1:]:
        hit=(rep^y).bit_count()<=2
        if not hit:
            rep=y
        joins=0
        for j,v in enumerate(reps):
            if (v^y).bit_count()<=2:
                joins+=1
                m=(v&y)|(old&y)|(v&old)
                reps[j]=m^((m.bit_count()&1)<<j)
            else:
                reps[j]=y
        yield int(hit),joins
        old=y


def report(n=16384):
    seed=678205073
    r=Random(seed)
    k=h=0
    for _ in range(n):
        for a,q in transcript(word(r)):
            k+=min(q,7-q)
            h+=7-q if a else q
    # Two two-sided Hoeffding intervals for independent scripts.
    margin=sqrt(log(80)/(2*n))
    old=[sum((1-min(t,6)/20)*(22-min(rank,t))/64 for t in range(1,56))/56
         for rank in (1,2)]
    return dict(seed=seed,scripts=n,lags_error_lower=old,
                anchor_on_consensus=h/(56*7*n),omitted_bayes=k/(56*7*n),
                equal_law_bayes=h/(56*14*n),
                margins95=[margin,margin*3/7,margin/2])


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,separators=(',',':')))
