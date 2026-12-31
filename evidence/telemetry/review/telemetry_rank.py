"""Exact single-edge rank by intersections of time-index masks."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from math import log
if __package__:
    from . import telemetry_source as s
else:
    import telemetry_source as s


@lru_cache(8192)
def evidence(n,k,active,hits):
    counts=(n-k-active+hits,k-hits,active-hits,hits)
    odds=0
    for lo,hi in s.HEADS:
        scale=1
        for amount,base in zip(counts,(100-lo,lo,100-hi,hi)):
            scale*=base**amount
        odds+=scale
    return odds


def single(x,y):
    n=8*len(x)
    observed=sum(v<<j for j,v in enumerate(s.flatten(y)))
    changes=[0]*16
    seen=0
    for word in x:
        old=0
        for frame in word:
            delta=frame^old
            for j in range(16):
                if delta>>j&1:
                    changes[j]|=1<<seen
            old=frame
            seen+=1
    odds=[]
    for i,j in combinations(range(16),2):
        z=changes[i]&changes[j]
        odds.append(evidence(n,observed.bit_count(),z.bit_count(),(z&observed).bit_count()))
    best=max(odds)
    return s.PAIRS[odds.index(best)],odds.count(best),log(best)-n*log(100)


def base(tape,programs):
    site=s.instance(tape['g'],tape['k'])
    check=s.require
    check(set(programs)=={'start','oracle','single','single-cold'},'baseline arms')
    ref=programs['oracle']
    check(ref['posted'] is site.posted and ref['edges']==list(site.edges)
          and ref['work']=={'privileged':True},'oracle')
    start=programs['start']
    check(start['posted'] is False and start['edges']==[3] and start['work']=={},'starting graph')
    summary=Counter()
    for name,n in (('single',16),('single-cold',32)):
        top,count,score=single(tape['x'][:n],tape['y'][:n])
        choice=programs[name]
        check(choice['posted'] is False and choice['edges']==[top],
              f'unsigned search mismatch {name} {tape["g"]} {tape["k"]}')
        work=choice['work']
        check(work['pairs']==120 and work['heads']==2160 and abs(work['best']-score)<1e-10,'profile')
        check(count==work['tied'],'evidence tie count')
        summary['catalog_evaluations']+=120
        summary['head_evaluations']+=2160
        summary['top_ties']+=int(count>1)
        summary['fits']+=1
    return summary
