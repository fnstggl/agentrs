"""Retrospective proof of a finite optimum for one logger grammar and fixed evidence."""
from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import combinations,product
from pathlib import Path
import math
from telemetry.review import telemetry_source as s, telemetry_vm as vm

ROOT=Path(s.__file__).resolve().parents[1]
MASKS=tuple((1<<i)|(1<<j) for i,j in combinations(range(16),2))
KEY='stable-cold'


@cache
def literal_pairs(delta):
    bits=[1<<b for b in range(16) if delta>>b&1]
    return frozenset(a+b for a,b in combinations(bits,2))


def clauses(frames,target,posted):
    """If all answers on [start,j] match, the difference at j is forced."""
    start=ref=0
    for j,(value,bit) in enumerate(zip(frames,target,strict=True)):
        yield start if posted else j,j,value^ref,bit
        if not posted or bit:
            ref=value
            start=j


def separate(intervals):
    """A disjoint family of contradictory windows demands distinct errors."""
    end=-1
    result=[]
    for a,b in sorted(intervals,key=lambda x:(x[1],-x[0])):
        if a>end:
            result.append((a,b))
            end=b
    return result


def obstructions(items):
    # Pair tests are monotone. No graph can accept a subset while rejecting
    # its superset. A positive mask of size zero or one is also impossible.
    quiet=[q for q in items if not q[3]]
    for i,j,u,t in items:
        if t:
            if u.bit_count()<2:
                yield i,j
            for a,b,v,_ in quiet:
                if u&v==u:
                    yield min(i,a),max(j,b)


def forcing(words,bits,posted,edges,universe=MASKS):
    extra=set(universe)-set(edges)
    witness=defaultdict(list)
    wrong=opp=inv=0
    for i,(w,y) in enumerate(zip(words,bits,strict=True)):
        # A quiet test bans a whole family of extra edges. A positive
        # test with just one true edge forces that edge in any subset.
        for lo,hi,delta,b in clauses(w,y,posted):
            pairs=literal_pairs(delta)
            hit=pairs.intersection(edges)
            s.require(bool(hit)==bool(b),'truth history')
            if b and len(hit)==1:
                witness[next(iter(hit))].append((i,lo,hi))
            if not b:
                for e in pairs.intersection(extra):
                    witness[e].append((i,lo,hi))
        opposite=[1-t for t in y]
        wrong+=len(separate(obstructions(list(clauses(w,y,not posted)))))
        inv+=len(separate(obstructions(list(clauses(w,opposite,posted)))))
        opp+=len(separate(obstructions(list(clauses(w,opposite,not posted)))))
    # Never count overlapping evidence within a trace. All declarations
    # of a given edge can be covered by this single pass in frame order.
    count={}
    for e in universe:
        by_word=defaultdict(list)
        for word,left,right in witness[e]:
            by_word[word].append((left,right))
        count[e]=sum(len(separate(row)) for row in by_word.values())
    full=sum(map(len,words))
    return dict(extra=min((count[e] for e in extra),default=full),
                missing=min(count[e] for e in edges),opposite_rule=wrong,
                complement_same_rule=inv,complement_opposite_rule=opp)


def bin_floor(total,small,lower):
    # Exact least sum of squares (unit target gap) across every two-bin
    # table with at least lower mistakes in each orientation.
    h=min(lower,small)
    s.require(0<small<=total//2 and lower>=0,'classes')
    return F(h*small,h+small)


def fitted(pair_output,raw):
    # All 18 choices have a common 100^256 denominator.
    hist=[[0,0],[0,0]]
    for c,y in zip(s.flatten(pair_output),s.flatten(raw),strict=True):
        hist[c][y]+=1
    records=[]
    for f,m,flip in product((2,5,10),(2,5,10),(0,1)):
        p=(100-f,m) if flip else (f,100-m)
        w=math.prod(q**one*(100-q)**zero for q,(zero,one) in zip(p,hist))
        records.append((w,p))
    return tuple(F(sum(w*p[i] for w,p in records),100*sum(w for w,p in records))
                 for i in range(2))


def near(a,b):
    s.require(abs(float(a)-b)<2.e-12,'recorded mean')


def unit(tape,fit,score,goals):
    key=tape['g'],tape['k']
    x,y=tape['x'],tape['y']
    lock=s.sha([x,y])
    s.require(lock==tape['sha']==fit['sha']==score['sha'],'incorrect purchase prefix')
    s.require(len(x)==len(y)==32 and s.noisy(*key,x)==y,'noisy calibration')
    s.require(all(tape['prices'][str(n)]==s.tariff(x[:n]) for n in (16,32)),'costs')
    logger=s.instance(*key)
    w=goals['x']
    s.require(w==s.goals(key[0]) and goals['p']==logger.prices(w),'goal archive')
    trial=fit['arms'][KEY]
    grade=score['arms'][KEY]['32']
    raw=trial['raw']
    posted,edges=vm.verify_program(raw,trial['posted'],trial['edges'])
    s.require(tuple(edges)==logger.edges and posted is logger.posted,'true syntax')
    s.require(s.eligible(tape['cost'],10) and s.eligible(trial['cost'],5) and grade['ok'],
              'eligible')
    train,info=vm.application(raw,x)
    bits,_=vm.application(raw,w)
    s.require(train==logger.clean(x) and bits==logger.clean(w),'program execution')
    s.require(grade['artifact']==s.sha(raw.encode()) and
              grade['goal']==s.sha(bytes(s.flatten(bits))) and
              grade['train']==s.sha(bytes(s.flatten(train))),'grade commitments')
    h=fitted(train,y)
    for p,q in zip(h,grade['head'],strict=True):
        near(p,q)
    r=s.losses(h,s.flatten(bits),s.flatten(goals['p']))
    for name,value in r.items():
        near(value,grade[name])
    witness=forcing(w,bits,posted,edges)
    total=sum(map(len,bits))
    active=sum(map(sum,bits))
    minority=min(active,total-active)
    lower=min(witness.values())
    gap=F(abs(logger.on-logger.off),100)
    ceiling=1-bin_floor(total,minority,lower)*gap**2/total
    s.require(ceiling<r['q'],'claim unresolved')
    return dict(g=key[0],k=key[1],positive=active,window_counts=witness,
                guaranteed_errors=lower,stable=float(r['q']),other_upper=float(ceiling),
                guaranteed_gap_points=float(100*(r['q']-ceiling)))


def audit(folder=ROOT):
    columns=[s.read(folder,tag) for tag in ('tapes-rival','refine-rival','checked-rival','goals')]
    rows=[unit(*(col[key] for col in columns)) for key in s.KEYS]
    def summary(bucket):
        return dict(n=len(bucket),min_errors=min(i['guaranteed_errors'] for i in bucket),
            max_other_upper=max(i['other_upper'] for i in bucket),
            min_margin_points=min(i['guaranteed_gap_points'] for i in bucket))
    return dict(cases=rows,all=summary(rows),
                changed=summary([i for i in rows if i['k'] in ('Adjacent','Posted')]),
                candidates=2*sum(math.comb(120,j) for j in range(1,33)))


if __name__=='__main__':
    print(s.canonical(audit()).decode())
