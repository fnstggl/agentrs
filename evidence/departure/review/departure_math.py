"""Independent queue starts from prefix workloads. No simulator or solver imports."""
from itertools import combinations,product
from math import comb
from random import Random
import numpy as np

ID = list(range(12))
BASE = ['serial',ID,[]]


def check(ok,context):
    if not ok:
        raise ValueError(context)


def devices(g):
    r = Random(7021610+g)
    perm = r.sample(ID,12)
    mask = sorted(r.sample(range(11),4))
    sign = (-1)**r.randrange(2)
    return dict(keep=(BASE,1),invert=(BASE,-1),reroute=(['serial',perm,[]],sign),
                join=(['join',perm,[]],sign),block=(['block',perm,mask],sign))


def canonical(spec):
    kind,line,gaps = spec
    check(sorted(line)==ID and kind in ('serial','block','join') and
          (gaps==sorted(set(gaps)) and len(gaps)==4 and min(gaps)>=0 and max(gaps)<=10
           if kind=='block' else not gaps),'legal mechanism')
    if kind=='join' and line[4]<line[0]:
        return [kind,line[4:8]+line[:4]+line[8:],[]]
    return spec


def departures(specs,lots):
    """Shape (programs,lots,jobs), before coding. Chains use a running maximum."""
    x = np.asarray(lots)
    check(x.ndim==3 and x.shape[2]==13 and x.dtype.kind in 'iu' and 0<=x.min()
          and x[:,:,0].max()<=72 and x[:,:,1:].max()<=6,'legal service values')
    answers = np.empty((len(specs),*x.shape[:2]),dtype=np.int64)
    arrival = x[:,:,0].cumsum(1)
    for fork in (False,True):
        ids = [j for j,s in enumerate(specs) if (s[0]=='join')==fork]
        if not ids:
            continue
        duties = np.array([specs[i][1] for i in ids])
        stop = np.array([[j in specs[i][2] for j in range(11)] for i in ids])
        workers = np.zeros((len(x),len(ids),12),dtype=np.int64)
        for n in range(x.shape[1]):
            work = np.take(x[:,n,1:],duties,axis=1)
            def chain(t,lo,hi):
                demand = work[:,:,lo:hi]
                prefix = demand.cumsum(-1)-demand
                shifts = np.maximum.accumulate(workers[:,:,lo:hi]-prefix,axis=-1)
                starts = prefix+np.maximum(shifts,t[:,:,None])
                release = starts+demand
                if not fork:
                    release[:,:,:-1] = np.where(stop,starts[:,:,1:],release[:,:,:-1])
                workers[:,:,lo:hi] = release
                return release[:,:,-1]
            t = arrival[:,n,None]
            if fork:
                t = np.maximum(chain(t,0,4),chain(t,4,8))
            answers[ids,:,n] = chain(t,8 if fork else 0,12).T
    return answers


def draw(seed,lots,height):
    r = Random(seed)
    return [[[r.randint(0,6) for _ in range(13)] for _ in range(height)] for _ in range(lots)]


def pulse(gap,*busy):
    return [gap]+[6 if i in busy else 0 for i in ID]


OPEN = [[pulse(72,k) for k in range(n,n+6)] for n in (0,6)]


def rank_lots():
    return [[row for j in (k,k+1) for row in
             (pulse(72*(j-k),j),pulse(0,j),[0]+[1]*12)] for k in range(0,12,2)]


def universe(y):
    durations = np.abs(np.asarray(y)[2:8]).reshape(12,3)
    durations -= np.tile([0,72],6)[:,None]
    check(np.all(durations[:,:2]==[6,12]),'rank precondition')
    tail = (durations[:,2]-12).tolist()
    if sorted(tail)==list(range(1,13)):
        order = [tail.index(j) for j in range(12,0,-1)]
        return [['serial',order,[]]]+[['block',order,list(s)] for s in combinations(range(11),4)]
    check(sorted(tail)==[1,2,3,4,5,5,6,6,7,7,8,8],'distance multiset')
    tiers = [[j for j in ID if tail[j]==d] for d in range(8,4,-1)]
    suffix = [tail.index(d) for d in range(4,0,-1)]
    return [['join',[tier[side^bit] for side in (0,1) for tier,bit in zip(tiers,mask)]+suffix,[]]
            for mask in product((0,1),repeat=4)]


def instrument(y):
    bank = universe(y[:8])
    arms = bank[0][0]=='join'
    order = bank[0][1]
    schedule = OPEN+rank_lots()
    for n in range(8,32):
        jobs = []
        if arms and n==8:
            jobs = [pulse(72,order[0],i) for i in order[1:4]]
        elif not arms and n<14:
            for j in range(2*(n-8),min(11,2*(n-7))):
                jobs.extend((pulse(72 if jobs else 0,order[j+1]),pulse(0),pulse(0,order[j])))
        jobs.extend(draw(9148740+n,1,6-len(jobs))[0])
        schedule.append(jobs)
    return schedule,bank


def prefixes(x,y,bank):
    # All placements compatible with rank probes are enumerated, including arm flips.
    signed = 1 if y[0][0]>0 else -1
    match = np.all(signed*departures(bank,x)==np.asarray(y),axis=2)
    fork = bank[0][0]=='join'
    counts = {}
    for n in list(range(8,15))+[16,32]:
        ids = np.flatnonzero(match[:,:n].all(axis=1))
        ok = [bank[i] for i in ids]
        check(len(ok)>0,'support')
        if fork:
            checks,bridges = 0,3*int(n>8)
            models = 2**(4-bridges)
        else:
            checks,bridges = min(11,2*(n-8)),0
            k = sum(abs(y[8+i//2][2+3*(i%2)])==12+72*(i%2) for i in range(checks))
            models = int(k==0)+comb(11-checks,4-k)
        check(models==len(ids),'combinatorial and simulated support')
        classes = models//2 if fork else models
        stats = dict(complete=True,stop='exact',sign=signed,classes=classes,models=models,
                     identified=classes==1,lots=n,job_replies=n*6,inputs=n*78,calibration_jobs=12,
                     rank_tests=12,obstruction_tests=checks,collision_tests=bridges,
                     filler_jobs=n*6-48-3*checks-bridges,validated_jobs=n*6,validated_stations=n*72,
                     absolute_error=0)
        counts[str(n)] = [ok[0],stats]
    return counts
