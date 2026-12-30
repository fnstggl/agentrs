"""Exact timing probes for the declared twelve-station family."""
from math import comb
from random import Random

STATIONS=list(range(12))


def _require(test,why):
    if not test:
        raise ValueError(why)


def _job(gap,*busy):
    return [gap]+[6*int(i in busy) for i in STATIONS]


def _rank(index):
    jobs=[]
    for j in (index,index+1):
        jobs.extend((_job(72 if jobs else 0,j),_job(0,j),[0]+[1]*12))
    return jobs


def _obstruction(order,offset):
    jobs=[]
    for j in range(offset,min(11,offset+2)):
        jobs.extend((_job(72 if jobs else 0,order[j+1]),_job(0),_job(0,order[j])))
    return jobs


def _layers(y):
    # Last reply of each three-job burst is 12 plus the inclusive tail length.
    lengths=[]
    for pair in y[2:8]:
        for t in (0,3):
            start=24*t
            _require([abs(z)-start for z in pair[t:t+2]]==[6,12],"isolated station clock")
            lengths.append(abs(pair[t+2])-start-12)
    if sorted(lengths)==list(range(1,13)):
        return sorted(STATIONS,key=lambda j:-lengths[j]),[],[]
    _require(sorted(lengths)==[1,2,3,4,5,5,6,6,7,7,8,8],"invalid ranks")
    pairs=[[i for i in STATIONS if lengths[i]==h] for h in (8,7,6,5)]
    suffix=[lengths.index(h) for h in (4,3,2,1)]
    return [],pairs,suffix


def _collide(pairs):
    return [_job(72,pairs[0][0],group[0]) for group in pairs[1:]]


def _fill(n,k):
    rng=Random(9148740+n)
    return [[rng.randrange(7) for _ in range(13)] for _ in range(k)]


def _simulate(spec,lot):
    law,order,blocks=spec
    free=[0]*12
    arrival=0
    predicted=[]
    for row in lot:
        arrival+=row[0]
        def chain(t,line):
            for j,station in enumerate(line):
                t=max(t,free[station])+row[station+1]
                if j in blocks:
                    t=max(t,free[line[j+1]])
                free[station]=t
            return t
        if law=="join":
            ready=max(chain(arrival,order[:4]),chain(arrival,order[4:8]))
            end=chain(ready,order[8:])
        else:
            end=chain(arrival,order)
        predicted.append(end)
    return predicted


class Instrument:
    """Stateless acquisition and inversion of this design's measured prefixes."""
    def next(self,x,y):
        n=len(x)
        _require(2<=n<32 and len(y)==n,"purchase count")
        if n<8:
            return _rank(2*(n-2))
        if n>=14:
            return _fill(n,6)
        line,arms,_=_layers(y)
        if line:
            jobs=_obstruction(line,2*(n-8))
        else:
            jobs=_collide(arms) if n==8 else []
        return jobs+_fill(n,6-len(jobs))

    def fit(self,x,y):
        """Invert a prefix of at least eight lots. Count all compatible programs."""
        n=len(x)
        _require(8<=n<=32 and len(y)==n,"need all rank probes")
        for lot,replies in zip(x,y,strict=True):
            _require(len(lot)==len(replies)==6 and all(type(v) is int for v in replies),"reply format")
            for row in lot:
                _require(len(row)==13 and all(type(v) is int for v in row) and
                         0<=row[0]<=72 and all(0<=v<=6 for v in row[1:]),"job format")
        for i in (0,1):
            _require(x[i]==[_job(72,6*i+j) for j in range(6)],"commissioning")
        for i in range(2,8):
            _require(x[i]==_rank(2*(i-2)),"rank design")
        line,arms,suffix=_layers(y)
        found=[]
        collisions=boundaries=0
        if line:
            for i in range(8,min(n,14)):
                probe=_obstruction(line,2*(i-8))
                _require(x[i][:len(probe)]==probe,"obstruction design")
                for t in range(0,len(probe),3):
                    elapsed=abs(y[i][t+2])-24*t
                    _require(elapsed in (6,12),"handoff")
                    if elapsed==12:
                        found.append(boundaries)
                    boundaries+=1
            missing=4-len(found)
            remaining=11-boundaries
            possible=comb(remaining,missing) if 0<=missing<=remaining else 0
            count=int(not found)+possible
            _require(count>0,"inconsistent block count")
            if found:
                spec=["block",line,found+list(range(boundaries,boundaries+missing))]
            else:
                spec=["serial",line,[]]
            classes=count
        else:
            if n>8:
                _require(x[8][:3]==_collide(arms),"arm design")
                for k in range(1,4):
                    elapsed=abs(y[8][k-1])-72*k
                    _require(elapsed in (6,12),"arm membership")
                    if elapsed==6:
                        arms[k].reverse()
                collisions=3
            count=2**(4-collisions)
            classes=count//2
            order=[pair[s] for s in (0,1) for pair in arms]+suffix
            spec=["join",order,[]]
        natural=[_simulate(spec,lot) for lot in x]
        costs=[sum(abs(observed-sign*prediction)
                   for a,b in zip(y,natural,strict=True)
                   for observed,prediction in zip(a,b,strict=True)) for sign in (1,-1)]
        _require(min(costs)==0,"incompatible transcript")
        stats=dict(complete=True,stop="exact",models=count,classes=classes,
                   identified=classes==1,sign=1 if costs[0]<=costs[1] else -1,
                   lots=n,job_replies=6*n,inputs=78*n,calibration_jobs=12,
                   rank_tests=12,obstruction_tests=boundaries,collision_tests=collisions,
                   filler_jobs=6*n-48-3*boundaries-collisions,validated_jobs=6*n,
                   validated_stations=72*n,absolute_error=min(costs))
        return spec,stats
