"""Held task creation and calibration evaluator only."""
from copy import deepcopy
from random import Random
import numpy as np
from lab.graph import check,Program
from work.route import digest
from .compile import build,unpack

KINDS=('coupled','play','keep','recode')


def draw(h):
    rng=Random(6127351+h)
    def vector(radius):
        return [rng.randint(-radius,radius) for i in range(3)]
    def chain(drives):
        out=[]
        for pair in drives:
            axis=rng.choice([i for i in (-3,-2,-1,1,2,3)
                             if not out or abs(i)!=abs(out[-1][0])])
            link=vector(4)
            while not any(link):
                link=vector(4)
            out.append([axis,link,pair,0])
        return out
    old=chain([[i] for i in range(6)])
    motors=rng.sample(range(6),6)
    pairs=[sorted([m,motors[(i+1)%6]]) for i,m in enumerate(motors)]
    rng.shuffle(pairs)
    coupled=chain(pairs)
    play=deepcopy(coupled)
    for j in rng.sample(range(6),3):
        play[j][3]=1
    prior,changed,shift=[vector(10) for _ in range(3)]
    while shift==prior:
        shift=vector(10)
    return old,dict(keep=(old,prior),recode=(old,shift),
                    coupled=(coupled,changed),play=(play,changed))


def stream(h,phase,n,length=6,alphabet=12):
    rng=Random(f'arm-dev/{h}/{phase}')
    return [[rng.randrange(alphabet) for _ in range(length)] for i in range(n)]


def inputs(h):
    start=[[m]*6 for m in range(6)]+stream(h,'positive',2,6,6)
    fixed=[]
    for j in range(6):
        pattern=[]
        for shift in range(3):
            v=(j+shift)%6
            pattern.extend([v,v+6])
        fixed.append(pattern)
    fixed.extend([[0,7,2,9,4,11],[6,1,8,3,10,5]])
    return dict(start=start,fixed=fixed,options=[stream(h,f'buy/{j}',32) for j in range(8)],
                late=stream(h,'late',16),design=stream(h,'design',32,12))


def execute(vm,tape):
    return [unpack(x) for x in vm.run(tape+[12])]


def grade(links,rows,goals,cache,meter):
    raw=build(links).dump()
    vm=Program.load(raw)
    check(vm.dump()==raw)
    code=digest(raw.encode())
    # Every fit discards the previous translation. It has only a single
    # admissible value because every tape measures the same reset point.
    initial=execute(vm,[])[0]
    head=[t-u for t,u in zip(rows[0][1][0],initial)]
    check(all([x-y for x,y in zip(points[0],initial)]==head for tape,points in rows))
    meter['fits']+=1
    if code not in cache:
        cache[code]=np.array([execute(vm,x) for x,y in goals])
        meter['programs']+=1
        meter['steps']+=sum(len(x)+1 for x,y in goals)
    result=cache[code]+np.array(head)
    error=np.abs(result-np.array([y for x,y in goals])).max(2)
    return dict(hash=code,bytes=len(raw),head=head,
        positions=int((error[:,1:]==0).sum()),perfect=int((error.max(1)==0).sum()),
        exact=int((error[:,-1]==0).sum()),correct=int((error[:,-1]<=1).sum()),
        total_distance=int(error[:,-1].sum()),predictions=digest(result.astype('<i2').tobytes()))
