"""Independent synthetic fixtures. Literal signed matrices and forward multiplication."""
from random import Random
from collections import Counter
import json
import numpy as np
if __package__:
    from . import arm_join as sol
else:
    import arm_join as sol


def specimen(k):
    rng = Random('arm-algebra-fixture-v1/'+str(k))
    motors = rng.sample(range(6),6)
    pairs = [[motors[i-1],motors[i]] for i in range(6)]
    rng.shuffle(pairs)
    play = set(rng.sample(range(6),3)) if k%2 else set()
    chain = []
    axis = None
    for i,p in enumerate(pairs):
        axis = rng.choice([s for s in (1,2,3) if s!=axis])
        d = [0,0,0]
        while d==[0,0,0]:
            d = [rng.randint(-4,4) for _ in range(3)]
        chain.append([rng.choice([-1,1])*axis,d,sorted(p),int(i in play)])
    return chain,[rng.randint(-10,10) for _ in range(3)]


MATS = (np.array([[1,0,0],[0,0,-1],[0,1,0]]),
        np.array([[0,0,1],[0,1,0],[-1,0,0]]),
        np.array([[0,-1,0],[1,0,0],[0,0,1]]))


def trace(device,cmd):
    links,t = device
    orientation = [np.eye(3,dtype=int)]*6
    memory = [None]*6
    ys = []
    for motor in [None]+list(cmd):
        if motor is not None:
            for i,(a,offset,pair,backlash) in enumerate(links):
                if motor%6 not in pair:
                    continue
                positive = motor<6
                if not backlash or memory[i] in (None,positive):
                    quarter = MATS[abs(a)-1]
                    orientation[i] = orientation[i]@(quarter if positive==(a>0) else quarter.T)
                memory[i] = positive
        offset = np.array(t)
        frame = np.eye(3,dtype=int)
        for matrix,link in zip(orientation,links):
            frame = frame@matrix
            offset = offset+frame@link[1]
        ys.append(offset.tolist())
    return ys


def tests(k):
    r = Random('arm-commands-fixture-v1/'+str(k))
    positive = [r.sample(range(6),6) for i in range(2)]
    random = [[r.randrange(12) for i in range(6)] for j in range(8)]
    return [[j]*6 for j in range(6)]+positive+random


def paid(device,commands):
    return [[cmd,trace(device,cmd)] for cmd in commands]


def signature(device):
    g,t = device
    out = []
    for j,(a,d,p,b) in enumerate(g):
        coords = [sum(v[1][k] for v in g[j:]) for k in range(3) if k!=abs(a)-1]
        out.append((a,*coords,*p,b))
    return tuple(out)



def validate_links(device):
    g,t = device
    assert len(g)==6 and max(map(abs,t))<=10 and sum(q[3] for q in g) in (0,3)
    counts = Counter()
    for j,(axis,d,pair,play) in enumerate(g):
        assert axis in (-3,-2,-1,1,2,3) and (j==0 or abs(axis)!=abs(g[j-1][0]))
        assert len(d)==3 and max(map(abs,d))<=4 and any(d)
        assert len(pair)==2 and 0<=pair[0]<pair[1]<6 and play in (0,1)
        counts.update(pair)
    assert all(counts[i]==2 for i in range(6)) and len({tuple(q[2]) for q in g})==6
    visited = {0}
    for _ in g:
        for u,v in (q[2] for q in g):
            if u in visited or v in visited:
                visited.update((u,v))
    assert len(visited)==6


def summary(n=256):
    result = {}
    for j in range(n):
        actual = specimen(j)
        extra = Random('arm-extra-fixture-v1/'+str(j))
        ts = tests(j)+[[extra.randrange(12) for _ in range(6)] for k in range(16)]
        records = paid(actual,ts)
        held = [[extra.randrange(12) for _ in range(24)] for k in range(4)]
        expected = [trace(actual,tape) for tape in held]
        kind = 'play' if j%2 else 'rigid'
        for count in (6,8,16,32):
            solutions,bill = sol.recover(records[:count])
            shapes = {signature(pair) for pair in solutions}
            assert len(shapes)==len(solutions)
            found = signature(actual) in shapes
            assert found or not bill['complete'],(j,count,bill)
            if solutions:
                validate_links(solutions[0])
            block = result.setdefault(kind+'_'+str(count),Counter())
            block.update(units=1,true_signature=int(found),capped=bill['capped'],empty=bill['empty'],
                total_work=bill['work'],pulse_steps=bill['pulses'],support=len(solutions),
                singleton=int(len(solutions)==1),complete=bill['complete'])
            if count>=16 and solutions:
                block.update(first_agrees=int(expected==[trace(solutions[0],w) for w in held]))
            block['max_work'] = max(block['max_work'],bill['work'])
            block['max_support'] = max(block['max_support'],len(solutions))
    return result


if __name__=='__main__':
    print(json.dumps(summary(),sort_keys=True))
