"""Private sensor and deterministic pilot draws. No imports by the solver."""
from random import Random

KINDS=('delay','smooth','keep','recode')


def response(stages,offset,tape):
    r=[0]*5
    h=[0]*5
    stream=[offset]
    if not 1<=len(tape)<=24:
        raise ValueError("duration")
    for x in tape:
        if len(x)!=5 or not all(type(t) is int and -2<=t<=2 for t in x):
            raise ValueError("sample")
        v=4*x[0]
        for c,mode,op in stages:
            z=2*x[c]
            u=[z,z-r[c],r[c],h[c]][mode]
            if op%2:
                u=-u
            v=round(v*(8+u)/8) if op>=2 else v+u
            v=min(max(v,-12),12)
        stream.append(v+offset)
        r=[2*q for q in x]
        h=[round((a+b)/2) for a,b in zip(h,r)]
    return stream


def draw(block):
    rng=Random(1830602+block)
    types=[0,2]*4
    modes=[0,0,0,1,1,2,2,2]
    rng.shuffle(types)
    rng.shuffle(modes)
    delay=[[rng.randint(1,4),m,k+rng.randrange(2)] for m,k in zip(modes,types)]
    smooth=[[c,3 if m==2 else m,op] for c,m,op in delay]
    a,b,d=[rng.randint(-8,8) for _ in range(3)]
    while d==a:
        d=rng.randint(-8,8)
    return dict(delay=(delay,b),smooth=(smooth,b),keep=([],a),recode=([],d))


def stream(b,key,n,length=6):
    rng=Random(f'sensor/development/{b}/{key}')
    return [[[rng.randint(-2,2) for c in range(5)] for t in range(length)] for j in range(n)]


def stimuli(b):
    start=stream(b,'prefix',8)
    for x in start[0][:-1]:
        x[1:]=[0]*4
    fixed=[]
    for j in range(4):
        for side in ([0,2,0,-2,0,0],[2,2,2,0,0,-2]):
            fixed.append([[v]+[u if k==j else 0 for k in range(4)]
                          for v,u in zip([1,2,1,-1,-2,-1],side)])
    return start,fixed,[stream(b,'menu'+str(i),32) for i in range(8)],stream(b,'late',16)
