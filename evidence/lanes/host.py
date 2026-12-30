"""Independent priority routing service. Only a final vector leaves a reset."""
from random import Random

KINDS=('direct','memory','keep','recode')
ORIGINAL=[[[i,i+1,0] for i in range(0,8,2)]]


def draw(h):
    rng=Random(1731081+h)
    stages=[]
    for _ in range(4):
        lanes=list(range(8))
        rng.shuffle(lanes)
        stages.append(sorted([[a,b,0] for a,b in zip(lanes[::2],lanes[1::2])],
                             key=lambda t:sorted(t[:2])))
    delayed=[[e.copy() for e in stage] for stage in stages]
    for i in rng.sample(range(4),2):
        delayed[3][i][2]=1
    return dict(direct=(stages,0),memory=(delayed,0),keep=(ORIGINAL,0),recode=(ORIGINAL,1))


def answer(rule,reverse,waves):
    if not 2<=len(waves)<=4:
        raise ValueError('duration')
    before={}
    for batch in waves:
        if len(batch)!=8 or any(type(v) is not int or not 0<=v<=7 for v in batch):
            raise ValueError('priority')
        values=list(batch)
        for t,pairs in enumerate(rule):
            dest=[None]*8
            for a,b,lag in pairs:
                decision=values[a]>values[b]
                if lag:
                    swap=before.get((t,a,b),False)
                    before[t,a,b]=decision
                else:
                    swap=decision
                dest[a]=values[b if swap else a]
                dest[b]=values[a if swap else b]
            values=dest
    return [7-v if reverse else v for v in values]


def stream(h,key,n,t=2,ties=False):
    rng=Random(f'routing/line/{h}/{key}')
    def wave():
        return [rng.randrange(8) for _ in range(8)] if ties else rng.sample(range(8),8)
    return [[wave() for _ in range(t)] for _ in range(n)]


def public(h):
    first=[[[0]*8,[0]*8]]+[[a,a.copy()] for a,b in stream(h,'start',7)]
    options=[stream(h,f'ordered/{i}',32)+stream(h,f'ties/{i}',32,ties=True) for i in range(8)]
    repeat=[[a[0],a[0].copy()] for a in stream(h,'repeat',8)]
    later=stream(h,'later',16)
    return first,options,repeat,later
