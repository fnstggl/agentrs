"""Supplementary controls. Scope is the public two-projection mixture only."""
from .blind import OptimalBlind,schedule
from .baselines import association
from .reader import Reader
from .worlds.bench import press,READ,STOP
from .schema import require,Decision
from .panel import boards,fast,CAPS
from .deploy import Challenge
from .oracle import support
from .run import episode
from .cost import Meter
from dataclasses import asdict
import json


def upper(cap,direct=.5):
    # .005 presses, .030 reads. Hit by attempt i with probability given by
    # the first order statistic of a uniform two-element subset. Until a hit,
    # only new buttons remove candidates. With this price every attempt pays.
    n=max(0,min(5,cap-1))
    mass=[(1-direct)*(5-i)/15+direct*(i==0) for i in range(n)]
    quality=.5+sum(mass)/2
    presses=sum(1-sum(mass[:i]) for i in range(n))
    return quality,quality-.005*presses-.03*sum(mass)


class Adaptive(Reader):
    bytes=0

    def begin(self,v):
        super().begin(v)
        self.tried=set()
        self.read=False
        a=association(v)
        self.order=sorted(range(6),key=lambda j:-a[j])
        self.goal=[j for j in self.order if a[j]==1]
        require(len(self.goal)==2)
        self.keys=dict(v.items)

    def choose(self,v):
        charge=dict(zip(v.legal,v.prices))
        a=STOP
        moved=[self.keys[j][-1]^dict(v.items)[j][-1] for j in self.goal]
        if not self.read and moved[0]!=moved[1] and charge[READ]<500:
            a=READ
        elif not self.read and v.remaining>=2 and len(self.tried)<6:
            j=next(x for x in self.order if x not in self.tried)
            if charge[press(j)]+charge[READ]<500:
                a=press(j)
        return Decision(a,((.5,),)*len(v.legal)),[float(a==q) for q in v.legal]

    def update(self,row):
        super().update(row)
        a=row.decision.command
        self.read|=a==READ
        if a[0]==0:
            self.tried.add(a[1][0])


def controls():
    work=Meter()
    bounds=[(c,schedule(c),upper(c)) for c in CAPS]
    work.tick('design')
    rows=[]
    for seed in range(101,109):
        for i,(pair,side) in enumerate(boards(720000000+seed*1000,16)):
            for cap in CAPS:
                results=[]
                for a in (OptimalBlind(),Adaptive()):
                    b=Challenge(pair[side],support(pair),cap)
                    r=episode(b,a,work,scorer=fast)
                    seq=''.join(str(z['pre']['legal'].index(z['decision']['command'])) for z in
                                (json.loads(s)['payload'] for s in r['steps']))
                    results.append([r['quality'],r['cost'],seq])
                rows.append([seed,i,cap,*results])
    return dict(bounds=bounds,rows=rows,bill=asdict(work.bill()))


if __name__=='__main__':
    print(json.dumps(controls(),separators=(',',':')))
