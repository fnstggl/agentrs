"""Examiner and packet preparation. Keep discovery, sending and local inference separate."""
from random import Random
import sys
from lab.graph import Program
from lab.reservation import build
from .host import world,device,goals,evaluate
from .inquiry import INITIAL
from .port import OPEN,prices
from .records import FIRST,read,archive,measure,digest,canonical,require

NEXT = FIRST+1000
DONORS = {'learned':('joint-two','joint','two'),'first':('fit-two','first','two'),
          'deep':('deep-rival','deep','rival')}


def derange(r,offset,n):
    pool = list(range(offset,n+offset))
    while True:
        a = r.sample(pool,n)
        if all(i!=v for i,v in zip(pool,a)):
            return a


def installation(g,k):
    kind,jobs,sign = world(g-1000,k)
    r = Random(g)
    binding = derange(r,1,24)
    physical = derange(r,0,10)
    new = [None]*24
    for j,v in zip(binding,jobs,strict=True):
        new[j-1] = sorted(physical[i] for i in v)
    mode = {'reserve':'fill','fill':'reserve','single':'single'}[kind]
    return (mode,new,1-sign),binding


def buy(env):
    r = Random(9860051)
    roles = range(1,25)
    x = [*OPEN,INITIAL,r.sample(roles,14),[j for j in r.sample(roles,7) for _ in (0,1)],
         [r.randint(1,24) for _ in range(14)]]
    y = list(map(device(env),x))
    return dict(x=x,y=y,prices=prices(6),sha=digest(canonical([x,y])))


def paid(g,k):
    env,binding = installation(g,k)
    tape,fee = measure(buy,env)
    return dict(g=g,k=k,binding=binding,cost=fee,**tape)


def targets(g,k):
    env,binding = installation(g,k)
    x = goals(g)
    y,fee = measure(lambda:[evaluate(env,w) for w in x])
    return dict(g=g,k=k,binding=binding,cost=fee,x=x,y=y)


def packet(raw):
    vm = Program.load(raw)
    registers = [op[2][1:] for op in vm.ops if op[0]=='gather' and op[1]==0]
    require(len(registers) in (1,2) and all(len(v)==24 for v in registers),'arity')
    slots = [list(v) for v in zip(*registers)]
    require(any(build(m,slots).dump()==raw for m in
                (['single'] if len(registers)==1 else ['reserve','fill'])),'intact program')
    return bytes(q for job in slots for q in job)


def prepare(g,k):
    out = {}
    for name,(s,a,b) in DONORS.items():
        key = g-1000,k
        fit = sources[s][key]
        graph = fit['arms'][a]
        t = sources['tapes-'+b][key]
        require(fit['sha']==t['sha'],'donor provenance')
        p,cost = measure(packet,graph['raw'])
        out[name] = dict(size=len(p),data=p.hex(),cost=cost,discovery=graph['cost'],buyer=t['cost'],
                         fee=prices(16),source=digest(graph['raw'].encode()),prefix=digest(canonical([t['x'][:16],t['y'][:16]])))
    return dict(g=g,k=k,packets=out)


if __name__=='__main__':
    if sys.argv[1]=='send':
        sources = {key:read(key) for s,_,b in DONORS.values() for key in (s,'tapes-'+b)}
        archive('messages',prepare,first=NEXT)
    else:
        archive('recipient-orders',paid,first=NEXT)
        archive('recipient-goals',targets,first=NEXT)
