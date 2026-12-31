"""Independent synthetic runoff reader. No host, search, or compiler imports."""
from collections import Counter
from fractions import Fraction
from itertools import combinations,permutations,product
from pathlib import Path
from random import Random
import hashlib
import json
import math
import sys

KINDS=('Keep','Flip','Local','Direct','Transit')
SIGMA=1.25


def check(x,msg):
    if not x:
        raise ValueError(msg)


def near(a,b):
    check(math.isclose(a,b,abs_tol=1e-11,rel_tol=1e-12),'numerical disagreement')


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(obj):
    return hashlib.sha256(obj if isinstance(obj,bytes) else canonical(obj)).hexdigest()


def draw(key,law):
    check(law in KINDS,'law')
    rng=Random(key)
    names=list(range(8))
    rng.shuffle(names)
    edges=[list(e) for e in zip(names[::2],names[1::2])]
    caps=[2+rng.randrange(5) for _ in range(8)]
    g=rng.uniform(.85,1.15)
    s=2*rng.randrange(2)-1
    return [law,caps,edges],g*{'Keep':1,'Flip':-1}.get(law,s)


def topology(model,n=8):
    law,caps,edges=model
    check(law in KINDS,'law')
    if law in KINDS[:3]:
        return [law,[],[]]
    check(len(caps)==n and all(type(z) is int and 2<=z<=6 for z in caps),'capacities')
    nodes=[v for edge in edges for v in edge]
    check(all(len(e)==2 for e in edges) and all(type(j) is int for j in nodes)
          and sorted(nodes)==list(range(n)),'matching')
    return [law,caps,edges]


def goals(key):
    rng=Random(320000+key)
    out=[]
    for j in range(128):
        line=[]
        n=9+rng.randrange(6)
        prev=None
        for k in range(n):
            if not (k>0 and j>=64 and rng.random()<.5):
                prev=rng.randrange(8)
            v,d=rng.randrange(9),rng.randrange(2)
            line.append(2*(9*prev+v)+d)
        out.append(line)
    return out


def bill(x):
    check(all(type(line) is list and 1<=len(line)<=6 and
              all(type(v) is int and 0<=v<144 for v in line) for line in x),'purchases')
    cost=sum(map(len,x))
    return dict(tokens=cost,settings=3*cost,resets=len(x),replies=len(x))


def trace(model,line,n=8):
    """Count released volume by conservation. A queue is inventory until delivered."""
    law,caps,edges=model
    check(1<=len(line)<=14 and all(type(x) is int and 0<=x<18*n for x in line),'token')
    if law=='Local':
        caps=[4]*n
    route=dict(edges) if law in KINDS[3:] else {}
    stored=[0]*n
    arrivals=[0]*n
    supplied=lost=0
    readings=[]
    for token in line:
        inlet=token//18
        vol=(token//2)%9
        supplied+=vol
        if token%2:
            for j in range(n):
                if stored[j]:
                    stored[j]-=1
                    lost+=1
        if law not in KINDS[:2]:
            # A source cannot receive an arrival. Only the inlet can send new flow.
            next_arrivals=[0]*n
            arrivals[inlet]+=vol
            if inlet in route:
                remainder=max(0,vol-(caps[inlet]-stored[inlet]))
                destination=route[inlet]
                if law=='Transit':
                    next_arrivals[destination]=remainder
                else:
                    arrivals[destination]+=remainder
            stored=[min(c,v+t) for c,v,t in zip(caps,stored,arrivals,strict=True)]
            arrivals=next_arrivals
        total=supplied-lost-sum(stored)-sum(arrivals)
        check(0<=total<=supplied and (not readings or total>=readings[-1]),'conservation')
        readings.append(total)
    return readings


def measurements(model,g,key,lines):
    bill(lines)
    check(len(lines)<=32,'cap')
    rng=Random(120000+key)
    return [g*trace(model,line)[-1]+rng.gauss(0,SIGMA) for line in lines]


def assemble(model):
    law,caps,edges=topology(model)
    nodes=[['input'],['read',0]]
    state=[0]
    def emit(*row):
        nodes.append(list(row))
        return len(nodes)-1
    def cell():
        state.append(0)
        return len(state)-1
    acc=1
    supply=[i%9 for i in range(72) for _ in range(2)]
    if law in KINDS[:2]:
        acc=emit('combine',acc,emit('gather',0,supply))
    else:
        dry=emit('gather',0,[0,8]*72)
        after=list(range(8))+[0]+list(range(7))
        def step(i,c,incoming=None):
            reg=cell()
            addr=emit('combine',emit('read',reg),dry)
            u=emit('gather',addr,after)
            local=[v if j//18==i else 0 for j,v in enumerate(supply)]
            amount=emit('combine',u,emit('gather',0,local))
            if incoming is not None:
                amount=emit('combine',amount,incoming)
            fill=emit('gather',amount,list(range(c))+[c]*(23-c))
            emit('write',reg,fill)
            return emit('gather',amount,[0]*c+list(range(23-c)))
        if law=='Local':
            for i in range(8):
                acc=emit('combine',acc,step(i,4))
        else:
            for i,j in edges:
                flow=step(i,caps[i])
                if law=='Transit':
                    r=cell()
                    emit('write',r,flow)
                    flow=emit('read',r)
                acc=emit('combine',acc,step(j,caps[j],flow))
    emit('write',0,acc)
    return canonical(dict(initial=state,nodes=nodes,out=acc))


def integer(x):
    check(type(x) is int and -(1<<31)<=x<(1<<31),'signed integer')
    return x


class Interpreter:
    """Canonical D01 for the integer subset used here."""
    def __init__(self,raw):
        obj=json.loads(raw)
        check(raw==canonical(obj) and len(raw)<=1000000 and set(obj)=={'nodes','out','initial'},'encoding')
        nodes=obj['nodes']
        cells=obj['initial']
        check(type(nodes) is list and 1<=len(nodes)<=256 and type(cells) is list and len(cells)<=32,'limits')
        self.start=tuple(map(integer,cells))
        self.ops=[]
        valid=set()
        written=set()
        tables=[]
        def edge(i):
            check(integer(i) in valid,'edge')
        for j,row in enumerate(nodes):
            check(type(row) is list and 1<=len(row)<=3,'node')
            op,*a=row
            if op=='input':
                check(not a,'arity')
            elif op=='combine':
                i,k=a
                edge(i)
                edge(k)
            elif op=='gather':
                i,table=a
                edge(i)
                check(type(table) is list and 1<=len(table)<=16384,'table')
                a[1]=tuple(map(integer,table))
                tables.append(len(table))
            elif op in ('read','write'):
                check(0<=integer(a[0])<len(cells),'cell')
                if op=='write':
                    i,k=a
                    edge(k)
                    check(i not in written,'duplicate write')
                    written.add(i)
                else:
                    check(len(a)==1,'arity')
            else:
                raise ValueError('outside runoff subset')
            if op!='write':
                valid.add(j)
            self.ops.append((op,a))
        edge(obj['out'])
        self.out=obj['out']
        charge=sum(tables)+len(nodes)
        check(charge<=65536,'total charge')
        self.cost=dict(bytes=len(raw),nodes=len(nodes),cells=len(cells),tables=len(tables),
                       largest=max(tables,default=0),entries=sum(tables),charge=charge)

    def run(self,line):
        check(len(line)<=4096,'horizon')
        old=self.start
        trace=[]
        for item in line:
            integer(item)
            values=[]
            future=list(old)
            for op,a in self.ops:
                if op=='input':
                    z=item
                elif op=='combine':
                    z=integer(values[a[0]]+values[a[1]])
                elif op=='gather':
                    pos=values[a[0]]
                    check(0<=pos<len(a[1]),'index')
                    z=a[1][pos]
                elif op=='read':
                    z=old[a[0]]
                else:
                    future[a[0]]=values[a[1]]
                    z=None
                values.append(z)
            old=future
            trace.append(values[self.out])
        return trace


def fit(counts,observed):
    check(len(counts)==len(observed) and all(math.isfinite(t) for t in observed),'head input')
    denom=sum(v*v for v in counts)
    if not denom:
        return 1.
    numerator=sum(m*Fraction(y) for m,y in zip(counts,observed,strict=True))
    return min(1.15,max(-1.15,float(numerator/denom)))


def score(counts,b,targets):
    err=[abs(x*b-y) for x,y in zip(counts,targets,strict=True)]
    return [sum(v<=2 for v in err),math.fsum(err)]


def gaussian_error(d):
    return math.erfc(d/(2*SIGMA*math.sqrt(2)))/2


def expected_hits(training,g,goals):
    # Fixed design and known graph. Integrate the slope before clipping.
    energy=sum(v*v for v in training)
    if not energy:
        return sum(abs((1.-g)*q)<=2 for q in goals)
    sd=SIGMA/math.sqrt(energy)
    def probability(q):
        if q==0:
            return 1.
        tail=.5*math.erfc(2/(q*sd*math.sqrt(2)))
        return 1.-tail*((g-2/q>-1.15)+(g+2/q<1.15))
    return math.fsum(map(probability,goals))


def solo(i):
    return [18*i+17]*6


def alternate(i,j):
    return [18*i+17,18*j+17]*3


def formula(model,i,j=None):
    law,caps,pairs=model
    sinks=dict(pairs)
    def separate(t,late):
        if t not in sinks:
            return 20-caps[t]
        return 16-caps[t]-caps[sinks[t]]-4*int(law=='Transit' and late)
    if j is None:
        if i not in sinks:
            return 43-caps[i]
        return (32 if law=='Transit' else 38)-caps[i]-caps[sinks[i]]
    check(i!=j,'alternating sites')
    total=separate(i,False)+separate(j,True)
    if sinks.get(i)==j:
        total+=caps[j]+(4 if law=='Transit' else 3)
    if sinks.get(j)==i:
        total+=caps[i]+(2 if law=='Transit' else 3)
    return total


def direction(row):
    scale=math.gcd(*row)
    check(scale>0,'empty ray')
    return tuple(v//scale for v in row)


def census():
    rows=[]
    waves=[solo(i) for i in range(4)]+[alternate(i,j) for i,j in permutations(range(4),2)]
    groups=sorted((i,j,k,l) for i,k in combinations(range(4),2)
                  for j,l in permutations(sorted(set(range(4))-{i,k})))
    for law in KINDS[3:]:
        for c in product(range(2,5),repeat=4):
            for i,j,k,l in groups:
                model=[law,c,[(i,j),(k,l)]]
                row=[trace(model,v,4)[-1] for v in waves]
                check(row==[formula(model,r) for r in range(4)]+
                      [formula(model,r,t) for r,t in permutations(range(4),2)],'dry trains')
                rows.append(row)
    counts=[Counter(direction(z[:i]) for z in rows) for i in (4,16)]
    joint=[[trace(['Direct',[4]*4,pairs],v,4)[-1] for v in waves]
           for pairs in ([(0,2),(1,3)],[(0,3),(1,2)])]
    check(joint[0][:4]==joint[1][:4] and joint[0]!=joint[1],'joint contrast')
    return dict(models=len(rows),classes=[len(h) for h in counts],largest=[max(h.values()) for h in counts],
                joint=joint,sha=sha(rows))


def ray_certificate():
    # Every possible local type for a source i and a queried sink j.
    table={}
    checked=0
    for law in KINDS[3:]:
        for a,b,c in product(range(2,7),repeat=3):
            for linked in (False,True):
                if linked and c!=b:
                    continue
                model=[law,[a,b,3,c],[(0,1),(2,3)] if linked else [(0,3),(2,1)]]
                tests=[solo(0),solo(1),alternate(0,1),alternate(1,0)]
                readings=[trace(model,q,4)[-1] for q in tests]
                check(readings==[formula(model,0),formula(model,1),formula(model,0,1),formula(model,1,0)],
                      'local response')
                vector=readings[:3]
                info=[law,linked,b,a+c,vector]
                key=direction(vector)
                check(table.setdefault(key,info)==info,'direction ambiguity')
                checked+=1
    entries=[[list(key),value] for key,value in sorted(table.items())]
    return dict(local_types=checked,projective_classes=len(table),sha=sha(entries),
                readings=2+8+sum(range(4)))


def unit(row):
    g=row['key']
    x=[[4],[22]]+[solo(i) for i in range(8)]
    goals_=goals(g)
    check(row['x']==x and row['bill']==bill(x),'word sequence')
    check(len(set(map(tuple,goals_)))==128 and all(9<=len(t)<=14 for t in goals_),'fresh lengths')
    check(set(row['rows'])==set(KINDS),'laws')
    signals={}
    info={}
    for law in KINDS:
        spec,gain=draw(g,law)
        evidence=row['rows'][law]
        raw=assemble(spec)
        check(evidence['sha']==sha(raw) and evidence['bytes']==len(raw),'graph digest')
        vm=Interpreter(raw)
        readings=[]
        for line in x+goals_:
            z=trace(spec,line)
            check(z==vm.run(line),'prefix disagreement')
            readings.append(z[-1])
        if law in KINDS[3:]:
            check(readings[2:10]==[formula(spec,i) for i in range(8)],'solo formula')
        known=[gain*m for m in readings]
        signals[law]=known[:10]
        check(canonical(evidence['signal'])==canonical(known[:10]) and evidence['goals']==sha(known[10:]),
              'true signal')
        check(evidence['exact']==128 and score(readings[10:],gain,known[10:])==[128,0.],'known slope')
        measured=measurements(spec,gain,g,x)
        check(canonical(evidence['y'])==canonical(measured),'paired noise')
        fitted=fit(readings[:10],measured)
        near(fitted,evidence['gain'])
        gap=max(known[2:10])-min(known[2:10])
        near(gap,evidence['gap'])
        hits,loss=score(readings[10:],fitted,known[10:])
        check(evidence['hits'][0]==hits,'successes')
        near(loss,evidence['hits'][1])
        for_stop=law=='Keep'
        if for_stop:
            check(fit([],[])==1 and readings[10:]==[sum((t//2)%9 for t in line) for line in goals_] and
                  row['stop']==len(goals_),'unit slope stop')
        expected=expected_hits(readings[:10],gain,readings[10:])
        info[law]=dict(hits=hits,loss=loss,expected=expected,energy=sum(m*m for m in readings[:10]),
                       beta_err=abs(fitted-gain),resources=vm.cost,gap=gap)
    for k in KINDS[2:]:
        check(row['rows'][k]['y'][:2]==row['rows']['Direct']['y'][:2],'paired openings')
    direct,transit=signals['Direct'],signals['Transit']
    edges=draw(g,'Direct')[0][2]
    slope=draw(g,'Direct')[1]
    sources={a for a,b in edges}
    for j,(u,v) in enumerate(zip(direct,transit,strict=True)):
        near(u-v,6*slope if j-2 in sources else 0.)
        near(row['rows']['Direct']['y'][j]-row['rows']['Transit']['y'][j],u-v)
    near(row['norm'],12*abs(slope))
    near(row['pair_error'],gaussian_error(12*abs(slope)))
    near(row['best_solo_error'],gaussian_error(6*abs(slope)))
    return info


def run(path):
    raw=path.read_bytes()
    data=json.loads(raw)
    check(canonical(data)+b'\n'==raw,'canonical archive')
    small=census()
    check(small==data['small'],'small corpus')
    panel=data['panel']
    check([v['key'] for v in panel]==list(range(82100,82108)),'groups')
    result=[unit(v) for v in panel]
    steps=5*sum(50+sum(map(len,goals(g))) for g in range(82100,82108))
    summary={}
    for law in KINDS:
        rows=[v[law] for v in result]
        cost={k:max(item['resources'][k] for item in rows) for k in rows[0]['resources']}
        summary[law]=dict(acceptable=sum(item['hits'] for item in rows),
                          absolute_error=round(sum(item['loss'] for item in rows),9),
                          max_gain_error=round(max(item['beta_err'] for item in rows),9),
                          expected_hits=round(sum(item['expected'] for item in rows),8),
                          minimum_gap=round(min(item['gap'] for item in rows),8),resources=cost)
    def span(k):
        return [round(op(z[k] for z in panel),14) for op in (min,max)]
    return dict(input_sha=sha(raw),fixed_design=summary,small=small,ray_proof=ray_certificate(),
                primary_counts=dict(purchases=400,goals=5120,graph_prefix_counts=steps,stop=1024),
                twin_single=span('best_solo_error'),twin_sequence=span('pair_error'))


if __name__=='__main__':
    f=Path(sys.argv[1]) if len(sys.argv)>1 else Path('runoff/preflight.json')
    print(canonical(run(f)).decode())
