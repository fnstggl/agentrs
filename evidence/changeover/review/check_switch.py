"""Independent checks of the three count channels on synthetic changeover fixtures."""
from collections import Counter
from fractions import Fraction
from itertools import combinations,groupby,product
from math import cos,erfc,log,pi,sin,sqrt
from random import Random
import numpy as np

from aliases.review.reference import Machine,canonical,check,sha
from changeover import host
from lab import changeover as vm

LAWS=('Original','Recode','Rebind','Immediate','Confirm')
BASE=[j%3 for j in range(10)]
OPEN=[[],[0,0]]
FIXTURE=-9453


def world(g,kind):
    rng=Random(g)
    accepted=[]
    while len(accepted)<3:
        row=[rng.randrange(3)-1 for _ in range(10)]
        if min(row.count(v) for v in range(-1,2))>=2 and row not in accepted:
            accepted.append(row)
    binds=BASE.copy()
    for i in range(9,0,-1):
        j=rng.randrange(i+1)
        binds[i],binds[j]=binds[j],binds[i]
    prices=[1.5+4*rng.random() for _ in range(3)]
    offset=8+4*rng.random()
    reverse=rng.getrandbits(1)
    return dict(kind=kind,recipe=accepted if kind in LAWS[3:] else binds if kind=='Rebind' else BASE,
                rates=prices,offset=offset,sign={'Original':1,'Recode':-1}.get(kind,(-1)**reverse))


def goals(g):
    rng=Random(g+900000)
    result=[]
    for n in range(128):
        size=12+rng.randrange(21)
        line=[]
        while len(line)<size:
            job=rng.randrange(10)
            copies=1 if n<64 else 1+rng.randrange(3)
            line.extend([job]*min(copies,size-len(line)))
        result.append(line)
    return result


def noise(g):
    rng=Random(g+400000)
    while True:
        angle=2*pi*rng.random()
        radius=.25*sqrt(-2*log(1-rng.random()))
        yield cos(angle)*radius
        yield sin(angle)*radius


def validate(row,limit):
    check(type(row) is list and len(row)<=limit and
          all(type(i) is int and i in range(10) for i in row),'jobs')


def channels(kind,recipe,jobs):
    # Run lengths replace the pending bit. Immediate keeps every voiced
    # run. Confirm keeps only voiced runs of at least two consecutive jobs.
    validate(jobs,40)
    if kind in LAWS[:3]:
        return [sum(recipe[j]==k for j in jobs) for k in range(3)]
    check(kind in LAWS[3:],'kind')
    data=[]
    for row in recipe:
        schedule=[0]
        for z,run in groupby(row[j] for j in jobs):
            if z>=0 and (kind=='Immediate' or len(list(run))>=2):
                schedule.append(z)
        data.append(sum(x!=y for x,y in zip(schedule,schedule[1:])))
    return data


def clean(spec,line):
    total=sum(a*b for a,b in zip(channels(spec['kind'],spec['recipe'],line),spec['rates'],strict=True))
    return (total+spec['offset'])*spec['sign']


def charges(x):
    for w in x:
        validate(w,8)
    jobs=sum(len(w) for w in x)
    return dict(readings=len(x),resets=len(x),jobs=jobs,tokens=jobs+len(x))


def replay(g,k,x):
    check(2<=len(x)<=32 and x[:2]==OPEN,'openings')
    charges(x)
    d=world(g,k)
    return [clean(d,w)+v for w,v in zip(x,noise(g))]


def packed(row):
    check(len(row)==3 and all(0<=v<=40 for v in row),'counts')
    return sum(int(c)<<(j*6) for j,c in enumerate(row))


def unpack(value):
    z=int(value)
    q=[(z>>k)&63 for k in (0,6,12)]
    check(z==packed(q),'digits')
    return q


def execute(raw,words):
    machine=Machine(raw)
    for w in words:
        validate(w,40)
    n=len(words)
    inp=np.full((n,1+max(map(len,words))),10,dtype=np.int64)
    for i,line in enumerate(words):
        inp[i,:len(line)]=line
    s=np.tile(machine.initial,(n,1))
    values=np.empty_like(inp)
    for t,v in enumerate(inp.T):
        s,values[:,t],_=machine.tick(s,v)
    return [unpack(values[j,len(line)]) for j,line in enumerate(words)]


def head(x,y):
    # Eliminate the intercept by centering. Row-reduce the penalized
    # normal equations as rationals, taking the binary64 reports literally.
    n=len(x)
    check(len(y)==n>0 and list(x[0])==[0,0,0],'fit')
    X=[[int(v) for v in line] for line in x]
    Y=[Fraction(float(z)) for z in y]
    columns=list(zip(*X,strict=True))
    def center(a,b):
        return sum(v*w for v,w in zip(a,b,strict=True))-Fraction(sum(a))*sum(b)/n
    anchor=Fraction(7 if Y[0]>=0 else -7,20)
    eq=[[center(a,b)+Fraction(int(i==j),10) for j,b in enumerate(columns)]
        +[center(a,Y)+anchor] for i,a in enumerate(columns)]
    for i in range(3):
        q=eq[i][i]
        check(q>0,'positive pivot')
        eq[i]=[v/q for v in eq[i]]
        for j in range(3):
            if i!=j:
                eq[j]=[u-eq[j][i]*v for u,v in zip(eq[j],eq[i],strict=True)]
    b=[v[-1] for v in eq]
    offset=(sum(Y)-sum(sum(col)*z for col,z in zip(columns,b,strict=True)))/n
    return list(map(float,[offset,*b]))


def forecast(matrix,h):
    return [h[0]+sum(v*w for v,w in zip(row,h[1:],strict=True)) for row in matrix]


def paired_recipes():
    # Each of the four assignments survives all admissibility checks.
    for a,b in product(range(2),repeat=2):
        yield [[0,a,b,1,1,-1,-1,0,1,-1],[0,0,0,1,-1,1,-1,1,-1,0],[-1,-1,-1,0,0,0,1,1,1,1]]


def legal(recipe):
    return (len(set(map(tuple,recipe)))==3 and all(len(z)==10 and set(z)=={-1,0,1}
            and min(z.count(i) for i in (-1,0,1))>=2 for z in recipe))


def joint():
    probes=[[1,1],[2,2]]
    for k in LAWS[3:]:
        observed={0:[],1:[]}
        for v in paired_recipes():
            check(legal(v),'admissibility')
            check(all(channels(k,v,w)==[0,0,0] for w in OPEN),'opening equality')
            bits=[channels(k,v,w) for w in probes]
            check(bits==[[z,0,0] for z in v[0][1:3]],'single channel')
            observed[v[0][1]^v[0][2]].append([b[0] for b in bits])
        for i in (0,1):
            check(all(sorted(z[i] for z in g)==[0,1] for g in observed.values()),'one-probe ambiguity')
    # Difference of the noisy bills has standard deviation sqrt(2)/4.
    # Use the two-sided Gaussian tail even for the unequal case.
    tail=erfc(.75/(sqrt(2)*sqrt(2)*.25))
    return dict(support=list(paired_recipes()),probes=probes,bits=observed,error_at_most=tail,
                extra=charges(probes),whole=charges(OPEN+probes),
                unknown_net_lower=[.5,.49,1-tail-.02],known_net_best=[1.,.99,.98])


def witness(recipe):
    check(legal(recipe),'recipe')
    a,b=next((i,j) for i,j in combinations(range(10),2) if {recipe[0][i],recipe[0][j]}=={0,1})
    different=[int({row[a],row[b]}=={0,1}) for row in recipe]
    output={}
    for length in (8,16):
        n=length//4
        x=[a,a,b,b]*n
        y=[a]*(2*n)+[b]*(2*n)
        check(Counter(x)==Counter(y),'class multiset')
        effect=[2*(n-1)*v for v in different]
        for law in LAWS[3:]:
            check([u-v for u,v in zip(channels(law,recipe,x),channels(law,recipe,y))]==effect,
                  'order witness')
        output[length]=dict(lines=[x,y],extra_counts=effect,minimum_gap=1.5*sum(effect))
    return output


def family(c):
    recipes=[[],[],[]]
    for i,j in product(range(3),repeat=2):
        for row,t in zip(recipes,(i,j,(i+j+c)%3)):
            row.append(t-1)
    for row in recipes:
        row.append(0)
    check(legal(recipes),'Latin fixture')
    return recipes


def transition(k,recipe):
    model=vm.build(k,recipe)
    m=Machine(model.dump().encode())
    dynamic=k in LAWS[3:]
    stride={'Immediate':1,'Confirm':2}.get(k,0)
    check(m.initial==[0]*(3+3*stride),'initial state')
    deps=m.deps()
    check(deps[m.out]=={0,1,2} and set(m.writes)==set(range(len(m.initial))),'exposure')
    # Each cell may depend only on local state and the current input.
    for i in range(3):
        local=set(range(3+i*stride,3+(i+1)*stride))
        for h in local|{i}:
            check(deps[m.writes[h]]<=local|{i,'token'},'locality')
    # Simultaneously cover all latent patterns and each absolute count
    # in each position. Count tuples rotate so channel order is tested.
    states=[[c,(c+13)%40,(c+29)%40,*latent] for c in range(40)
            for latent in product(range(2),repeat=3*stride)]
    x=np.repeat(np.asarray(states),11,axis=0)
    u=np.tile(np.arange(11),len(states))
    after,out,_=m.tick(x,u)
    truth=x.copy()
    for i in range(3):
        if not dynamic:
            truth[:,i]+=np.array([z==i for z in recipe]+[False])[u]
            continue
        demand=np.array(recipe[i]+[-1])[u]
        j=3+i*stride
        old=x[:,j]
        changed=(demand!=-1)&(demand!=old)
        if stride==2:
            record=x[:,j+1]
            # A pending request explicitly means the opposite of old.
            last=np.where(record==1,1-old,-1)
            now=changed&(last==demand)
            truth[:,j+1]=changed&~now
        else:
            now=changed
        truth[:,j]=old^now
        truth[:,i]+=now
    check(np.array_equal(after,truth),'transition')
    check(np.array_equal(out,x[:,:3]@[1,64,4096]),'old output')
    return dict(raw=sha(model.dump().encode()),cost=m.cost,rows=len(u))


def fixture():
    schedules=[family(i) for i in range(3)]
    check(set.union(*(set(zip(*it)) for it in schedules))==set(product((-1,0,1),repeat=3)),
          'demand coverage')
    cases={k:[transition(k,v) for v in schedules] if k in LAWS[3:] else
           [transition(k,sorted(BASE) if k=='Rebind' else BASE)] for k in LAWS}
    codes=list(product(range(41),repeat=3))
    vals=[packed(z) for z in codes]
    check(np.array_equal(vm.decode(vals),codes) and [tuple(unpack(z)) for z in vals]==codes,'readout')
    for k in ('Rebind','Immediate','Confirm'):
        raw=vm.build(k,sorted(BASE) if k=='Rebind' else schedules[0]).dump().encode()
        m=Machine(raw)
        states=np.zeros((len(codes),len(m.initial)),int)
        states[:,:3]=codes
        after,out,_=m.tick(states,np.full(len(codes),10))
        check(np.array_equal(out,vals) and np.array_equal(after[:,:3],codes),'terminal packing')
    rate_err=0.
    tests=0
    for i,k in enumerate(LAWS):
        g=FIXTURE-i
        spec=world(g,k)
        check(spec==host.world(g,k) and legal(world(g,'Immediate')['recipe']),'sampling')
        w=goals(g)
        check(w==host.goals(g),'distribution')
        rng=Random(411+i)
        x=OPEN+[[rng.randrange(10) for _ in range(rng.randrange(9))] for j in range(30)]
        check(charges(x)==host.costs(x),'charge')
        y=replay(g,k,x)
        callback=host.sensor(g,spec)
        check(y==[callback(t) for t in x],'report')
        try:
            callback([])
        except ValueError:
            pass
        else:
            raise ValueError('quota')
        v=spec['recipe']
        words=x+w+[[0]*40,[0,1]*20]
        raw=vm.build(k,v).dump()
        data=[channels(k,v,u) for u in words]
        check(execute(raw.encode(),words)==data and np.array_equal(vm.execute(raw,words),data)
              and all(host.counts(spec,u)==t and host.bill(spec,u)==clean(spec,u)
                      for u,t in zip(words,data,strict=True)),'terminal counts')
        tests+=len(words)
        for n in (16,32):
            independent=head(data[:n],y[:n])
            fitted=vm.refit(data[:n],y[:n])
            rate_err=max(rate_err,float(np.max(np.abs(fitted-independent))))
            check(np.allclose(vm.predict(data,fitted),forecast(data,independent),rtol=0,atol=1e-9),
                  'head')
    check(rate_err<1e-10,'coefficient fit')
    count=sum(1 for z in product(range(3),repeat=10) if min(map(z.count,range(3)))>=2)
    return dict(cases=cases,checks=sum(item['rows'] for x in cases.values() for item in x),
                codes=len(codes),terminals=tests,rules=count,ordered=count*(count-1)*(count-2),
                fit_error=rate_err,fixture_groups=[FIXTURE-j for j in range(len(LAWS))],
                witness=witness(schedules[0]),joint=joint())


if __name__=='__main__':
    print(canonical(fixture()).decode())
