"""Independent reset/charge semantics, byte construction, and reference readback."""
from collections import Counter
import gzip
from itertools import product
import json
from math import sin,cos,log,pi,sqrt,isfinite
from pathlib import Path
from random import Random
import sys
import numpy as np
from aliases.review.reference import Machine,canonical,sha,check

GROUPS=range(355200,355208)
LAWS=('Raw','Reverse','Level','Delta','Trend')
BUDGETS=(1,2,4,8,16,32)
NORMAL=[i//6 for i in range(36)]
FIXED=('passive','coverage')
INITIAL=[[],[15]]
FOUR=INITIAL+[[15,0]*5,[7,14]]


def archive(folder,stage,buyer):
    raw=gzip.decompress((folder/f'{stage}-{buyer}.json.gz').read_bytes())
    rows=json.loads(raw)
    check(canonical(rows)==raw,'canonical')
    check([(r['g'],r['k']) for r in rows]==list(product(GROUPS,LAWS)),'membership')
    return rows


def allowed(cost,limit=15):
    check(all(isfinite(cost[t]) and cost[t]>=0 for t in ('cpu','wall')) and
          type(cost['kib']) is int and cost['kib']>0,'resources')
    return cost['cpu']<=limit and cost['kib']<=4194304


def timing(items):
    costs=[a['cost'] for a in items]
    return dict(cpu=sum(d['cpu'] for d in costs),wall=sum(d['wall'] for d in costs),
                peak_kib=max(d['kib'] for d in costs),max_cpu=max(d['cpu'] for d in costs))


def world(g,k):
    r=Random(g)
    v=NORMAL.copy()
    for j in range(35,0,-1):
        i=r.randrange(j+1)
        v[i],v[j]=v[j],v[i]
    level=r.randrange(15)+1
    fee=24+16*r.random()
    rate=.9+(1.1-.9)*r.random()
    flip=(-1)**r.getrandbits(1)
    return dict(v=v,level=level if k=='Level' else 0,kind=k,fee=fee,unit=rate,
                sign={'Raw':1,'Reverse':-1}.get(k,flip))


def noise(g):
    r=Random(100000+g)
    for _ in range(16):
        angle=2*pi*r.random()
        radius=sqrt(-2*log(1-r.random()))
        for f in (cos,sin):
            yield .12*(f(angle)*radius)


def legal(w,n=24):
    return type(w) is list and len(w)<=n and all(type(z) is int and 0<=z<576 for z in w)


def tariff(x):
    check(all(legal(w,10) for w in x),'length')
    p=sum(map(len,x))
    return dict(actions=p+2*len(x),records=p,fields=2*p,requests=len(x),resets=len(x))


def gamma(r):
    # Fold positives and negatives about zero. With signed index z,
    # floor(log2(1+z)) is the unsigned bit length of abs(r).
    j=1+2*abs(r)-(r<0)
    return 1+2*sum(j>=b for b in (2,4,8,16,32))


TABLE=tuple(gamma(i) for i in range(-30,31))


def bit_count(w,kind,v,level=0):
    # Each record receives a predictor from the last two values
    # for its own anonymous class. Store (level, first difference).
    states=[(0,0)]*6
    total=0
    for token in w:
        idx=v[token>>4]
        value=token&15
        last,diff=states[idx]
        predicted=last if kind=='Delta' else last+diff if kind=='Trend' else level
        total+=TABLE[value-predicted+30]
        states[idx]=(value,value-last)
    return total


def counts(m,words):
    return [bit_count(w,m['kind'],m['v'],m['level']) for w in words]


def price(s,raw):
    return [s['sign']*(s['fee']+s['unit']*q) for q in raw]


def schedule(buyer):
    r=Random(147172)
    if buyer=='passive':
        codes=[r.randrange(576) for _ in range(300)]
        return INITIAL+[codes[j:j+10] for j in range(0,300,10)]
    check(buyer=='coverage','policy')
    channels=[]
    for _ in range(8):
        pool=list(range(36))
        while pool:
            j=r.randrange(len(pool))
            channels.append(pool[j])
            pool[j]=pool[-1]
            pool.pop()
    data=[16*i+r.randrange(16) for i in channels[:280]]
    return FOUR+[data[j:j+10] for j in range(0,280,10)]


def measured(g,k,x):
    s=world(g,k)
    return [u+d for u,d in zip(price(s,counts(s,x)),noise(g),strict=True)]


def evidence(row,buyer):
    g,k,d=row['g'],row['k'],row['data']
    x,y=d['x'],d['y']
    check(len(x)==len(y)==32 and x[:2]==INITIAL and sha([x,y])==row['sha'],'prefix')
    check(row['bill']=={str(n):tariff(x[:n]) for n in BUDGETS},'tariff')
    if buyer in FIXED:
        check(x==schedule(buyer) and d['events']==[] and d['work']==dict(probes=32),'schedule')
    check(measured(g,k,x)==y,'prices')
    return x,y


def resume(rows,cache=None):
    clean=[{k:v for k,v in t.items() if k!='cost'} for t in rows]
    segments=[]
    for chunk in (clean[:8],clean[8:]):
        segment=[]
        for r in chunk:
            x=schedule('passive')
            y=measured(r['g'],r['k'],x)
            data=dict(x=x,y=y,work=dict(probes=32),events=[])
            segment.append(dict(g=r['g'],k=r['k'],bill={str(n):tariff(x[:n]) for n in BUDGETS},
                                data=data,sha=sha([x,y])))
            if cache:
                z=json.loads((cache/f"{r['g']}-{r['k']}.json").read_bytes())
                z.pop('cost')
                check(z==r,'saved unit')
        check(segment==chunk,'resume')
        segments.append(sha(segment))
    return dict(cut=8,parts=segments,whole=sha(clean))


def goals(g):
    r=Random(g+800000)
    w=[[r.randrange(576) for _ in range(r.randrange(7)+18)] for _ in range(128)]
    check(len(set(map(tuple,w)))==128,'distinct')
    return w


def balanced(v):
    return type(v) is list and all(type(z) is int for z in v) and sorted(v)==NORMAL


def build(m):
    law,v,level=m['kind'],m['v'],m['level']
    check(law in LAWS and balanced(v) and type(level) is int and
          (1<=level<=15 if law=='Level' else level==0),'model')
    # Direct construction in the serialized language. Canonical node
    # reuse is explicit only for the six address tests and cell reads.
    nodes=[['input'],['gather',0,list(range(16))*36+[0]]]
    def emit(*parts):
        nodes.append(list(parts))
        return len(nodes)-1
    layers={'Delta':1,'Trend':2}.get(law,0)
    if layers:
        address=emit('gather',emit('gather',0,[i>>4 for i in range(576)]+[0]),v)
        tests={}
        source=1
        past=[]
        for a in range(0,layers*6,6):
            prev=[emit('read',a)]
            tail=prev[0]
            for j in range(1,6):
                if not a:
                    tests[j]=emit('compare',address,emit('constant',j))
                prev.append(emit('read',a+j))
                tail=emit('select',tests[j],prev[j],tail)
            if not a:
                tests[0]=emit('compare',address,emit('constant',0))
            for j in range(6):
                emit('write',a+j,emit('select',tests[j],source,prev[j]))
            past.append(tail)
            source=tail
        p=past[0] if layers==1 else emit('combine',emit('affine',past[0],2,0),
                                                      emit('affine',past[1],-1,0))
    else:
        p=emit('constant',level)
    idx=emit('combine',1,emit('affine',p,-1,30))
    length=emit('gather',idx,list(TABLE))
    result=emit('read',6*layers)
    emit('write',6*layers,emit('combine',result,length))
    return canonical(dict(nodes=nodes,out=result,initial=[0]*(1+6*layers)))


def execute(raw,words):
    vm=Machine(raw)
    check(vm.cost['nodes']<=192 and vm.cost['cells']<=20,'limits')
    check(all(legal(w) for w in words),'blocks')
    n=len(words)
    length=list(map(len,words))
    frame=np.full((n,max(length)+1),576,dtype=np.int64)
    for j,w in enumerate(words):
        frame[j,:len(w)]=w
    state=np.tile(vm.initial,(n,1))
    result=np.empty_like(frame)
    for i,q in enumerate(frame.T):
        state,result[:,i],_=vm.tick(state,q)
    values=result[np.arange(n),length]
    check(values.min()>=0 and values.max()<=264 and np.all(values%2==np.array(length)%2),
          'charge range')
    return values.tolist(),vm.cost


def terminal(m,words):
    raw=build(m)
    z,c=execute(raw,words)
    check(z==counts(m,words),'VM')
    check((m['ops'],m['cells'],m['bytes'])==(c['nodes'],c['cells'],c['bytes']),'size')
    check(sha(raw)==m['sha'],'program commitment')
    return z,c


def rational(values,y):
    # Exact normal equations with denominator shared by intercept and slope.
    n=len(y)
    check(len(values)==len(y)>0 and values[0]==0,'origin')
    nums=[a.as_integer_ratio() for a in y]
    unit=max(d for v,d in nums)
    a=[v*(unit//d) for v,d in nums]
    sx,sy=sum(values),sum(a)
    h=n*(1+sum(x*x for x in values))-sx*sx
    b=n*(sum(x*z for x,z in zip(values,a))+(1 if y[0]>=0 else -1)*unit)-sx*sy
    return sy*h-b*sx,b*n,n*h*unit


def assess(rec,digest,z,y,target):
    n=len(y)
    check(rec['sha']==digest and rec['values']==z[:n]+z[32:],'raw')
    a,b,d=rational(z[:n],y)
    head=max(abs(v/d-u) for v,u in zip((a,b),rec['head'],strict=True))
    pred=0.
    boundary=10.
    hits=0
    total=0.
    for q,p,r in zip(z[32:],rec['pred'],target,strict=True):
        u,h=r.as_integer_ratio()
        top=a+b*q
        diff=abs(h*top-u*d)
        hits+=5*diff<=4*d*h
        gap=diff/(d*h)
        total+=gap
        pred=max(pred,abs(p-top/d))
        boundary=min(boundary,abs(gap-.8))
    check(len(target)==128 and hits==rec['hits'] and abs(total-rec['absolute'])<1e-8,'grade')
    check(head<1e-9 and pred<1e-8 and boundary>1e-9,'head')
    return head,pred,boundary


def witness(s,w):
    if s['kind'] not in LAWS[3:]:
        check(w is None,'no temporal witness')
        return
    v=s['v']
    hit,miss=[next(j for j in range(1,36) if (v[0]==v[j])==b) for b in (True,False)]
    pair=[[3,8],[4,4]]
    test=[[7,16*i+14] for i in (hit,miss)]
    long=[a+[16*miss]*16 for a in pair]
    check((w['pair'],w['test'],w['long'])==(pair,test,long),'witness')
    words=pair+test+long
    base=build(dict(kind='Raw',v=NORMAL,level=0))
    charge=execute(base,words)[0]
    check(charge[::2]==charge[1::2],'raw collision')
    for k,expected in [('Delta',[12,8,14,16,28,24]),('Trend',[10,14,8,16,26,30])]:
        m=dict(s,kind=k)
        values=execute(build(m),words)[0]
        quotes=price(s,values)
        check(values==counts(m,words)==expected and min(abs(a-b) for a,b in
              zip(quotes[::2],quotes[1::2]))>1.6,'separation')
        check(w['outcomes'][k]==dict(values=values,prices=quotes),'proof')


def review(folder,buyer):
    rows=archive(folder,'tapes',buyer)
    refs=archive(folder,'grade-oracle',buyer)
    totals={str(n):Counter() for n in BUDGETS}
    hits={k:[0]*6 for k in LAWS}
    latest={}
    errors=[]
    max_cost=Counter()
    over=0
    for row,f in zip(rows,refs,strict=True):
        x,y=evidence(row,buyer)
        over+=int(not allowed(row['cost']))
        allowed(f['cost'],float('inf'))
        for n,unit in row['bill'].items():
            totals[n].update(unit)
        k,g=row['k'],row['g']
        latest[k,g]=x,y
        s=world(g,k)
        w=goals(g)
        t=price(s,counts(s,w))
        check(f['goal_sha']==sha(w) and f['target']==t and f['exact']==128 and
              f['wrong']==0 and min(map(abs,t))>.4,'goal sentinel')
        witness(s,f['proof'])
        z,c=terminal(dict(s,ops=f['ops'],cells=f['cells'],bytes=f['bytes'],
                          sha=f['caps']['32']['sha']),x+w)
        for a,b in c.items():
            max_cost[a]=max(max_cost[a],b)
        check(execute(build(dict(s,v=[(1-j)%6 for j in s['v']])),x+w)[0]==z,'permutation')
        check(set(f['caps'])==set(map(str,BUDGETS)),'caps')
        for j,n in enumerate(BUDGETS):
            rec=f['caps'][str(n)]
            errors.append(assess(rec,f['caps']['32']['sha'],z,y[:n],t))
            hits[k][j]+=rec['hits']
    split=[]
    for g in GROUPS:
        (a,u),(b,v)=(latest[k,g] for k in LAWS[3:])
        i=next((i for i in range(32) if u[i]!=v[i]),32)
        check(i>=2 and a[:i+1]==b[:i+1],'coupled')
        split.append(i+1)
    e=np.array(errors)
    return dict(archives=[sha(rows),sha(refs)],cost=timing(rows),oracle=timing(refs),
          restart=resume(rows) if buyer=='passive' else None,over=over,first_difference=split,
          charges=totals,max_graph=max_cost,refits=len(e),hits=hits,max_head=float(e[:,0].max()),
          max_pred=float(e[:,1].max()),margin=float(e[:,2].min()))


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('bitcost')
    print(canonical({b:review(root,b) for b in sys.argv[2:] or FIXED}).decode())
