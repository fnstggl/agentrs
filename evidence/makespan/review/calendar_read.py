"""Independent precedence graph, D01 byte construction, and instrument readback."""
from collections import Counter
from itertools import product
from math import sin,cos,log,pi,sqrt
from pathlib import Path
from random import Random
import sys
import numpy as np
from bitcost.review.meter import allowed,timing,rational
from aliases.review.reference import Machine,canonical,sha,check
import gzip
import json

GROUPS=range(481600,481608)
LAWS=('Serial','Invert','Lane','Coupled','Handoff')
BUDGETS=(1,2,4,8,16,32)
NORMAL=[[0,1] for _ in range(24)]
FIXED=('passive','coverage')
INITIAL=[[],[7]]
THREE=INITIAL+[[7]*10]


def archive(folder,stage,buyer):
    raw=gzip.decompress((folder/f'{stage}-{buyer}.json.gz').read_bytes())
    rows=json.loads(raw)
    check(canonical(rows)==raw,'canonical')
    check([(r['g'],r['k']) for r in rows]==list(product(GROUPS,LAWS)),'membership')
    return rows


def world(g,k):
    r=Random(g)
    v=[]
    for _ in range(24):
        a=r.randrange(8)
        b=r.randrange(7)
        v.append([a,7 if a==b else b])
    bit=r.randrange(5)
    fee=10+8*r.random()
    rate=1+.25*r.random()
    flip=(-1)**r.getrandbits(1)
    return dict(v=v,bit=bit if k=='Lane' else 0,kind=k,fee=fee,unit=rate,
                sign={'Serial':1,'Invert':-1}.get(k,flip))


def noise(g):
    r=Random(300000+g)
    for _ in range(16):
        angle=2*pi*r.random()
        radius=sqrt(-2*log(1-r.random()))
        for f in (cos,sin):
            yield .09*(f(angle)*radius)


def legal(w,n=20):
    return type(w) is list and len(w)<=n and all(type(z) is int and 0<=z<192 for z in w)


def tariff(x):
    check(all(legal(w,10) for w in x),'length')
    p=sum(map(len,x))
    return dict(actions=p+2*len(x),jobs=p,fields=2*p,requests=len(x),resets=len(x),
                duration=p+sum(t&7 for w in x for t in w))


def total(w,kind,v,bit=0):
    if kind in LAWS[:2]:
        return 2*(len(w)+sum(z&7 for z in w))
    if kind=='Lane':
        lo=hi=0
        for z in w:
            if (z>>(3+bit))&1:
                hi+=1+(z&7)
            else:
                lo+=1+(z&7)
        return 2*max(lo,hi)
    # Longest path on a topologically ordered graph. Node zero is
    # reset, and each slot points at the last operation using it.
    weights=[0]
    predecessor=[0]*8
    coupled=kind=='Coupled'
    for z in w:
        a,b=v[z>>3]
        d=(z&7)+1
        left=weights[predecessor[a]]
        right=weights[predecessor[b]]
        predecessor[a]=len(weights)
        if coupled:
            weights.append(2*d+max(left,right))
        else:
            weights.append(left+d)
            weights.append(d+max(right,weights[-1]))
        predecessor[b]=len(weights)-1
    return max(weights)


def counts(m,words):
    return [total(w,m['kind'],m['v'],m['bit']) for w in words]


def price(s,raw):
    return [s['sign']*(s['fee']+s['unit']*q) for q in raw]


def schedule(buyer):
    r=Random(603172)
    if buyer=='passive':
        codes=[r.randrange(192) for _ in range(300)]
        return INITIAL+[codes[j:j+10] for j in range(0,300,10)]
    check(buyer=='coverage','policy')
    jobs=[]
    for _ in range(13):
        pool=list(range(24))
        while pool:
            j=r.randrange(len(pool))
            jobs.append(pool[j])
            pool[j]=pool[-1]
            pool.pop()
    codes=[8*j+r.randrange(8) for j in jobs[:290]]
    return THREE+[codes[j:j+10] for j in range(0,290,10)]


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


def goals(g):
    r=Random(g+800000)
    w=[[r.randrange(192) for _ in range(r.randrange(7)+14)] for _ in range(128)]
    check(len(set(map(tuple,w)))==128,'distinct')
    return w


def valid(v):
    return type(v) is list and len(v)==24 and all(type(q) is list and len(q)==2
           and q[0]!=q[1] and all(type(i) is int and 0<=i<8 for i in q) for q in v)


def build(m):
    kind,v,bit=m['kind'],m['v'],m['bit']
    check(kind in LAWS and valid(v) and type(bit) is int and 0<=bit<5,'model')
    # Assemble references directly in the serialized language, interning
    # previously emitted identical expressions.
    nodes=[]
    def node(*record):
        z=list(record)
        if z in nodes:
            return nodes.index(z)
        nodes.append(z)
        return len(nodes)-1
    def add(a,b):
        return node('combine',a,b)
    def equal(index,i):
        return node('compare',index,node('constant',i))
    def mux(index,n):
        src=node('read',0)
        for j in range(1,n):
            src=node('select',equal(index,j),node('read',j),src)
        return src
    def maximum(a,b):
        q=add(a,node('affine',b,-1,320))
        hit=equal(node('gather',q,[int(i>=320) for i in range(641)]),1)
        return node('select',hit,a,b)
    token=node('input')
    d=node('gather',token,list(range(1,9))*24+[0])
    job=node('gather',token,[i>>3 for i in range(192)]+[0])
    if kind in LAWS[:2]:
        cells=1
        out=node('read',0)
        node('write',0,add(out,add(d,d)))
    else:
        if kind=='Lane':
            cells=3
            u=node('gather',job,[(i>>bit)&1 for i in range(24)])
            finish=add(mux(u,2),add(d,d))
            for i in range(2):
                node('write',i,node('select',equal(u,i),finish,node('read',i)))
        else:
            cells=9
            a,b=[node('gather',job,list(side)) for side in zip(*v)]
            old=mux(a,8)
            other=mux(b,8)
            if kind=='Coupled':
                first=finish=add(maximum(old,other),add(d,d))
            else:
                first=add(old,d)
                finish=add(maximum(first,other),d)
            for i in range(8):
                left=equal(a,i)
                right=equal(b,i)
                fallback=node('select',right,finish,node('read',i))
                node('write',i,node('select',left,first,fallback))
        out=node('read',cells-1)
        node('write',cells-1,maximum(out,finish))
    return canonical(dict(nodes=nodes,out=out,initial=[0]*cells))


def execute(raw,words):
    vm=Machine(raw)
    check(vm.cost['nodes']<=240 and vm.cost['cells']<=24,'limits')
    check(all(legal(w) for w in words),'jobs')
    length=list(map(len,words))
    frame=np.full((len(words),max(length)+1),192,dtype=np.int64)
    for j,w in enumerate(words):
        frame[j,:len(w)]=w
    state=np.tile(vm.initial,(len(words),1))
    result=np.empty_like(frame)
    for i,q in enumerate(frame.T):
        state,result[:,i],_=vm.tick(state,q)
    values=result[np.arange(len(words)),length]
    check(values.min()>=0 and values.max()<=320,'terminal range')
    return values.tolist(),vm.cost


def terminal(m,words):
    raw=build(m)
    z,c=execute(raw,words)
    check(z==counts(m,words),'VM')
    check((m['ops'],m['cells'],m['bytes'])==(c['nodes'],c['cells'],c['bytes']),'size')
    check(sha(raw)==m['sha'],'program commitment')
    return z,c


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
        hits+=20*diff<=9*d*h
        gap=diff/(d*h)
        total+=gap
        pred=max(pred,abs(p-top/d))
        boundary=min(boundary,abs(gap-.45))
    check(len(target)==128 and hits==rec['hits'] and abs(total-rec['absolute'])<1e-8,'grade')
    check(head<1e-9 and pred<1e-8 and boundary>1e-9,'head')
    return head,pred,boundary


def witness(s,w):
    if s['kind'] not in LAWS[3:]:
        check(w is None,'static')
        return
    v=s['v']
    pairs=list(product(range(24),repeat=2))
    independent=next([i,j] for i,j in pairs if all(q not in v[j] for q in v[i]))
    linked=next([i,j] for i,j in pairs if v[i][1]==v[j][0] and v[i][0]!=v[j][1])
    u,h,a,b=[8*j+7 for j in independent+linked]
    short=[[u,u],[u,h]]
    long=[[u]*14,[u]*7+[h]*7]
    check((short,long,independent,linked)==(w['short'],w['long'],w['disjoint'],w['chain']),'witness')
    words=short+long+[[a,b],[b,a]]
    serial=build(dict(kind='Serial',v=NORMAL,bit=0))
    check(execute(serial,words)[0]==[32,32,224,224,32,32],'serial collision')
    for k,expected in [('Coupled',[32,16,224,112,32,32]),('Handoff',[24,16,120,64,32,16])]:
        p=dict(s,kind=k)
        out=execute(build(p),words)[0]
        check(out==counts(p,words)==expected==w['values'][k]+w['order'][k],'repair')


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
        changed=dict(s,v=[[(3*j+1)%8 for j in p] for p in s['v']])
        check(execute(build(changed),x+w)[0]==z,'permutation')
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
          over=over,first_difference=split,charges=totals,max_graph=max_cost,
          refits=len(e),hits=hits,max_head=float(e[:,0].max()),max_pred=float(e[:,1].max()),
          margin=float(e[:,2].min()))


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('makespan')
    print(canonical({b:review(root,b) for b in sys.argv[2:] or FIXED}).decode())
