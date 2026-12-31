"""Independent instrument, trace charges and acquisition readback."""
from collections import Counter
from itertools import product
from math import sin,cos,sqrt,log,pi,isfinite
from pathlib import Path
from random import Random
import sys
import json
import gzip

from aliases.review.reference import check,canonical,sha

LAWS=('Plain','Invert','Rotate','Follow','Bridge')
NORMAL=[8]*8+[24]*8
GROUPS=range(263100,263108)
OPEN=[[],[0]]
BUDGETS=(1,2,4,8,16,32)
FIXED=('passive','coverage')


def archive(folder,stage,buyer):
    body=gzip.decompress((folder/f'{stage}-{buyer}.json.gz').read_bytes())
    data=json.loads(body)
    check(body==canonical(data),'canonical archive')
    check([(d['g'],d['k']) for d in data]==list(product(GROUPS,LAWS)),'groups')
    return data


def world(g,k):
    r=Random(g)
    v=[(8+r.randrange(25))*(-1)**r.getrandbits(1) for _ in range(16)]
    shift=1+r.randrange(15)
    if k in LAWS[:2]:
        v=NORMAL.copy()
    if k=='Rotate':
        v=NORMAL[shift:]+NORMAL[:shift]
    bias=30+20*r.random()
    slope=.9+(1.1-.9)*r.random()
    polarity=(-1)**r.getrandbits(1)
    return dict(k=k,v=v,bias=bias,slope=slope,sign={'Plain':1,'Invert':-1}.get(k,polarity))


def noise(g):
    r=Random(g+200000)
    for _ in range(16):
        theta=2*pi*r.random()
        rad=sqrt(-2*log(1-r.random()))
        for z in (cos(theta),sin(theta)):
            yield .14*(z*rad)


def goals(g):
    r=Random(g+900000)
    return [[r.randrange(64) for _ in range(12+r.randrange(5))] for _ in range(128)]


def valid(word,limit=16):
    return type(word) is list and len(word)<=limit and all(type(q) is int and 0<=q<64 for q in word)


def routes(reads,writes,v,line):
    # Index zero is permanent rest. The old cell is sampled before writing.
    old=[0,0,0]
    energy=0
    for q in line:
        which=q>>5
        delta=v[q&15]*(1-2*((q>>4)&1))
        base=old[reads[which]]
        energy+=delta*delta+base*base-2*base*delta
        if writes[which]:
            old[writes[which]]=delta
    return energy


def energy(k,v,line):
    check(valid(line) and len(v)==16 and k in LAWS,'trace')
    if k in LAWS[:3]:
        return sum(v[q&15]**2 for q in line)
    return routes((1,2) if k=='Follow' else (2,1),(1,2),v,line)


def display(s,values):
    return [s['sign']*(s['bias']+s['slope']*(e/1024)) for e in values]


def tariff(x):
    check(all(valid(w,10) for w in x),'purchase limits')
    m=sum(map(len,x))
    return dict(requests=len(x),resets=len(x),pulses=m,actions=m+2*len(x))


def schedule(buyer):
    if buyer=='passive':
        gen=Random(626773)
        codes=[gen.randrange(64) for _ in range(300)]
        return list(OPEN)+[codes[i:i+10] for i in range(0,300,10)]
    if buyer=='coverage':
        a=list(OPEN)+[[16*(i%2) for i in range(10)],[0]+[48]*9]
        for q in (*range(1,16),*range(17,30)):
            a.append([((j&1)*32) + (q if j%4>=2 else 0) for j in range(10)])
        return a
    return None


def allowed(cost,limit=15):
    check(all(isfinite(cost[t]) and cost[t]>=0 for t in ('wall','cpu')) and
          type(cost['kib']) is int and cost['kib']>0,'resources')
    return cost['cpu']<=limit and cost['kib']<=4194304


def clock(records):
    return dict(cpu=sum(u['cpu'] for u in records),max_cpu=max(u['cpu'] for u in records),
                wall=sum(u['wall'] for u in records),peak=max(u['kib'] for u in records))


def evidence(row,buyer):
    g,k,d=row['g'],row['k'],row['data']
    x,y=d['x'],d['y']
    check(len(x)==len(y)==32 and x[:2]==OPEN and sha([x,y])==row['sha'],'history')
    check(row['bill']=={str(n):tariff(x[:n]) for n in BUDGETS},'bill')
    if buyer in FIXED:
        check(x==schedule(buyer) and d['events']==[] and d['work']==dict(probes=32),'schedule')
    s=world(g,k)
    expected=display(s,[energy(k,s['v'],word) for word in x])
    check([a+e for a,e in zip(expected,noise(g),strict=True)]==y,'signals')
    return x,y


def coverage(g,x):
    # Condition on the timing and oriented anchor. Search each literal
    # independently within the signed generating support.
    site=world(g,'Follow')
    v=site['v']
    a=v[0]
    doubled=[(a-(v[w[2]&15] if w[2]<16 else -v[w[2]&15]))**2 for w in x[4:]]
    h=[a*a+4*d for d in doubled]
    follow=[0,a*a,37*a*a,2*a*a]+[2*z for z in h]
    bridge=[0,a*a,10*a*a,37*a*a]+h
    for law,want in zip(LAWS[3:],(follow,bridge)):
        check(want==[energy(law,v,z) for z in x],'closed form')
        check(want==[energy(law,[-u for u in v],z) for z in x],'gauge')
    sizes={}
    for n in (16,32):
        count=1
        alternatives={}
        for i in range(1,16):
            q=[(w[2]<16,t) for w,t in zip(x[4:n],doubled) if (w[2]&15)==i]
            options=[b for b in range(-32,33) if abs(b)>=8 and
                     all((a-(b if forward else -b))**2==t for forward,t in q)]
            check(v[i] in options,'truth')
            count*=len(options)
            if n==32 and len(options)>1:
                check(i in (14,15) and set(options)=={v[i],2*a-v[i]},'reflection')
                alternatives[i]=2*a-v[i]
        sizes[str(n)]=count
    check(len(alternatives)<=1,'pair scope')
    witnesses=[]
    for j,b in alternatives.items():
        other=v.copy()
        other[j]=b
        for k in LAWS[3:]:
            check([energy(k,v,w) for w in x]==[energy(k,other,w) for w in x],'tape collision')
            test=goals(g)
            actual=display(site,[energy(k,v,w) for w in test])
            rival=display(site,[energy(k,other,w) for w in test])
            gaps=[abs(u-t) for u,t in zip(actual,rival)]
            check(min(abs(z-1.5) for z in gaps)>1e-10,'tolerance boundary')
            separated=sum(z>1.5 for z in gaps)
            witnesses.append([k,j,b,separated,gaps.index(max(gaps)),max(gaps),256-separated])
    return dict(g=g,sizes=sizes,witnesses=witnesses)


def restart(rows,cache=None):
    # Recreate the continuation from an independently rebuilt prefix,
    # excluding timing fields. Each case starts from rest.
    history=[]
    for segment in (rows[:7],rows[7:]):
        for r in segment:
            g,k=r['g'],r['k']
            x=schedule('passive')
            s=world(g,k)
            q=display(s,[energy(k,s['v'],w) for w in x])
            y=[a+e for a,e in zip(q,noise(g))]
            history.append(dict(g=g,k=k,bill={str(n):tariff(x[:n]) for n in BUDGETS},
                           sha=sha([x,y]),data=dict(x=x,y=y,events=[],work=dict(probes=32))))
    expected=[{k:v for k,v in r.items() if k!='cost'} for r in rows]
    check(history==expected,'resumed semantics')
    if cache:
        for u in expected:
            saved=json.loads((cache/f"{u['g']}-{u['k']}.json").read_bytes())
            saved.pop('cost')
            check(saved==u,'atomic rows')
    return dict(cut=7,first=sha(expected[:7]),remaining=sha(expected[7:]),joined=sha(expected))


def review(folder,buyer):
    rows=archive(folder,'tapes',buyer)
    counts=Counter()
    totals={str(n):Counter() for n in BUDGETS}
    observed={}
    for row in rows:
        x,y=evidence(row,buyer)
        observed[row['g'],row['k']]=(x,y)
        counts.update(tapes=1,purchases=len(x),over=int(not allowed(row['cost'])))
        for n,b in row['bill'].items():
            totals[n].update(b)
    split=[]
    twins=[]
    for g in GROUPS:
        (a,m),(b,n)=(observed[g,k] for k in LAWS[3:])
        i=next((j for j in range(32) if m[j]!=n[j]),32)
        check(i>=2 and a[:i+1]==b[:i+1],'coupled observations')
        split.append(i+1)
        if buyer=='coverage':
            twins.append(coverage(g,a))
    result=dict(archive=sha(rows),prices=totals,totals=counts,clock=clock([t['cost'] for t in rows]),
                first_difference=split,coverage=twins)
    if buyer=='passive':
        result['parity']=restart(rows)
    return result


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('pulses')
    print(canonical({k:review(folder,k) for k in sys.argv[2:] or FIXED}).decode())
