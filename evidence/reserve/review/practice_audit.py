"""Rebuild every paid small-workshop history from its specification."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import argparse
import gzip
import json
import math
from reserve.review import hall

ROOT=Path(hall.__file__).resolve().parents[1]
CACHE=ROOT.parent/'work'/'.cache'/'reserve'/'practice'
GROUPS=range(8)
PARTS=[('train',range(1000)),('validate',range(1000,1064))]
OPEN=[[0]*14,[1]+[0]*13]
PAIRS=list(combinations(range(1,15),2))
FREE=[sum(1<<mask for mask in range(256) if not mask&(1<<v)) for v in range(8)]


def check(valid,msg):
    if not valid:
        raise ValueError(msg)


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(obj):
    return sha256(obj if isinstance(obj,bytes) else canonical(obj)).hexdigest()


def read(path):
    raw=gzip.decompress(path.read_bytes())
    obj=json.loads(raw)
    check(raw==canonical(obj),'archive encoding')
    return obj


def bill(n):
    return dict(actions=16*n,tokens=14*n,replies=14*n,orders=n,resets=n)


def telemetry(c):
    check(type(c['kib']) is int and c['kib']>0 and
          all(type(c[v]) in (int,float) and math.isfinite(c[v]) and c[v]>=0
              for v in ('cpu','wall')),'meter')


def choose(gen,n,size=14):
    pool=list(range(size))
    draws=[]
    for _ in range(n):
        j=gen.randrange(len(pool))
        draws.append(pool[j]+1)
        pool[j]=pool[-1]
        pool.pop()
    return draws


def installation(seed):
    r=Random(seed)
    indices=choose(r,14,16)
    roles=tuple(((t-1)//4,4+(t-1)%4) for t in indices)
    fill=bool(r.randrange(2))
    flip=r.getrandbits(1)
    check(len(set(roles))==14 and all(0<=i<4<=j<8 for i,j in roles),'two banks')
    omitted=list(set(range(1,17))-set(indices))
    a,b=[divmod(t-1,4) for t in omitted]
    adjacent=a[0]==b[0] or a[1]==b[1]
    return roles,fill,flip,adjacent


def session(gen,shape):
    if shape==0:
        return [1+gen.randrange(14) for _ in range(14)]
    if shape==1:
        return choose(gen,14)
    if shape in (2,3):
        pool=choose(gen,7 if shape==2 else 10)
        doubled=14-len(pool)
        return [v for k in pool[:doubled] for v in (k,k)]+pool[doubled:]
    pool=choose(gen,7)
    return [pool[gen.randrange(7)] for _ in range(14)]


def schedule(seed):
    r=Random(seed+1000000)
    data=list(OPEN)
    styles=[]
    for _ in range(14):
        styles.append(r.randrange(5))
        data.append(session(r,styles[-1]))
    # 16 of 91 invokes CPython's rejection branch.
    selected=[]
    while len(selected)<16:
        i=r.randrange(len(PAIRS))
        if i not in selected:
            selected.append(i)
    data.extend([a,a,b,b]+[0]*10 for a,b in (PAIRS[i] for i in selected))
    return data,styles


def simulate(roles,fill,w):
    # Bit i encodes a complete matching occupying the bench set in i's binary expansion.
    possible=1
    observations=[]
    for v in w:
        candidate=0
        if v:
            for bench in roles[v-1]:
                candidate|=(possible&FREE[bench])<<(1<<bench)
        yes=bool(candidate) and (fill or all(candidate&mask for mask in FREE))
        observations.append(int(yes))
        if yes:
            possible=candidate
    return observations


def regenerate(h,i,verify_hall=False):
    seed=7200000+10000*h+i
    roles,fill,flip,adjacent=installation(seed)
    x,styles=schedule(seed)
    y=[]
    for t,w in enumerate(x):
        active=fill or t>=16
        z=simulate(roles,active,w)
        if verify_hall:
            expected=hall.play(w,('fill' if active else 'reserve',roles))
            check(bytes(z)==expected,'available sets versus Hall constraints')
        y.append([r^flip for r in z])
    return [x,y],(roles,fill,flip,adjacent,styles)


def targets(paid):
    x,y=paid
    check(type(x) is type(y) is list and len(x)==len(y)==32 and x[:2]==OPEN,'session count')
    check(all(type(w) is list and len(w)==14 and all(type(v) is int and 0<=v<=14 for v in w)
              for w in x),'orders')
    check(all(type(r) is list and len(r)==14 and all(type(v) is int and 0<=v<=1 for v in r)
              for r in y),'displays')
    flip=y[0][0]
    check(y[0]==[flip]*14 and y[1]==[1-flip]+[flip]*13,'calibration')
    out=[]
    for w,r in zip(x[16:],y[16:],strict=True):
        a,b=w[0],w[2]
        check(0<a<b and w==[a,a,b,b]+[0]*10 and
              r[:3]==[1-flip]*3 and r[4:]==[flip]*10,'future format')
        out.append((a,b,1^flip^r[3]))
    check(len({(a,b) for a,b,_ in out})==16,'pair sampling')
    return out


def related(words):
    # With only two distinct nonidle classes so far, the second second
    # occurrence tests whether their doubled placements fit (Fill).
    result=set()
    for w in words:
        seen=Counter()
        for v in w:
            if not v:
                continue
            seen[v]+=1
            if len(seen)>2:
                break
            if len(seen)==2 and min(seen.values())>=2:
                result.add(tuple(sorted(seen)))
                break
    return result


def describe(paid,details,counts):
    data=targets(paid)
    x,y=paid
    roles,fill,flip,adjacent,styles=details
    check(y[0][0]==flip,'orientation')
    counts.update(workshops=1,fill=int(fill),reverse=flip,adjacent_omissions=int(adjacent),
                  future_pairs=len(data),denied=sum(t[2] for t in data))
    for k in styles:
        counts['shape_'+str(k)]+=1
    repeats=related(x[:16])
    direct=0
    for a,b,denied in data:
        check(denied==int(bool(set(roles[a-1])&set(roles[b-1]))),'incidence supervision')
        direct+=int(fill and (a,b) in repeats)
    counts.update(directly_probed=direct,devices_repeated=int(direct>0))
    return data


def larger():
    counts=[]
    for g in range(388700,388708):
        r=Random(g)
        for _ in range(24):
            r.randrange(10)
        jobs=r.sample(list(combinations(range(10),2)),24)
        support=set(jobs)
        check(support==set(hall.world(g,'Reserve')[0][1])==set(hall.world(g,'Fill')[0][1]),
              'shared larger graph')
        tri=sum(set(combinations(u,2))<=support for u in combinations(range(10),3))
        check(tri and len(set(v for job in jobs for v in job))==10,'larger nonbipartite graph')
        counts.append(tri)
    return counts


def partition(row,h,part,indices,cache,counts,seen):
    check(set(row)=={'h','part','sha','prices','units','cpu','wall','kib'},'ledger schema')
    check((row['h'],row['part'])==(h,part) and len(row['units'])==len(indices),'split coverage')
    telemetry(row)
    check(row['prices']==bill(32*len(indices)),'price')
    records,targets_seen,trace=[],[],[]
    for i,lock in zip(indices,row['units'],strict=True):
        paid,meta=regenerate(h,i,True)
        check(digest(paid)==lock and lock not in seen,'paid experiment lock')
        seen.add(lock)
        targets_seen.append(describe(paid,meta,counts))
        records.append(paid)
        if cache is not None:
            raw=(cache/str(h)/f'{i}.json').read_bytes()
            obj=json.loads(raw)
            check(canonical(obj)==raw and set(obj)=={'h','i','paid','cost'} and
                  (obj['h'],obj['i'])==(h,i) and obj['paid']==paid,'local purchased data')
            check(set(obj['cost'])=={'cpu','wall','kib'},'local cost fields')
            telemetry(obj['cost'])
            trace.append(obj['cost'])
    check(row['sha']==digest(records),'history commitment')
    if trace:
        check(all(row[k]==sum(c[k] for c in trace) for k in ('cpu','wall')) and
              row['kib']==max(c['kib'] for c in trace),'original charge total')
    return [row['sha'],digest(targets_seen)]


def audit(root=ROOT,cache=None):
    totals={name:Counter() for name,_ in PARTS}
    seen=set()
    rows=[]
    archives=[]
    for h in GROUPS:
        ledger=read(root/f'practice-{h}.json.gz')
        check(len(ledger)==2,'partition count')
        rows.extend(ledger)
        archives.append([partition(block,h,k,indices,cache,totals[k],seen)
                         for (k,indices),block in zip(PARTS,ledger,strict=True)])
    return dict(archives=archives,partitions=totals,larger_triangles=larger(),
                charges=bill(32*len(seen)),measure=dict(
                  peak_kib=max(v['kib'] for v in rows),
                  cpu=math.fsum(v['cpu'] for v in rows),wall=math.fsum(v['wall'] for v in rows)))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--cache',type=Path,help='optional original checkpoints with historical meter fields')
    opt=cli.parse_args()
    print(canonical(audit(ROOT,opt.cache)).decode())
