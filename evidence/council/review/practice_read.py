"""Independent regeneration of the paid 12-role single-order practice corpus."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
import argparse
import gzip
import json
import math

LEVELS=(3,8,15)
START=[[0]*9,[0]+[1]*8]
FINAL=[[1,0,2,0,1,0,2,0,1],[2,0,1,0,2,0,1,0,2]]
PARTS=(('train',0,1000),('validate',1000,1064))


def check(ok,memo):
    if not ok:
        raise ValueError(memo)


def canonical(d):
    return json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(d):
    return sha256(d if isinstance(d,bytes) else canonical(d)).hexdigest()


def archive(path):
    raw=gzip.decompress(path.read_bytes())
    data=json.loads(raw)
    check(canonical(data)==raw,'canonical bytes')
    return data


def sample(stream,n):
    # Sample from a shrinking array for this small population.
    pool=list(range(1,13))
    out=[]
    for _ in range(n):
        slot=stream.randrange(len(pool))
        out.append(pool[slot])
        pool[slot]=pool[-1]
        pool.pop()
    return out


def words(seed):
    rng=Random(seed+200000)
    queries=[w.copy() for w in START]
    for _ in range(14):
        variant=rng.randrange(5)
        if variant<2:
            count=(3,9)[variant]
            queries.append(sample(rng,count)*(9//count))
        else:
            bank=list(range(13)) if variant==2 else sample(rng,6)
            queries.append([bank[rng.randrange(len(bank))] for _ in range(9)])
    queries.extend(sample(rng,2)+[1+rng.randrange(12) for _ in range(7)] for _ in range(14))
    return queries+[w.copy() for w in FINAL]


def events(x,priority,permit):
    clean=[]
    for w in x:
        owner=0
        a=[]
        for t in range(1,9):
            threshold=priority[w[owner]]
            if permit:
                threshold=min(threshold,priority[w[t-1]])
            wins=w[t]!=w[owner] and priority[w[t]]>threshold
            if wins:
                owner=t
            a.append(int(wins))
        clean.append(a)
    return clean


def signs(draw,p):
    a,b=draw.as_integer_ratio()
    return int(100*a<p*b)


def invert(y):
    # Distance from the known clean opener pattern. A tie stays direct.
    template=[[0]*8,[1]+[0]*7]
    wrong=sum(v!=u for a,b in zip(y[:2],template,strict=True) for v,u in zip(a,b,strict=True))
    return int(wrong>8)


def targets(paid):
    x,y=paid
    switch=invert(y)
    pairs=[[w[1],w[0]] for w in x[16:30]]
    labels=[r[0]^switch for r in y[16:30]]
    temporal=[v^switch for r in y[30:] for v in r[3::2]]
    return pairs,labels,temporal


def generated(h,i):
    seed=5100000+10000*h+i
    source=Random(seed)
    priority=[0]+sample(source,12)
    permit=source.getrandbits(1)
    low=LEVELS[source.randrange(3)]
    high=100-LEVELS[source.randrange(3)]
    flip=source.getrandbits(1)
    p=[100-low,100-high] if flip else [low,high]
    x=words(seed)
    z=events(x,priority,permit)
    check(z[:2]==[[0]*8,[1]+[0]*7],'opening')
    check(all(z[t][0]==int(priority[x[t][1]]>priority[x[t][0]]) for t in range(16,30)),
          'ordered comparison')
    check([q for word in z[-2:] for q in word[3::2]]==[permit]*6,'temporal probes')
    noise=Random(seed+400000)
    y=[[signs(noise.random(),p[bit]) for bit in row] for row in z]
    return [x,y],invert(y)!=flip


def prices(n):
    return dict(requests=n,resets=n,actions=11*n,tokens=9*n,fields=9*n,replies=8*n)


def meter(c):
    check(all(type(c[t]) in (int,float) and math.isfinite(c[t]) and c[t]>=0
              for t in ('cpu','wall')) and type(c['kib']) is int and c['kib']>0,'cost')


def verified(ledger,cache=None):
    check([(u['h'],u['part']) for u in ledger]==[(h,k) for h in range(8) for k,_,_ in PARTS],
            'split')
    seen=set()
    for index,unit in enumerate(ledger):
        h=index//2
        part,start,stop=PARTS[index%2]
        meter(unit)
        check(len(unit['units'])==stop-start and unit['prices']==prices((stop-start)*32),'tariff')
        total=[]
        billed=[]
        errors=0
        for i in range(start,stop):
            paid,misread=generated(h,i)
            errors+=misread
            sha=digest(paid)
            check(sha==unit['units'][i-start] and sha not in seen,'paid unit')
            seen.add(sha)
            total.append(paid)
            if cache is not None:
                raw=(cache/'practice'/str(h)/(str(i)+'.json')).read_bytes()
                obj=json.loads(raw)
                check(canonical(obj)==raw and obj['h']==h and obj['i']==i and
                      obj['paid']==paid,'saved unit')
                meter(obj['cost'])
                billed.append(obj['cost'])
        check(unit['sha']==digest(total),'batch digest')
        if cache is not None:
            check(max(c['kib'] for c in billed)==unit['kib'],'memory')
            for tag in ('cpu','wall'):
                check(sum(c[tag] for c in billed)==unit[tag],'time total')
        yield h,part,total,errors


def run(folder,cache=None):
    lines=archive(folder/'practice.json.gz')
    books={k:Counter() for k,_,_ in PARTS}
    totals=Counter()
    targets_by_split=[]
    for (h,part,paid,errors),line in zip(verified(lines,cache),lines,strict=True):
        t=[targets(r) for r in paid]
        books[part].update(line['prices'])
        books[part].update(dict(devices=len(paid),duels=14*len(paid),policy=6*len(paid),
              orientation_errors=errors,yes_duel=sum(sum(d) for _,d,_ in t),
              yes_policy=sum(sum(p) for _,_,p in t),
              repeats=sum(len(x)-len(set(map(tuple,x))) for x,y in paid)))
        totals.update(line['prices'])
        targets_by_split.append([h,part,line['sha'],digest(t)])
    return dict(archive=digest(lines),splits=books,purchases=totals,commitments=targets_by_split,
        recorded=dict(cpu=math.fsum(m['cpu'] for m in lines),wall=math.fsum(m['wall'] for m in lines),
                      peak_kib=max(m['kib'] for m in lines)))


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--source',type=Path,default=Path('council'))
    args.add_argument('--cache',type=Path)
    opt=args.parse_args()
    print(canonical(run(opt.source,opt.cache)).decode())
