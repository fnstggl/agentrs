"""Reconstruct simulator records without importing the source or subject code."""
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
from random import Random

if __package__:
    from . import hall as h,bench_mix as mix
else:
    import hall as h,bench_mix as mix

check = h.check
FIXED = ('uniform','distinct','doubled')


def canonical(value):
    return json.dumps(value,separators=(',',':'),sort_keys=True,allow_nan=False).encode()


def digest(z):
    return hashlib.sha256(z if type(z) is bytes else canonical(z)).hexdigest()


def same(a,b,message):
    check(canonical(a)==canonical(b),message)


def read(root,stem):
    data = gzip.decompress((Path(root)/(stem+'.json.gz')).read_bytes())
    items = json.loads(data)
    check(data==canonical(items) and [(q['g'],q['k']) for q in items]==list(h.KEYS),'case census')
    return dict(zip(h.KEYS,items))


def timing(items):
    rows = list(items)
    for row in rows:
        check(all(type(row[k]) in (int,float) and math.isfinite(row[k]) and row[k]>=0
                  for k in ('cpu','wall')) and type(row['kib']) is int and row['kib']>0,'clock bounds')
    return dict(cpu=math.fsum(r['cpu'] for r in rows),wall=math.fsum(r['wall'] for r in rows),
                peak_cpu=max(r['cpu'] for r in rows),peak_kib=max(r['kib'] for r in rows))


def eligible(item,cap):
    return item['cpu']<=cap and item['kib']<=524288


def orders(name):
    rng = Random(400601+FIXED.index(name))
    result = list(h.OPEN)
    for _ in range(30):
        if name=='uniform':
            word = [1+rng.randrange(24) for _ in range(14)]
        else:
            support = list(h.CLASSES)
            word = []
            repetitions = 2 if name=='doubled' else 1
            for i in range(14//repetitions):
                j = rng.randrange(len(support))
                word += [support[j]]*repetitions
                support[j] = support[-1]
                support.pop()
        result.append(word)
    return result


def labels(row,m,flip,length):
    x,y = row['x'],row['y']
    check(len(x)==len(y)==(32 if length==14 else 128),'sessions')
    check(all(type(w) is list and len(w)==length for w in x),'session width')
    z = h.evaluate(x,m)
    target = h.display(z,flip)
    same(y,[list(target[j:j+length]) for j in range(0,len(target),length)],'displayed outcomes')
    return target


def head(raw,y):
    bins = Counter(zip(raw,y,strict=True))
    return [int(bins[0,1]>bins[0,0]),int(bins[1,1]>=bins[1,0])]


def classify(v,z):
    return bytes(v[t] for t in z)


def minimum_errors(z,y):
    bins = Counter(zip(z,y,strict=True))
    return sum(min(bins[t,0],bins[t,1]) for t in (0,1))


def cases(root):
    records = read(root,'goals')
    totals = {}
    for key,row in records.items():
        same(row['x'],h.goals(key[0]),'goal generation')
        m,flip = h.world(*key)
        target = labels(row,m,flip,24)
        old = h.world(key[0],'Keep')[0]
        before = h.evaluate(row['x'],old)
        floor = minimum_errors(before,target)
        check((floor==0)==(key[1] in h.CASES[:2]),'old behavior on held goals')
        totals.setdefault(key[1],[]).append(floor)
        if key[1] in h.CASES[-2:]:
            early = ([1],[11]) if key[1]=='Reserve' else ([1,1],[1,0])
            old_z,new_z = [[h.play(w+[1],v)[-1] for w in early] for v in (old,m)]
            check(old_z[0]==old_z[1] and new_z[0]!=new_z[1],'state collision')
    return records,dict(sha=digest(list(records.values())),errors_at_best_old_head=totals,
                        decisions=40*128*24,meter=timing(t['cost'] for t in records.values()))


def history(t,name,seen):
    m,flip = h.world(t['g'],t['k'])
    x,y = t['x'],t['y']
    check(x[:2]==h.OPEN and t['sha']==digest([x,y]),'history')
    target = labels(t,m,flip,14)
    same(t['prices'],{str(n):dict(actions=16*n,resets=n,orders=n,tokens=14*n,replies=14*n)
                      for n in (16,32)},'tariff')
    check(len(t['log'])==32,'action records')
    fixed = name in FIXED
    if fixed:
        same(x,orders(name),'fixed schedule')
    for j,row in enumerate(t['log']):
        work = row['work']
        if fixed or j<2:
            same(work,{},'uninformed actions')
        elif name=='mix':
            same([x[j],work],mix.replay(x,y,j),'Mix decision')
        reference = digest([x[:j],y[:j],x[j],work])
        check(row['before']==reference,'decision commitment')
        prefix = digest([x[:j],y[:j]])
        check(seen.setdefault(prefix,reference)==reference,'common prefix')
    return target


def tapes(root,name):
    records = read(root,'tapes-'+name)
    seen,prices = {},{n:Counter() for n in ('16','32')}
    for key,row in records.items():
        history(row,name,seen)
        for n,p in row['prices'].items():
            prices[n].update(p)
    times = []
    for g in h.GROUPS:
        a,b = [records[g,k] for k in ('Reserve','Fill')]
        n = next((i for i in range(32) if a['y'][i]!=b['y'][i]),None)
        stop = n+1 if n is not None else 32
        check(a['x'][:stop]==b['x'][:stop] and stop>2,'paired acquisition')
        times.append(n+1 if n is not None else None)
    return records,dict(sha=digest(list(records.values())),decisions=40*32*14,prices=prices,
                        prefixes=len(seen),first_difference=times,
                        meter=timing(row['cost'] for row in records.values()))
