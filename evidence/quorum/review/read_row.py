"""Conditional identifiability after hiding a single legal row. Examiner only."""
from collections import Counter
from itertools import combinations
from pathlib import Path
from functools import lru_cache
import argparse
import json
import numpy as np
if __package__:
    from .read_world import (FULL,archive,digest,goals,require,scalar,world)
    from .read_tape import FIXED,once,verify
else:
    from read_world import (FULL,archive,digest,goals,require,scalar,world)
    from read_tape import FIXED,once,verify


@lru_cache(None)
def options(mode,i):
    slots=[j for j in range(12) if j!=i]
    if mode==3:
        return [(a,b,c) for a in slots for b,c in combinations(slots,2) if a not in (b,c)]
    return list(combinations(slots,3))


def normal(mode,line):
    if mode==3:
        return (line[0],*sorted(line[1:]))
    return tuple(sorted(line))


def bits(x):
    return tuple(sum(((int(m)>>j)&1)<<i for i,m in enumerate(x)) for j in range(12))


def pulse(mode,rows,last,now):
    prior=last if mode==3 else now
    def vote(a,b,c):
        return (a&b)|(c&(a^b))
    return tuple(vote(prior[i],now[j],now[k]) for i,j,k in rows)


def evolve(mode,rows,x,n):
    a=b=x
    for _ in range(n if mode!=1 else 1):
        a,b=b,pulse(mode,rows,a,b)
    return b


def all_outputs(mode,rows):
    # Bit j of each entry corresponds to initial board j. Complements
    # yield complemented responses so one half of the masks suffices.
    first=evolve(mode,rows,TRIALS,2)
    if mode==1:
        return first+first
    lag,now=pulse(mode,rows,TRIALS,TRIALS),first
    three=pulse(mode,rows,lag,now)
    four=pulse(mode,rows,now,three)
    five=pulse(mode,rows,three,four)
    return three+five


TRIALS=bits(range(2048))


def raw(z):
    return b''.join(a.to_bytes(256,'little') for a in z)


def indexes(g):
    where=[]
    for page,(_,words) in enumerate(goals(g)):
        for i in range(12):
            where.extend((12*page+i)*2048+np.minimum(words,FULL-words))
    return np.array(where)


def stats(table,idx):
    n=len(table)
    v=np.frombuffer(b''.join(table),dtype='u1').reshape(n,6144)
    q=np.unpackbits(v,axis=1,bitorder='little')
    field=q[:,idx]
    diff=(q!=q[0]).sum(1)
    distance=(field!=field[0]).sum(1)
    hits=field.sum(0)
    missing=np.minimum(hits,n-hits)
    total=q.sum(0)
    floor=int(np.minimum(total,n-total).sum())
    # If over half the field bits are unanimous, clairvoyant display
    # choices cannot improve on an ordinary posterior majority.
    count=int(np.count_nonzero(missing))
    extra=max(0,2*count-3072)*(n//2)
    loss=int(missing.sum())
    return dict(size=n,distinct=len(set(table)),different=int((diff>0).sum()),
                field=int((distance>0).sum()),worst=int(distance.max()),
                error=loss,uniform=floor,ambiguous=count,free=max(0,loss-extra))


def inspect(t):
    spec,flip=verify(t,'blind_read')
    m,rows=spec
    rows=[normal(m,r) for r in rows]
    truth=all_outputs(m,rows)
    field=indexes(t['g'])
    data=bits(t['x'])
    obs=bits([v^(flip*FULL) for v in t['y']])
    require(evolve(m,rows,data,2)==obs)
    record={n:[] for n in (16,32)}
    tally=0
    for i,line in enumerate(rows):
        live=[(line,raw(truth),True)]
        for v in options(m,i):
            if v==line:
                continue
            tally+=1
            trial=rows.copy()
            trial[i]=v
            a=evolve(m,trial,data,2)
            if any((x^y)&65535 for x,y in zip(a,obs)):
                continue
            live.append((v,raw(all_outputs(m,trial)),a==obs))
        for n in (16,32):
            support=[(v,c) for v,c,kept in live if n==16 or kept]
            r=stats([p for _,p in support],field)
            if r['different']:
                line2,word=next((ln,s) for ln,s in support if s!=support[0][1])
                b=(int.from_bytes(word,'little')^int.from_bytes(support[0][1],'little'))
                pos=(b&-b).bit_length()-1
                j,pos=divmod(pos,2048)
                tick=3 if j<12 else 5
                trial=rows.copy()
                trial[i]=line2
                z1,z2=[scalar([m,list(map(list,w))],pos,tick)^(FULL*flip) for w in (rows,trial)]
                require((z1^z2)&(1<<(j%12)))
                r['example']=[list(line2),pos,tick,z1,z2]
            record[n].append(r)
    require(tally==12*(len(options(m,0))-1))
    if m==1:
        for n in record:
            require([r['size'] for r in record[n]]==once(t['x'][:n],t['y'][:n]))
    return record


def summarize(rowsets,law):
    a=Counter()
    for group in rowsets:
        live=ambig=changed=False
        for row in group:
            live|=bool(row['size']>1)
            ambig|=bool(row['different'])
            changed|=bool(row['field'])
            a['alternatives']+=row['size']-1
            a['any_mask']+=row['different']
            a['field']+=row['field']
            a['direction_certified']+=row['ambiguous']<=1536
            a['largest_field_gap']=max(a['largest_field_gap'],row['worst'])
            a['sites']+=1
        a['groups_with_alternative']+=live
        a['groups_with_disagreement']+=ambig
        a['groups_with_field_disagreement']+=changed
    for key,weight in (('error',3072),('free',3072),('uniform',49152)):
        q=1.-sum(r[key]/r['size'] for group in rowsets for r in group)/(weight*a['sites'])
        a[key+'_ceiling']=round(q,10)
        if law=='Once' and key!='free':
            a['all_hidden_'+key]=round(1-12*(1-q),10)
    return dict(a)


def audit(root,b):
    summary={}
    rows={}
    for t in archive(root,'buy-'+b):
        if t['k'] in ('Keep','Code'):
            continue
        data=inspect(t)
        for n,group in data.items():
            rows.setdefault(f"{t['k']} {n}",[]).append(group)
    for name,groups in rows.items():
        require(len(groups)==8)
        summary[name]=summarize(groups,name.split()[0])
    examples={name:next(([g,i,*r['example']] for g,sets in enumerate(groups)
                     for i,r in enumerate(sets) if 'example' in r),None)
              for name,groups in rows.items()}
    return dict(summary=summary,witnesses=examples,digest=digest(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('buyers',nargs='*',default=FIXED)
    a=p.parse_args()
    print(json.dumps({b:audit(a.root,b) for b in a.buyers},sort_keys=True,separators=(',',':')))
