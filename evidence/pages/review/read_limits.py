"""Examiner-only effect of true single style exchanges and changing the reference."""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import argparse
import json
import numpy as np
if __package__:
    from .read_world import HERE,archive,clean,goals,require,sha,validate,witness,world
else:
    from read_world import HERE,archive,clean,goals,require,sha,validate,witness,world


def class_maps(s):
    v=validate(s)
    mapping=[v,v]
    pairs=[]
    for i,j in combinations(range(28),2):
        if v[i]!=v[j]:
            z=v.copy()
            z[i],z[j]=z[j],z[i]
            mapping.append(z)
            pairs.append([i,j])
    require(len(mapping)==296)
    header=np.full(len(mapping),s[0]==3)
    header[1]=not header[0]
    return np.asarray(mapping,'i1'),header,pairs


def batch(s,x):
    ids,header,_=class_maps(s)
    tokens=np.asarray(x,'i8')
    current=ids[:,tokens//8]
    used=np.zeros((len(ids),len(x)),'i1')
    ref=np.zeros_like(used)
    bits=[]
    for i in range(tokens.shape[1]):
        h=(1+tokens[:,i]%8).astype('i1')
        v=current[:,:,i]
        u=used+h+4*((used!=0)&(ref!=v))
        mark=u>12
        ref=np.where((used==0)|mark|~header[:,None],v,ref)
        used=u-mark*(u-h)
        bits.append(mark)
    out=np.stack(bits,axis=2).astype('u1')
    require(np.array_equal(out[0],clean(s,x)))
    require(np.array_equal(out[1],clean([5-s[0],0,s[2]],x)))
    return out


@lru_cache(None)
def fresh(g,k):
    s,sign=world(g,k)
    stream=np.vstack(goals(g))
    bits=batch(s,stream)[:,:,1:].reshape(296,-1)
    changed=(bits!=bits[0]).sum(axis=1)
    actual=bits[0]^sign
    table=np.bincount(2*stream[:,1:].ravel()+actual,minlength=448).reshape(-1,2)
    immediate=int(table.max(axis=1).sum())
    old=clean([0,0,[]],stream)[:,1:].ravel()
    old_cap=int(np.bincount(2*old+actual,minlength=4).reshape(-1,2).max(axis=1).sum())
    return changed,immediate,old_cap


def census(t,n,out):
    s,flip=world(t['g'],t['k'])
    field,immediate,old_cap=fresh(t['g'],t['k'])
    x=out[:,:n]
    marks=(x!=x[0]).sum((1,2))
    losses=((x^flip)!=t['y'][:n]).sum((1,2))
    prof=np.minimum(losses,6*n-losses)
    same=np.flatnonzero(marks[2:]==0)+2
    equal=np.flatnonzero(prof[2:]==prof[0])+2
    better=np.flatnonzero(prof[2:]<prof[0])+2
    stats=[int(len(same)>0),len(same),int((field[same]>0).sum()),int(len(equal)>0),len(equal),
           int(len(better)>0),len(better),int(not marks[1]),int(prof[1]<=prof[0])]
    example=None
    if len(same):
        worst=int(same[field[same].argmax()])
        assignments,_,pairs=class_maps(s)
        candidate=[s[0],0,sorted(np.flatnonzero(assignments[worst]==j).tolist()for j in range(4))]
        require(witness(s,candidate))
        require(np.array_equal(clean(candidate,t['x'][:n]),x[0]))
        example=dict(g=t['g'],styles=pairs[worst-2],changed=int(field[worst]),
                     prefix=sha([t['x'][:n],t['y'][:n]]),loss=int(prof[0]))
    return stats,example,sha([marks.tolist(),prof.tolist(),field.tolist()])


def audit(root,b):
    grouped=defaultdict(list)
    examples={}
    effects=defaultdict(list)
    ties=[]
    for t in archive(root,'buy-'+b):
        g,k=t['g'],t['k']
        if k not in ('Neighbor','Header'):continue
        s,_=world(g,k)
        out=batch(s,t['x'])
        changed,immediate,old_cap=fresh(g,k)
        effects[k].append([immediate,old_cap,5888-int(changed[1])])
        for n in (16,32):
            stats,example,stamp=census(t,n,out)
            key=k+' '+str(n)
            grouped[key].append(stats)
            if example and (key not in examples or example['changed']>examples[key]['changed']):
                examples[key]=example
            ties.append([g,k,t['sha'],n,stamp])
    return dict(sha=sha(ties),examples=examples,
                counts={k:np.sum(v,axis=0).tolist()for k,v in grouped.items()},
                goals={k:(np.mean(v,axis=0)/5888).tolist()for k,v in effects.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('buyers',nargs='+')
    a=p.parse_args()
    print(json.dumps({b:audit(a.root,b)for b in a.buyers},sort_keys=True,separators=(',',':')))
