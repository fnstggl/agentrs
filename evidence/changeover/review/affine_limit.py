"""Disjoint affine-dependence certificates on existing starting-bin goals."""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations,combinations_with_replacement
from math import gcd
from pathlib import Path
import json
import sys
import numpy as np

if __package__:
    from . import check_switch as c
else:
    import check_switch as c

check=c.check
TOL=Fraction(2500001,1000000)


def verify(X,target,proof):
    # Input target entries are the archived binary64 cost values.
    used=set()
    gaps=[]
    for indices,coeff in proof:
        check(len(indices)==len(coeff)>=2 and len(set(indices))==len(indices),'cardinality')
        check(all(type(i) is int and i not in used and 0<=i<len(X) for i in indices),'reuse')
        check(all(type(t) is int and t!=0 for t in coeff) and sum(coeff)==0,'intercept')
        for j in range(3):
            check(sum(t*int(X[i][j]) for i,t in zip(indices,coeff))==0,'null contrast')
        ratio=abs(sum(t*Fraction(target[i]) for i,t in zip(indices,coeff)))/sum(map(abs,coeff))
        check(ratio>TOL,'insufficient margin')
        gaps.append(float(ratio))
        used.update(indices)
    return len(X)-len(proof),min(gaps,default=0.)


def volume(points):
    # det([1,x,y,z]) for a batch of four-row integer matrices.
    delta=points[:,1:]-points[:,:1]
    return np.einsum('ij,ij->i',delta[:,0],np.cross(delta[:,1],delta[:,2]))


def find(X,y):
    # Try exact count collisions and equal pair sums, with multiplicity.
    buckets=defaultdict(list)
    for i,j in combinations_with_replacement(range(len(X)),2):
        buckets[tuple(X[i]+X[j])].append((i,j))
    offers=[]
    for choices in buckets.values():
        for (i,j),(a,b) in combinations(choices,2):
            q=defaultdict(int)
            for u in (i,j):
                q[u]+=1
            for u in (a,b):
                q[u]-=1
            ids=sorted(u for u,v in q.items() if v)
            coeff=[q[u] for u in ids]
            gap=abs(sum(t*y[u] for u,t in zip(ids,coeff)))/sum(map(abs,coeff))
            if gap>float(TOL):
                offers.append((len(ids),-gap,ids,coeff))
    remaining=set(range(len(X)))
    cert=[]
    for size,score,ids,coeff in sorted(offers):
        if remaining.issuperset(ids):
            cert.append([ids,coeff])
            remaining.difference_update(ids)
    # Greedily try cofactors of five-row subsystems among remaining
    # goals. The sampling heuristic is independent of proof validity.
    rng=np.random.default_rng(98131)
    while len(remaining)>=5:
        ids=rng.choice(sorted(remaining),size=(8192,5))
        ids=np.sort(ids,axis=1)
        ids=ids[(np.diff(ids,axis=1)>0).all(axis=1)]
        if not len(ids):
            break
        mat=X[ids]
        minors=np.stack([(-1)**j*volume(np.delete(mat,j,axis=1)) for j in range(5)],axis=1)
        weight=np.abs(minors).sum(1)
        gap=np.abs((minors*y[ids]).sum(1))/np.maximum(1,weight)
        b=int(gap.argmax())
        if gap[b]<=float(TOL):
            break
        take=minors[b]!=0
        win=ids[b,take].tolist()
        coeff=minors[b,take].tolist()
        d=gcd(*coeff)
        cert.append([win,[v//d for v in coeff]])
        remaining.difference_update(win)
    return cert


def run(folder):
    parsed=[json.loads((folder/f'check-{name}.json').read_bytes()) for name in ('balanced','variance')]
    check(all([(z['g'],z['k']) for z in group]==
              [(g,k) for g in range(102300,102308) for k in c.LAWS] for group in parsed),'groups')
    records=[]
    ceilings={k:[] for k in c.LAWS[3:]}
    for row,twin in zip(*parsed,strict=True):
        g,k=row['g'],row['k']
        if k not in c.LAWS[3:]:
            continue
        words=c.goals(g)
        target=row['target']
        check(c.sha(words)==row['goal_sha']==twin['goal_sha'] and target==twin['target'],'frozen goals')
        X=np.array([c.channels('Original',c.BASE,w) for w in words],dtype=np.int64)
        cert=find(X,np.asarray(target))
        cap,gap=verify(X,target,cert)
        ceilings[k].append(cap)
        records.append(dict(g=g,k=k,goals=row['goal_sha'],labels=c.sha(target),proof=cert,
                            upper=cap,min_contrast=gap))
    return dict(ceilings=ceilings,sums={k:sum(v) for k,v in ceilings.items()},records=records)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('changeover')
    print(c.canonical(run(folder)).decode())
