"""Verify every saved obstruction plus the unsuccessful shuffled attempts."""
from collections import Counter
from itertools import product,permutations
from pathlib import Path
from random import Random
import base64
import json
import lzma
import math
import sys

import numpy as np

if __package__:
    from . import check_width as w
else:
    import check_width as w

check=w.check
PATTERNS=('1100001101111110','0011111111100001')


def prefix(law,edges,scale,sign):
    lines=[[0],[1],[0]*16,[1]*16]
    def answer(batch):
        return [w.value(z,scale,sign) for z in w.measurements(batch,law,edges)]
    y=answer(lines)
    variant=int(16*abs(y[0])-abs(y[2])<=8)
    check(variant==int(edges[0]%3!=edges[0]//3),'anchor classification')
    extension=[[2*g*int(b)+(i<8) for i,b in enumerate(PATTERNS[variant])] for g in range(1,13)]
    values=answer(extension)
    if variant:
        check(any(abs(v)!=abs(y[2])+scale[1] for v in values[:6]),'early stopping')
    check({u//2 for a in lines+extension for u in a}==set(range(13)),'visited glyphs')
    return [lines+extension,y+values]


def clone_table(record,scan):
    key,law=record['key'],record['kind']
    _,alphabet,scale,sign=w.font(key,law)
    words=w.goals(key)
    check(len(set(map(tuple,words)))==128,'duplicate goals')
    fixed=[[len(line) for line in words],[sum(x%2 for x in line) for line in words]]
    paid=prefix(law,alphabet,scale,sign)
    check(record['prefix']==paid==[scan['tape']['x'][:16],scan['tape']['y'][:16]],'scan consistency')
    check(w.sha(paid)==scan['paid16'],'scan commitment')
    frequency=Counter()
    table=[]
    for permutation in permutations(range(13,18)):
        tail=tuple(alphabet[i] for i in permutation)
        frequency[tail]+=1
        e=alphabet[:13]+list(tail)
        check(prefix(law,e,scale,sign)==paid,'changed prefix on clone')
        table.append([w.value(z,scale,1) for z in w.measurements(words,law,e)])
    check(len(set(frequency.values()))==1 and sum(frequency.values())==120,'clone multiplicity')
    check(w.sha(table)==record['truth'] and w.sha([sign*a for a in table[0]])==scan['reference'],
          'clone widths')
    check(min(map(min,table))>2 and max(map(max,table))<=816,'magnitude and clipping')
    return np.array(table),np.array(fixed),len(frequency)


def misses(column):
    # Largest contiguous sorted set with diameter at most two.
    y=sorted(column)
    i=best=0
    for j,val in enumerate(y):
        while val-y[i]>2:
            i+=1
        best=max(best,1+j-i)
    return len(y)-best


def rational(M,r):
    # Exact Gauss-Jordan reduction on [M | J], clearing denominators at each step.
    B=[list(map(int,row))+[int(i==j) for j in range(4-r,4)] for i,row in enumerate(M)]
    for k in range(4):
        pivot=next((i for i in range(k,4) if B[i][k]),None)
        if pivot is None:
            return False
        B[k],B[pivot]=B[pivot],B[k]
        for i in range(4):
            if k==i or B[i][k]==0:
                continue
            row=[B[k][k]*x-B[i][k]*y for x,y in zip(B[i],B[k],strict=True)]
            g=math.gcd(*row)
            B[i]=[a//g for a in row]
    scale=math.lcm(*(row[i] for i,row in enumerate(B)))
    A=[[a*(scale//row[i]) for a in row[4:]] for i,row in enumerate(B)]
    for s in product((-1,1),repeat=r):
        weight=sum(abs(sum(a*b for a,b in zip(row,s,strict=True))) for row in A)
        if 151*weight>=100*scale:
            return False
    return True


def passing(M,r):
    # Exact polynomial recurrence from traces, avoiding explicit cofactors.
    M=np.asarray(M,dtype=np.int64)
    check(M.shape[1:]==(4,4) and 0<=M.min()<=M.max()<=816 and r in (2,4),'matrix domain')
    eye=np.eye(4,dtype=np.int64)
    P=eye
    for degree in range(1,5):
        B=M@P
        diagonal=B.trace(axis1=1,axis2=2)
        coeff,remainder=np.divmod(diagonal,degree)
        check(not remainder.any(),'integer recurrence')
        scaled_identity=coeff[:,None,None]*eye
        if degree<4:
            P=scaled_identity-B
    check(np.array_equal(B,scaled_identity),'exact inverse identity')
    signs=np.array(list(product((-1,1),repeat=r)),dtype=np.int64).T
    maxima=np.abs(P[:,:,4-r:]@signs).sum(axis=1).max(axis=1)
    return 151*maxima<100*np.abs(coeff)


def inspect(record,field,r,Y,Z):
    seed=record['key']*100+(10 if record['kind']=='Fuse' else 0)+r
    rng=Random(seed)
    rows=rng.sample(range(120),120)
    groups=record[field]
    check(len(groups)==120//r,'group count')
    chosen=attempted=accepted=0
    used=set()
    for j,(ids,selected) in enumerate(groups):
        check(ids==rows[r*j:r*j+r],'fixed row grouping')
        matrix=Y[ids] if r==4 else np.vstack((Z,Y[ids]))
        permutations=[rng.sample(range(128),128) for _ in range(16)]
        candidates=np.array(permutations).reshape(-1,4)
        mask=passing(matrix.T[candidates].transpose(0,2,1),r)
        attempted+=len(candidates)
        accepted+=int(mask.sum())
        remaining=set(range(128))
        retained=[]
        for q in candidates[mask].tolist():
            if remaining.issuperset(q):
                retained.append(q)
                remaining.difference_update(q)
        check(retained==selected,'greedy replay')
        for q in selected:
            cells=set(product(ids,q))
            check(len(cells)==r*4 and used.isdisjoint(cells),'overlapping scored cells')
            used.update(cells)
            check(rational(matrix[:,q],r),'rational obstruction')
            chosen+=1
    return chosen,accepted,attempted


def run(root):
    packed=base64.b64decode((root/'rank.json.xz.b64').read_bytes())
    data=lzma.decompress(packed)
    trials=json.loads(data)
    check(data==w.canonical(trials),'canonical certificates')
    scans=json.loads((root/'review/scan_check.json').read_text())['rows']
    scan={(row['key'],row['kind']):row for row in scans}
    expected=[(g,law) for g in range(61200,61208) for law in ('Touch','Fuse')]
    check([(z['key'],z['kind']) for z in trials]==expected,'challenge coverage')
    results,attempts=[],{f:Counter() for f in ('pairs','free')}
    totals={name:Counter() for name in ('Touch','Fuse')}
    for rec in trials:
        g,k=rec['key'],rec['kind']
        Y,Z,count=clone_table(rec,scan[g,k])
        missing=[misses(a) for a in Y.T]
        check(missing==rec['early'],'column bound')
        row=dict(key=g,kind=k,distinct=count,early=sum(missing))
        for field,r in [('pairs',2),('free',4)]:
            row[field],ok,n=inspect(rec,field,r,Y,Z)
            attempts[field].update(saved=row[field],passing=ok,candidates=n)
        totals[k].update(cells=Y.size,early=row['early'],pairs=row['pairs'],free=row['free'])
        results.append(row)
    summary=dict(cells=120*128,rows=results,sha=w.sha(data))
    check(w.canonical(summary)+b'\n'==(root/'rank.json').read_bytes(),'rank summary')
    return dict(sha=summary['sha'],prefix_replies=16*120*16,goal_widths=16*120*128,
                challenges=attempts,separate_miss_bounds=totals)


if __name__=='__main__':
    print(w.canonical(run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('spacing'))).decode())
