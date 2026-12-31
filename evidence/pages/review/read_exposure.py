"""Rebuild the preflight collisions, behavioral checks and single-feature ceilings."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_machine import inspect,lower,proof,replay,Machine
    from .read_world import D01,HERE,OPEN,POINTS,archive,clean,eligible,require,scalar,sha,targets,witness,world
else:
    from read_machine import inspect,lower,proof,replay,Machine
    from read_world import D01,HERE,OPEN,POINTS,archive,clean,eligible,require,scalar,sha,targets,witness,world


def majority(v,y):
    # Count the two outcome histograms separately.
    index=np.ravel(v)
    a=np.bincount(index[y==0],minlength=int(index.max())+1)
    b=np.bincount(index[y==1],minlength=int(index.max())+1)
    return int(np.maximum(a,b).sum())


def distinguish(g):
    neighbor,header=(world(g,k)[0]for k in ('Neighbor','Header'))
    i,j=neighbor[2][0][0],neighbor[2][1][0]
    separate=[8*i,8*j+1,8*j+1,0,0,0]
    gap=[[q*8,8*j+7,0,0,0,0]for q in (j,i)]
    first=clean(D01,gap)
    require(first[:,1].tolist()==[0,0])
    rows=[]
    for s in (neighbor,header):
        compiled=proof(Machine(lower(s)),s)
        marks=replay(compiled,s,gap+[separate]+OPEN).tolist()
        require([z[1]for z in marks[:2]]==[0,1])
        require(marks[-2:]==clean(D01,OPEN).tolist())
        rows.append(marks[2])
    require(rows[0][:3]==[0,0,0]and rows[1][:3]==[0,0,1])
    require(witness(neighbor,header)==separate[:3])
    return dict(gap=gap,separate=separate,raw=rows)


def audit(root):
    stats=Counter()
    data=[]
    outcomes=defaultdict(list)
    for t in archive(root,'exposure'):
        g,k=t['g'],t['k']
        s,r=world(g,k)
        require(t['body']['s']==s and t['flip']==r)
        eligible(t['compile'])
        eligible(t['cost'])
        tests,y,key=targets(g,s,r)
        require(key==t['goals']and t['pair']==distinguish(g))
        x=np.vstack(tests)
        ref=np.array([scalar(s,row)for row in x.tolist()])
        require(np.array_equal(ref,clean(s,x)))
        size,paid,raw=inspect(t['body'],OPEN,tests)
        require(np.array_equal(raw^r,y))
        require(t['truth']==POINTS and t['wrong']==0 and not np.any((raw^(1-r))==y))
        old,states=clean(D01,x,True)
        q=x[:,1:]
        oldplus=np.stack([u for u,_ in states[:-1]],axis=1)*224+q
        hits=[majority(v,y)for v in (old[:,1:],q,oldplus)]
        require(hits==[t[k]for k in ('old','now','old_plus')])
        outcomes[k].append(hits)
        stats['bodies']+=1
        stats['transitions']+=size
        for field in ('charge','nodes','bytes','cells'):
            stats['max_'+field]=max(stats['max_'+field],t['body'][field])
        data.append([g,k,key,t['body']['sha'],r,hits,t['pair']])
    return dict(stats=stats,digest=sha(data),means={k:(np.mean(v,axis=0)/POINTS).tolist()
                                      for k,v in outcomes.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(audit(p.parse_args().root),sort_keys=True,indent=2))
