"""Local examiner diagnostic at the true assignment, after all measurements."""
import argparse
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_tape import FIXED
    from .read_world import HERE,archive,clean,display,fit,goals,require,sha,validate,witness,world
else:
    from read_tape import FIXED
    from read_world import HERE,archive,clean,display,fit,goals,require,sha,validate,witness,world


def neighbors(s):
    groups=validate(s)
    w=len(groups[0])
    require(len(groups)*w==15 and all(len(g)==w for g in groups))
    a=sum(s,[])
    rows=[a]
    for i in range(15):
        for v in range(32):
            if v not in a:
                z=a.copy()
                z[i]=v
                rows.append(z)
    for i in range(15):
        for j in range(i):
            if i//w!=j//w:
                z=a.copy()
                z[i],z[j]=z[j],z[i]
                rows.append(z)
    return np.array(rows).reshape(-1,len(s),w)


def canonical(z):
    return sorted(sorted(row)for row in z.tolist())


def responses(x,z):
    # One row for each distinct clean model, before orientation.
    raw=np.asarray(x,dtype='u1')
    ticks=np.arange(raw.shape[1]-31)+31
    windows=raw[:,ticks[:,None]-np.arange(32)].reshape(-1,32)
    values=windows.T[z]
    med=np.sort(values,axis=2)[:,:,z.shape[2]//2]
    return np.sort(med,axis=1)[:,z.shape[1]//2]


def census(t):
    g=t['g']
    s,sign=world(g,t['k'])
    z=neighbors(s)
    paid=responses(t['x'],z)
    require(paid[0].tolist()==clean(s,t['x']).ravel().tolist())
    report={}
    field=np.vstack(goals(g))
    expected=clean(s,field)
    for n in (16,32):
        val=paid[:,:4*n]
        y=np.ravel(t['y'][:n])
        losses=np.stack([(display(val,f)!=y).sum(axis=1)for f in (0,1)],axis=1)
        costs=losses.min(axis=1)
        oriented=losses.argmin(axis=1)
        match=np.all(val==val[0],axis=1)
        eq=np.all(losses==losses[0],axis=1)
        witness_pair=None
        candidates=[]
        distinct={}
        for i,pred in enumerate(val):
            key=pred.tobytes()
            if key in distinct:
                j=distinct[key]
                candidates.append((int(costs[i]),int(j!=0),i,j))
            else:
                distinct[key]=i
        if candidates:
            for cost,not_true,i,j in sorted(candidates):
                left,right=canonical(z[j]),canonical(z[i])
                sign0,sign1=int(oriented[j]),int(oriented[i])
                require(sign0==sign1 and np.array_equal(losses[i],losses[j]))
                a,b=clean(left,field),clean(right,field)
                where=np.argwhere(a!=b)
                if not len(where):
                    continue
                row,pos=map(int,where[0])
                require(np.array_equal(clean(left,t['x'][:n]),clean(right,t['x'][:n])))
                witness_pair=dict(left=left,right=right,true_included=(j==0),
                    errors=cost,sign=sign0,goal=[row,pos+31],
                    raw=[int(a[row,pos]),int(b[row,pos])],disagreements=len(where))
                break
        ambiguity=np.flatnonzero(match[1:])+1
        differs=[]
        for i in ambiguity:
            u=canonical(z[i])
            gap=np.count_nonzero(clean(u,field)!=expected)
            require(witness(s,u))
            differs.append(int(gap))
        counts=[]
        for region in (slice(1,256),slice(256,None)):
            counts.append([int(test[region].sum())for test in
                           (match,eq,costs==costs[0],costs<costs[0])])
        report[n]=dict(counts=counts,truth_loss=int(costs[0]),true_polarity=sign,
            fitted=int(oriented[0]),pairs=len(candidates),pair=witness_pair,goal_gaps=differs)
    return report


def run(root,buyer):
    rows=[]
    groups={}
    pairs={}
    for t in archive(root,'buy-'+buyer):
        if t['k']not in ('Wide','Deep'): continue
        v=census(t)
        rows.append([t['sha'],v])
        for n,d in v.items():
            key=t['k']+' '+str(n)
            if key not in groups:
                groups[key]=np.zeros(14,dtype=int)
            groups[key]+=np.array([*sum(d['counts'],[]),bool(d['goal_gaps']),sum(z>0 for z in d['goal_gaps']),
                                d['pairs'],d['pair']is not None,d['truth_loss'],d['fitted']!=d['true_polarity']])
            pair=d['pair']
            if pair:
                x=dict(pair,g=t['g'],truth_loss=d['truth_loss'])
                def order(item):
                    return not item['true_included'],item['errors']-item['truth_loss'],item['errors']
                if key not in pairs or order(x)<order(pairs[key]):
                    pairs[key]=x
    return dict(census=sha(rows),groups={k:a.tolist()for k,a in groups.items()},examples=pairs)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('buyers',nargs='*',default=FIXED)
    args=p.parse_args()
    print(json.dumps({b:run(args.root,b)for b in args.buyers},sort_keys=True,separators=(',',':')))
