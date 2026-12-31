"""Check clean preflight measurements, single-age ceilings and short collisions."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read import capacity,targets
    from .read_machine import inspect
    from .read_world import (HERE,OPEN,archive,certificate,clean,display,eligible,
                             minimal,require,scalar,sha,validate,world)
else:
    from read import capacity,targets
    from read_machine import inspect
    from read_world import (HERE,OPEN,archive,certificate,clean,display,eligible,
                            minimal,require,scalar,sha,validate,world)


def context(left,right):
    def ages(v):
        return [j for j in range(32)if v>>j&1]
    a,b=[set(minimal(validate(s)))for s in (left,right)]
    require(all(v.bit_count()==6 for v in a|b))
    marks=min(map(ages,a-b),key=lambda q:(q[-1],q))
    x=[([7*int(j in marked)for j in reversed(range(32))]+[0,0,0])for marked in (marks[:-1],marks)]
    z,y=(clean(s,x)[:,0].tolist()for s in (left,right))
    require(z==[0,7]and y==[0,0]and x[0][31:]==x[1][31:])
    # In this antichain of equal-sized terms, every changed set is pivotal.
    return dict(marks=marks,age=marks[-1],x=x,first=z,other=y,mass=[len(a),len(b)])


def audit(root):
    stats=Counter()
    groups=defaultdict(list)
    receipts=[]
    for t in archive(root,'exposure'):
        g,k=t['g'],t['k']
        s,r=world(g,k)
        require(s==t['body']['s']and t['flip']==r)
        eligible(t['compile'])
        eligible(t['cost'])
        streams,actual,digest=targets(g,s,r)
        require(t['goals']==digest)
        require(t['truth']==4096 and t['wrong']==0)
        all_x=np.vstack(streams)
        direct=np.ravel([scalar(s,w)for w in all_x.tolist()])
        require(np.array_equal(display(direct,r),actual))
        changed=k in ('Wide','Deep')
        pair=None
        if changed:
            partner=world(g,'Deep' if k=='Wide'else 'Wide')[0]
            pair=context(s,partner)
            require(clean(partner,OPEN).tolist()==[[0]*4,[7]*4])
        require(pair==t['pair'])
        x=OPEN if pair is None else OPEN+pair['x']
        trials,paid,raw=inspect(t['body'],x,streams)
        require(paid[:2].tolist()==[[0]*4,[7]*4])
        if changed:
            require(paid[2:,0].tolist()==[0,7])
        require(np.array_equal(raw,direct)and not np.any(display(raw,1-r)==actual))
        table=np.zeros((8,8),int)
        np.add.at(table,(all_x[:,31:].ravel(),actual),1)
        require(t['old']==table.tolist())
        lag=[all_x[:,31-j:63-j].ravel()for j in range(32)]
        sizes=[capacity(v,actual)for v in lag]
        costs=[max(int((display(v,h)==actual).sum())for h in (0,1))for v in lag]
        require(costs[0]==t['old_polarity']and sizes[0]==t['old_free']and max(sizes)==t['age_free'])
        cert=certificate(s)
        stats['records']+=1
        stats['pairs']+=int(changed)
        stats['binary_rows']+=trials
        for tag in ('charge','nodes','bytes','cells'):
            stats['max_'+tag]=max(stats['max_'+tag],t['body'][tag])
        groups[k].append([costs[0],sizes[0],max(costs),max(sizes)])
        receipts.append([g,k,digest,t['body']['sha'],cert,pair,costs,sizes])
    return dict(stats=stats,sha=sha(receipts),average={k:(np.mean(v,axis=0)/4096).tolist()
                                                   for k,v in groups.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(audit(p.parse_args().root),sort_keys=True,indent=2))
