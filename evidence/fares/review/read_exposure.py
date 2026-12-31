"""Reference release verification and in-sample ceilings."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_world import HERE,DEFAULT,OPEN,archive,clean,eligible,losses,require,scalar,sha,targets,witness,world
    from .read_machine import inspect,lower,Machine,proof,replay
    from .read import capacity
else:
    from read_world import HERE,DEFAULT,OPEN,archive,clean,eligible,losses,require,scalar,sha,targets,witness,world
    from read_machine import inspect,lower,Machine,proof,replay
    from read import capacity


def scenes(g):
    one,e=[world(g,k)[0]for k in ('Issue','Extend')]
    i,j=one[2][0][:2]
    k=one[2][1][0]
    pair=[[4*i+3,4*q]+[3]*6 for q in (j,k)]
    probe=[4*i+3]+[4*i+1]*7
    for n,s in enumerate((one,e)):
        cert=proof(Machine(lower(s)),s)
        require(replay(cert,s,OPEN+pair+[probe]).tolist()==[8,4,7,8,(4,1)[n]])
    require(witness(one,e)==[0,1,1])
    return dict(orders=pair,question=probe)


def optimum(raw,y):
    bins=np.zeros((17,33),'i8')
    np.add.at(bins,(raw,y+16),1)
    fare=np.arange(33)
    cost=bins@np.minimum(abs(fare[:,None]-fare),4)
    rows=[[j,int(cost[j].argmin())-16,int(cost[j].min())]for j in range(17)if bins[j].sum()]
    points=int(2048-cost.min(axis=1).sum())
    require(points==capacity(raw,y))
    return dict(cost=rows,points=points)


def audit(root):
    stats=Counter()
    totals=defaultdict(list)
    checked=[]
    for t in archive(root,'exposure'):
        g,k=t['g'],t['k']
        s,sign=world(g,k)
        vm=t['body']
        require(t['sign']==sign and vm['s']==s)
        require(scenes(g)==t['pair'])
        x,y,code=targets(g,s,sign)
        require(code==t['goals'])
        size,start,raw=inspect(vm,OPEN,x)
        require(np.array_equal(raw*sign,y))
        expect=[scalar(s,q)for z in x for q in z.tolist()]
        require(raw.tolist()==expect)
        old=np.hstack([clean(DEFAULT,q)for q in x])
        direct=int(2048-losses(old*sign,y).sum())
        free=optimum(old,y)
        require((direct,free)==(t['old'],t['free']))
        require(t['truth']==2048 and t['wrong']==int(2048-losses(y+4,y).sum())==0)
        wrong_sign=int(2048-losses(-y,y).sum())
        eligible(t['compile'])
        eligible(t['cost'])
        totals[k].append([direct,free['points'],wrong_sign])
        for key in ('nodes','cells','charge','bytes'):
            stats['max_'+key]=max(stats['max_'+key],vm[key])
        stats['transitions']+=size
        stats['releases']+=1
        checked.append([g,k,vm['sha'],code,sign,start.tolist(),t['pair'],free,direct,wrong_sign])
    return dict(stats=stats,digest=sha(checked),q={k:(np.mean(z,axis=0)/2048).tolist()for k,z in totals.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(audit(p.parse_args().root),indent=2,sort_keys=True))
