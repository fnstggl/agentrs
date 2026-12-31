"""Two pairs of legal hypotheses with equal observations under both orientations."""
import argparse
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_world import HERE,archive,clean,display,fit,goals,require,sha,witness,world
else:
    from read_world import HERE,archive,clean,display,fit,goals,require,sha,witness,world


def check(root,index,n,s,t):
    r=archive(root,'buy-paired')[index]
    g,k=r['g'],r['k']
    x,y=r['x'][:n],r['y'][:n]
    law,sign=world(g,k)
    truth=clean(law,x)
    require(sorted(map(len,s))==sorted(map(len,law))==sorted(map(len,t)))
    a,b=(clean(spec,x)for spec in (s,t))
    require(np.array_equal(a,b))
    h,loss=fit(a,y)
    ht,true_loss=fit(truth,y)
    require(ht==sign)
    xgoal=np.vstack(goals(g))
    u,v=(display(clean(spec,xgoal),h)for spec in (s,t))
    points=np.argwhere(u!=v)
    i,j=map(int,points[0])
    # Each additional wrong level costs a factor (.95)/(.05/7) = 133.
    return dict(g=g,k=k,orders=n,prefix=sha([x,y]),first=s,second=t,
        predictions=sha(display(a,h).tolist()),least=loss[h],errors=loss,truth_errors=true_loss,
        likelihood_penalty_power=loss[h]-true_loss[ht],head=h,different=len(points),
        example=[i,j+31,int(u[i,j]),int(v[i,j])],shortest=witness(s,t))


def examples(root):
    return [
        check(root,9,16,
            [[5,14,15],[7,20,24],[8,21,29],[12,17,26],[13,28,30]],
            [[5,14,15],[7,20,24],[8,21,29],[12,17,23],[13,28,30]]),
        check(root,3,32,
            [[0,2,9,11,26],[3,4,8,12,16],[15,17,20,29,31]],
            [[2,9,11,26,28],[3,4,8,12,16],[15,17,20,29,31]])]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(examples(p.parse_args().root),sort_keys=True,separators=(',',':')))
