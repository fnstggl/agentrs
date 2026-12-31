"""Finite oracle for Pairs. Redraw display noise, conditioning on these goals."""
import argparse
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_world import HERE,archive,clean,goals,losses,require,world
    from .read_tape import verify
else:
    from read_world import HERE,archive,clean,goals,losses,require,world
    from read_tape import verify


def oracle(left,right):
    # Scale the two equal-prior channel laws by 160. The two targets are
    # nonnegative totals after the genie supplies the shared sign.
    table=np.column_stack([left,right])
    require(np.all((0<=table)&(table<=16)))
    question=np.arange(9)
    weights=1+71*(question[:,None]==[4,1])
    require(weights.sum()==160)
    charges=losses(np.arange(17)[:,None,None],table)
    risk=np.einsum('ijk,qk->ijq',charges,weights).min(0).sum()
    difference=int(losses(left,right).sum())
    require(risk==difference*9)
    return difference,int(risk)


def audit(root):
    rows=[]
    tapes={(t['g'],t['k']):t for t in archive(root,'buy-pairs')}
    for g,k in tapes:
        if k!='Issue':continue
        l,r=[tapes[g,m]for m in ('Issue','Extend')]
        (a,p),(b,q)=[verify(t,'pairs')for t in (l,r)]
        require(l['x']==r['x'] and a[2]==b[2] and p==q)
        left,right=[clean(s,l['x'])for s in (a,b)]
        require(np.flatnonzero(left!=right).tolist()==[2]and (left[2],right[2])==(4,1))
        y1,y2=l['y'][2]*p,r['y'][2]*p
        targets=[np.hstack([clean(s,x)for x in goals(g)])for s in (a,b)]
        diff,risk=oracle(*targets)
        rows.append([g,y1,y2,diff,risk])
    total=sum(a[-1]for a in rows)
    return dict(rows=rows,scale=160,denom=8*2048*160,weighted=total,q=1-total/(8*2048*160))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(audit(p.parse_args().root),sort_keys=True,separators=(',',':')))
