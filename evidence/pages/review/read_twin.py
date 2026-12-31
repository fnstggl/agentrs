"""Paired frozen ceiling for the eight development prefixes on Rival."""
import argparse
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_world import HERE,POINTS,archive,clean,require,sha,targets
    from .read_tape import verify
else:
    from read_world import HERE,POINTS,archive,clean,require,sha,targets
    from read_tape import verify


def bound(a,b):
    """Exact maximum hits across two binary vectors with either sign allowed."""
    require(a.shape==b.shape and a.ndim==1 and a.size and
            np.isin(a,(0,1)).all() and np.isin(b,(0,1)).all())
    diff=int(np.count_nonzero(a!=b))
    return diff,2*a.size-min(diff,a.size-diff)


def initial(a,b):
    return next((i+1 for i,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y),None)


def audit(root):
    def records(name):
        return {(v['g'],v['k']):v for v in archive(root,name+'-rival')}
    tapes=records('buy')
    stages=[(records(m),records('grade-'+m))for m in ('base','alt')]
    rows=[]
    checked=0
    identical=0
    cold={}
    paired={}
    for g,k in tapes:
        if k!='Neighbor':continue
        keys=[(g,k),(g,'Header')]
        a,b=[tapes[key]for key in keys]
        (u,r),(v,c)=[verify(t,'rival')for t in (a,b)]
        require(r==c and u[2]==v[2])
        pos=initial(a['y'],b['y'])
        act=initial(a['x'],b['x'])
        require(pos is not None and pos>16 and act==pos+1 and initial(a['events'],b['events'])==act)
        for field in ('x','y','events','seals'):
            require(a[field][:16]==b[field][:16])
        x=a['x'][:pos]
        left=clean(u,x)
        right=clean(v,x)
        require(initial(left.tolist(),right.tolist())==pos)
        require(np.array_equal(left^right,np.array(a['y'][:pos])^np.array(b['y'][:pos])))
        ux,y,_=targets(g,u,r)
        vx,z,_=targets(g,v,c)
        require(all(np.array_equal(q,t)for q,t in zip(ux,vx,strict=True)))
        diff,upper=bound(y,z)
        rows.append(dict(g=g,identical_sha=sha([x[:16],a['y'][:16]]),
                         first_reply=pos,first_action=act,diff=diff,max_hits=upper))
        for fits,grades in stages:
            i,j=[fits[key]['arms']for key in keys]
            si,sj=[grades[key]['arms']for key in keys]
            for name in i:
                if name.endswith('-cold'):
                    hits=sum(h[name]['32']['hits']for h in (si,sj))
                    cold[name]=cold.get(name,0)+hits
                    continue
                require(i[name]['sha']==j[name]['sha']and i[name]['prefix']==j[name]['prefix'])
                identical+=1
                for deadline in ('16','32'):
                    p,q=si[name][deadline],sj[name][deadline]
                    require(p['features']==q['features'])
                    if deadline=='16':
                        require(p['head']==q['head'])
                    hits=p['hits']+q['hits']
                    require(hits<=upper)
                    label=name+' '+deadline
                    paired[label]=paired.get(label,0)+hits
                    checked+=1
    denominator=2*len(rows)*POINTS
    ceiling=sum(t['max_hits']for t in rows)
    require(len(rows)==8 and max(cold.values())==denominator)
    return dict(groups=rows,denominator=denominator,upper=ceiling,
                mean_upper=ceiling/denominator,identical_16=identical,checked=checked,
                paired=paired,cold=cold)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(audit(p.parse_args().root),sort_keys=True,indent=2))
