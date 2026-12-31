"""Independent checks of signed profile choice and charges in the Alt panel."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_decisions import rival_static
    from .read_static import assignment
    from .read_world import HERE,archive,ols,require,sha,signal
    from .read_pairs import BUYERS
else:
    from read_decisions import rival_static
    from read_static import assignment
    from read_world import HERE,archive,ols,require,sha,signal
    from read_pairs import BUYERS


def boxed(z,y,sign):
    """Minimum signed squared error over the interior and four sides."""
    u=np.ravel(z)
    v=np.ravel(y)*sign
    slope,b=ols(u,v)
    feasible=[]
    if .85<=slope<=1.15 and abs(b)<=2:
        feasible.append((slope,b))
    for bias in [-2.,2.]:
        feasible.append((np.clip(u@(v-bias)/(u@u),.85,1.15),bias))
    for g in [.85,1.15]:
        feasible.append((g,np.clip((v-u*g).mean(),-2.,2.)))
    return min(float(np.sum((v-u*g-bias)**2))for g,bias in feasible)


def counters(w,n,mode,x):
    require(w['evaluations']==w['search_evaluations']+w['projected'])
    require(0<=w['accepted']<=w['search_evaluations'])
    require(0<=w['exchanges']<=w['attempts'])
    require(0<=w['orders']<=w['evaluations']*n)
    if w['static']<=1.75*n*6:
        require(mode<2 and w['evaluations']==120 and w['orders']==120*n)
        require(all(w[z]==0 for z in ('accepted','resampled','exchanges','attempts',
                                      'projected','context_ticks','snapshots')))
        return
    epochs=192 if n==16 else 84
    chains=24
    require(w['resampled']==56 and w['attempts']==47*epochs)
    common=120+2*(76+24*chains*240+epochs*chains*70+epochs*chains)
    joint=24*chains*5+epochs*chains*2
    require(common+22*joint<=w['search_evaluations']<=common+36*joint+epochs*chains)
    least=min(sum(p in set(u//1024 for u in row)for row in x)for p in range(8))
    require(w['orders']>=n*(120+w['projected'])+least*(w['search_evaluations']-120))
    if mode<2:
        require(w['snapshots']==w['projected']==w['context_ticks']==0)
        return
    count=2*(epochs-epochs//3)
    require(w['snapshots']==count)
    require(w['projected']==1680+40*(mode==3))
    tick,rem=divmod(w['context_ticks'],48*14)
    require(not rem and count*2+1<=tick<=count*2+1+w['projected'])


def audit(root,buyer):
    sums=Counter()
    items=[]
    methods=('alt-minimum','alt-medoid','alt-mixture')
    for t,z in zip(archive(root,'buy-'+buyer),archive(root,'alt-'+buyer),strict=True):
        require(t['sha']==z['sha'] and z['audit'] is None)
        require(set(z['arms'])=={m+tag for m in methods for tag in ('','-cold')})
        for n,tag in ((16,''),(32,'-cold')):
            x,y=t['x'][:n],t['y'][:n]
            slots=[z['arms'][m+tag]for m in methods]
            specs=[v['s']for v in slots]
            w=slots[-1]['work']
            require(all(s['work']==w and s['prefix']==sha([x,y])for s in slots))
            require(specs[:2]==[w['minimum'],w['medoid']])
            require('fallback' not in w)
            sign=1 if y[1][-1]>np.mean(np.ravel(y)[:11]) else -1
            require(sign==w['sign'])
            static,i,_,_,_=rival_static(x,y)
            require(abs(static-w['static'])<1e-7)
            chosen=1
            if static>1.75*n*6:
                chosen=3 if w['trail']+6<w['fade'] else 2
                loss=w['trail' if chosen==3 else 'fade']
                if static-42<loss:
                    chosen=1
                else:
                    require(abs(w['losses'][0]-loss)<1.e-7)
            for v,loss in zip(specs,w['losses'],strict=True):
                if chosen==1:
                    require(assignment(v)==i)
                else:
                    require(v[0]==chosen)
                error=abs(boxed(signal(v,x)[0],y,sign)-loss)
                require(error<1.e-7,'paid score')
                sums['max_abs_error']=max(sums['max_abs_error'],error)
            counters(w,n,chosen,x)
            sums.update(comparisons=120,losses=3,dynamic=int(chosen>1),
                        alternative_medoid=int(specs[0]!=specs[1]),
                        alternative_projection=int(specs[1]!=specs[2]))
            items.append([z['g'],z['k'],n,chosen,i,[v['sha']for v in slots],sha(w)])
    return dict(stats=sums,digest=sha(items))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    args=p.parse_args()
    print(json.dumps({b:audit(args.root,b)for b in BUYERS},sort_keys=True,indent=2))
