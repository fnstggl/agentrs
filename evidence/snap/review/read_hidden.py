"""Conditional Bayes accuracy with one final unknown accepted position."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import argparse
import json
import math
import numpy as np
if __package__:
    from .read_tape import FIXED,verify
    from .read_world import HERE,archive,draw,distance,goals,require,sha,signal,world
    from .read_focus import separate
else:
    from read_tape import FIXED,verify
    from read_world import HERE,archive,draw,distance,goals,require,sha,signal,world
    from read_focus import separate


def legal(prefix):
    return [q for q in range(256)if distance(q,0)>=16 and
            all(distance(q,p)>=9 for p,_ in prefix[1:])]


def predictions(credit,known,final_color,support,words):
    """Enumerate an unsorted family, with candidate position q in slot 7."""
    sites=np.empty((len(support),8),dtype='i8')
    sites[:,:7]=[q for q,c in known]
    sites[:,7]=support
    bits=np.array([c for q,c in known]+[final_color],dtype='i1')
    # Encode the exact tie break directly in low-order bits. Slot order is immaterial.
    base=distance(np.arange(256)[:,None],sites[0,:7])*256+sites[0,:7]
    moving=distance(np.arange(256)[None,:],sites[:,7,None])*256+sites[:,7,None]
    old=np.zeros((len(support),len(words)),dtype='i8')
    replies=[]
    for x in np.asarray(words).T:
        if credit:
            cost=base[x]-credit*256*(old[:,:,None]==np.arange(7))
            chosen=cost.argmin(axis=2)
            low=cost.min(axis=2)
        else:
            low=base[x].min(1)
            chosen=base[x].argmin(1)
        alt=moving[:,x]-credit*256*(old==7)
        old=np.where(alt<low,7,chosen)
        replies.append(bits[old])
    return np.stack(replies,axis=2)


def optimum(errors,future):
    """5% iid flip gives integer relative weights 19**(max_errors-errors)."""
    hist=np.bincount(errors)
    powers=[19**(len(hist)-1-j)for j in range(len(hist))]
    den=sum(int(n)*w for n,w in zip(hist,powers))
    # Tally predictions grouped by equal likelihood.
    counts=[]
    for e in np.flatnonzero(hist):
        counts.append((powers[e],future[errors==e].sum(0).tolist()))
    votes=[sum(n*w for w,n in zip([v[0]for v in counts],c))for c in zip(*[v[1]for v in counts])]
    best=[max(i,den-i)for i in votes]
    h=len(best)//2
    return dict(q=sum(best)/(den*len(best)),jump=sum(best[:h])/(den*h),
                walk=sum(best[h:])/(den*h),mass=max(powers[e]for e in np.flatnonzero(hist))/den)


@lru_cache(None)
def models(g,k):
    s,r=world(g,k)
    order=draw(g)[2]
    known=order[:-1]
    actual,color=order[-1]
    support=legal(known)
    index=support.index(actual)
    field=np.vstack(goals(g))
    values=predictions(s[1],known,color,support,field).reshape(len(support),-1)
    require(np.array_equal(signal(s,field)[0].ravel(),values[index]))
    return s,r,known,color,support,index,values


def analyze(t,buyer):
    verify(t,buyer)
    g,k=t['g'],t['k']
    s,r,known,color,support,idx,future=models(g,k)
    z=predictions(s[1],known,color,support,t['x']).reshape(len(support),-1)
    require(np.array_equal(z[idx],signal(s,t['x'])[0].ravel()))
    differences=np.count_nonzero(future!=future[idx],axis=1)
    for n in (16,32):
        paid=z[:,:n*4]
        errors=np.count_nonzero((paid^r)!=np.ravel(t['y'][:n]),axis=1)
        # The same known display polarity applies to every possible release.
        measure=optimum(errors,future)
        same=(paid==paid[idx]).all(1)
        visible=same&(differences>0)
        alt=None
        if visible.any():
            j=int(np.argmax(visible*differences))
            other=[0,s[1],sorted(known+[[support[j],color]])]
            require(np.array_equal(signal(other,t['x'][:n])[0],signal(s,t['x'][:n])[0]))
            require(np.array_equal(signal(other,np.vstack(goals(g)))[0].ravel(),future[j]))
            pair=separate(s,other)
            require(pair)
            alt=dict(q=support[j],diff=int(differences[j]),separator=pair)
        yield dict(buyer=buyer,g=g,k=k,n=n,count=len(support),clean=int(same.sum()),
                   distinct=int(visible.sum()),alternative=alt,**measure)


def run(root,buyers):
    groups=defaultdict(list)
    rows=[]
    for buyer in buyers:
        for t in archive(root,'buy-'+buyer):
            if t['k'] not in ('Nearest','Capture'):
                continue
            for row in analyze(t,buyer):
                rows.append(row)
                groups[buyer+' '+row['k']+' '+str(row['n'])].append(row)
    summary={}
    for name,block in groups.items():
        require(len(block)==8)
        sums={k:round(math.fsum(u[k]for u in block)/8,10)for k in ('mass','q','jump','walk')}
        summary[name]=dict(**sums,with_alias=sum(z['distinct']>0 for z in block),
             max_diff=max([z['alternative']['diff']for z in block if z['alternative']]+[0]))
    return dict(rows=len(rows),sha=sha(rows),summary=summary),rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--save',type=Path)
    p.add_argument('buyers',nargs='*',default=FIXED)
    a=p.parse_args()
    result,rows=run(a.root,a.buyers)
    if a.save is not None:
        a.save.write_text(json.dumps(rows,sort_keys=True,separators=(',',':'))+'\n')
    print(json.dumps(result,sort_keys=True,indent=2))
