"""Replay active controls, using only the frozen native endpoint generator."""
import argparse
import ctypes as ct
from collections import Counter
from pathlib import Path
import json
import numpy as np
if __package__:
    from .read_neighbors import responses
    from .read_world import HERE,archive,fit,require,sha,validate
    from .read_tape import legal
else:
    from read_neighbors import responses
    from read_world import HERE,archive,fit,require,sha,validate
    from read_tape import legal


def windows(x):
    return np.ascontiguousarray(np.asarray(x,dtype='u1')[:,
           np.arange(31,35)[:,None]-np.arange(32)].reshape(-1,32))


def simple_errors(x,y):
    a=windows(x)
    b=np.ravel(y)[:,None]
    return np.minimum((a!=b).sum(0),(a!=7-b).sum(0))


def preds(specs,x):
    ans=np.empty((len(specs),4*len(x)),'u1')
    for g in (1,3,5):
        idx=[i for i,s in enumerate(specs)if len(s)==g]
        if idx:
            ans[idx]=responses(x,np.array([specs[j]for j in idx]))
    return ans


def menu(r):
    rows=r.integers(8,size=(32,35)).tolist()
    for source in ([0]*13+list(range(1,7))+[7]*13,np.repeat(np.arange(8),4)):
        for _ in range(32):
            a=r.permutation(source).tolist()
            rows.append(a+a[:3])
    return np.array(rows,'i8')


def restore(fn,x,y,w):
    samples=windows(x)
    out=np.ravel(np.array(y,'u1'))
    require(2<=len(x)<=28 and samples.shape==(len(out),32)and samples.max()<8 and out.max()<8)
    first=fit(samples[:8,0],out[:8])[0]
    seen=samples==(7-out if first else out)[:,None]
    priority=np.sum(seen/(seen.sum(axis=1,keepdims=True)+.25),axis=0)
    heads=np.empty((32,16),'i4')
    errors=np.empty(32,'i4')
    cost=np.zeros(6,'u8')
    fn(len(out),16,1024,0,93119,*(a.ctypes.data for a in (samples,out,priority,heads,errors,cost)))
    require(cost.tolist()==w['rates'] and cost[0]==32768)
    require((w['force'],w['stop'],w['chains'],w['kind'],w['seed'],w['count'])==
            (True,False,16,0,93119,1024))
    lag=int(simple_errors(x,y).argmin())
    specs=[[[lag]]]
    for row in heads:
        s=sorted(sorted(group)for group in row[1:].reshape(-1,int(row[0])).tolist())
        validate(s)
        specs.append(s)
    require(w['proposals']==sha(specs) and w['lag']==lag)
    outputs=preds(specs,x)
    losses=np.stack([(outputs!=q).sum(1)for q in (out,7-out)])
    minimum=losses.min(axis=0)
    require(minimum.tolist()==w['errors']and errors.tolist()==w['errors'][1:])
    require(w['ticks']==len(out)*(32+32768+32))
    first_seen={}
    for i,s in enumerate(specs):
        first_seen.setdefault(validate(s),i)
    minimum[0]-=6
    index=sorted(first_seen.values(),key=lambda i:minimum[i])
    require(index==w['candidates'])
    weights=np.exp((minimum[index[0]]-minimum[index])/3.)
    return [specs[i]for i in index],losses[:,index].argmin(axis=0),.7*(weights/weights.sum())+.3/len(index)


def replay(fn,t):
    legal(t)
    r=np.random.default_rng(93120)
    for e in t['events'][:2]:
        require(e['forecast']==[[.125]*8]*4)
    stats=Counter()
    for w,n,end in zip(t['work'],(2,6,10,14,16,20,24,28),(6,10,14,16,20,24,28,32),strict=True):
        x,y=t['x'][:n],t['y'][:n]
        require(w['step']==n)
        specs,flip,p=restore(fn,x,y,w)
        u=menu(r)
        raw=preds(specs,u).reshape(-1,96,4)
        z=np.where(flip[:,None,None],7-raw,raw)
        require(w['forecast']==sha(z.tobytes())and w['menu']==sha(u.tobytes()))
        require(w['prices']==z.size and w['extra_ticks']==len(specs)*4*n)
        # Explicit channel over levels, with replacement mass one part in 140.
        distribution=(1+132*np.stack([p@(z==v).reshape(len(z),-1)for v in range(8)],axis=1))/140
        distribution=distribution.reshape(96,4,8)
        require(np.allclose(distribution.sum(axis=2),1.))
        gain=-(distribution*np.log(distribution)).sum(axis=(1,2))
        i,j=np.triu_indices(len(p),1)
        require(w['comparisons']==len(i)*96)
        bits=(z[i]!=z[j]).any(axis=2)
        weights=p[i]*p[j]
        selected=[]
        for obs in range(n,end):
            utility=gain+4*(weights@bits)
            utility[selected]=-np.inf
            v=t['events'][obs]
            a=int(v['index'])
            require(a not in selected and 0<=a<96 and t['x'][obs]==u[a].tolist())
            require(np.allclose(v['forecast'],distribution[a],rtol=0,atol=2.e-14))
            require(abs(gain[a]-v['gain'])<2.e-13 and abs(utility[a]-v['utility'])<2.e-13)
            require(np.max(utility)-utility[a]<2.e-13)
            if a!=int(utility.argmax()):
                stats['different_first_max']+=1
                # Repeat the published floating reduction for near ties only.
                probs=np.stack([np.einsum('i,ijk->jk',p,z==v)for v in range(8)],axis=-1)
                d=probs*(.95-.05/7)+.05/7
                precise=-(d*np.log(d)).sum((1,2))+4*(weights@bits)
                precise[selected]=-np.inf
                require(a==int(precise.argmax()),'argmax')
            weights[bits[:,a]]*=.2
            selected.append(a)
            stats['choices']+=1
        stats['lag_and_groups']+=33
        stats['retained']+=len(specs)
        stats['trials']+=int(w['rates'][0])
        stats['menus']+=1
    return stats


def run(root,library):
    lib=ct.CDLL(str(library))
    fn=lib.grouped
    fn.argtypes=[ct.c_int]*5+[ct.c_void_p]*6
    fn.restype=None
    records=archive(root,'buy-active')
    stats=Counter()
    for tape in records:
        stats.update(replay(fn,tape))
    return dict(stats=stats,sha=sha([[a['sha'],a['events'],a['work']]for a in records]))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--library',type=Path,default=Path('work/.cache/despike/majority.so'))
    opt=p.parse_args()
    print(json.dumps(run(opt.root,opt.library),sort_keys=True,indent=2))
