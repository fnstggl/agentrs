"""Reconstruct factor elimination, reverse posterior draws and entropies on public choices."""
from pathlib import Path
from collections import Counter
import ctypes as ct
from functools import lru_cache
from itertools import combinations
from math import prod
import os
import json
import numpy as np
if __package__:
    from .read_motion import archive,require,sha,verify
else:
    from read_motion import archive,require,sha,verify

STATS=('unary_tests','pair_tests','elimination_entries','hypothetical_paths','menu_words',
       'menu_positions','repeated_positions','states','conditional_entries','importance_trials',
       'successful_trials','bounded_dfs','synthetic_paths','edits','edge_storage_entries')
DOMAIN=np.arange(729,dtype='u2')
FEATURES=((DOMAIN[:,None]//(3**np.arange(6)))%3)-1
KEYS=tuple(range(1,8))


@lru_cache(None)
def native():
    lib=ct.CDLL(os.environ['CAROUSEL_READ_FACTOR'])
    for func,params in [(lib.families,'ipiip'),(lib.revise,'ipiippip'),
                         (lib.menu,'iippp'),(lib.forecast,'iiippp')]:
        func.argtypes=[ct.c_void_p if q=='p' else ct.c_int for q in params]
        func.restype=None
    return lib


def array(w,size):
    z=np.ascontiguousarray(w,dtype='u1')
    require(z.ndim==2 and z.shape[1]==size and z[:,:5].max()<8)
    return z


@lru_cache(100)
def answers(law,shape):
    word=array([shape],5)
    require(max(shape)<=2)
    a=np.empty((729,729 if 2 in shape else 1),dtype='u8')
    native().families(law,word.ctypes.data,*a.shape,a.ctypes.data)
    return a


def menu_hist(words,boards):
    w=array(words,5)
    b=np.ascontiguousarray(boards,'u2')
    require(b.shape==(len(boards),8) and b.max()<729)
    hist=np.zeros((len(w),13,7),'i4')
    native().menu(len(w),len(b),w.ctypes.data,b.ctypes.data,hist.ctypes.data)
    return hist


def forecast(x,boards):
    width=len(x[0])
    w=array(x,width)
    b=np.ascontiguousarray(boards,'u2')
    require(b.shape==(len(boards),8) and b.max()<729)
    require(width in (6,9,12) and w[:,:-1].max()<8 and w[:,-1].max()<13)
    out=np.empty((len(boards),len(w)),dtype='u1')
    native().forecast(len(w),len(b),width-1,w.ctypes.data,b.ctypes.data,out.ctypes.data)
    return out


def on(x):
    return tuple(sorted(set(x[:5])-{0}))


def elimination(ds,e):
    adj={k:set() for k in ds}
    for a,b in e:
        adj[a].add(b)
        adj[b].add(a)
    order=[]
    size=0
    while adj:
        todo=[(prod(len(ds[z]) for z in (k,*s)),k) for k,s in adj.items() if len(s)<=2]
        if not todo:
            return [],float('inf')
        cost,key=min(todo)
        nb=sorted(adj.pop(key))
        size+=cost
        order.append((key,nb))
        for j in nb:
            adj[j].remove(key)
            adj[j].update(set(nb)-{j})
    return order,size


def unpack(board):
    return [int(board[0]),FEATURES[board[1:]].T.tolist()]


class Law:
    """All separator entries count configurations on at most six hidden keys."""
    def __init__(self,law,tape,bill):
        self.mass=0
        self.ds={}
        self.edges=set()
        self.cliques=[]
        for k in KEYS:
            live=np.ones(729,dtype=bool)
            for w,y,labels in tape:
                if labels==(k,):
                    bill['unary_tests']+=int(live.sum())
                    pat=tuple(int(t!=0) for t in w[:5])
                    live&=((answers(law,pat)[:,0]>>(3*w[5]))%8==y)
            self.ds[k]=DOMAIN[live]
            if not live.any():
                return
        links={}
        for w,y,labels in tape:
            if len(labels)!=2:
                continue
            a,b=labels
            left,right=self.ds[a],self.ds[b]
            if labels not in links:
                self.edges.add(labels)
                links[labels]=np.ones((len(left),len(right)),dtype='u1')
                bill['edge_storage_entries']+=links[labels].size
            mask=links[labels]
            bill['pair_tests']+=int(mask.sum() if len(right)<160 else mask.any(1).sum()*len(right))
            pat=tuple(1 if v==a else 2 if v==b else 0 for v in w[:5])
            if len(left)*len(right)>=100000 and 0 not in pat:
                flipped=pat[0]==2
                codes=tuple(3-i for i in pat) if flipped else pat
                lookup=answers(law,codes)
                if flipped: lookup=lookup.T
                if mask.shape!=(729,729):
                    lookup=lookup[np.ix_(left,right)]
                mask&=((lookup>>(3*w[5]))%8==y)
            else:
                q=np.asarray([*pat,w[5]],dtype='u1')
                native().revise(law,q.ctypes.data,len(left),len(right),left.ctypes.data,
                                right.ctypes.data,y,mask.ctypes.data)
            if not mask.any():
                return
        plan,entries=elimination(self.ds,self.edges)
        require(entries<=16000000,'out of exact scope')
        bill['elimination_entries']+=entries
        weight={k:np.ones(len(a),dtype='u8') for k,a in self.ds.items()}
        count=1
        for k,others in plan:
            incident={}
            for j in others:
                x=links.pop(tuple(sorted((j,k))))
                incident[j]=x if k<j else x.T
            v=weight.pop(k)
            self.cliques.append((k,v,incident))
            if len(others)==2:
                a,b=others
                table=(incident[a].T*v)@incident[b]
                if (a,b) not in links:
                    bill['edge_storage_entries']+=table.size
                else:
                    table*=links[(a,b)]
                links[a,b]=table
            elif others:
                j=others[0]
                weight[j]*=(v@incident[j])
            else:
                # Whole components may exceed 64 bits after the final sum.
                count*=sum(map(int,v))
        self.mass=count

    def sample(self,quantiles):
        result={}
        for j,(k,v,nb) in enumerate(reversed(self.cliques)):
            w=v[:,None]
            for site,link in nb.items():
                w=w*link[:,result[site]]
            cdf=np.cumsum(w,axis=0,dtype='f8')
            u=cdf[-1]*quantiles[:,j]
            result[k]=np.sum(cdf<=u,axis=0)
        return np.stack([self.ds[k][result[k]] for k in KEYS],axis=1)


def posterior(x,y,count):
    offset=(y[0]-2)%7
    charges=Counter({q:0 for q in STATS})
    data=[(u,(v-offset)%7,on(u)) for u,v in zip(x,y) if on(u)]
    require(all(len(z)<=2 for _,_,z in data))
    laws=[Law(i,data,charges) for i in range(3)]
    rng=np.random.RandomState(34847263+len(y))
    prob=rng.randint(0,2**32,(count,8),dtype='u4')*(2.**(-32))
    cdf=np.cumsum([float(s.mass) for s in laws])
    require(cdf[-1]>0)
    board=np.zeros((count,8),'u2')
    board[:,0]=np.searchsorted(cdf,cdf[-1]*prob[:,0],side='right')
    charges['states']+=count
    for i,f in enumerate(laws):
        chosen=board[:,0]==i
        if chosen.any():
            board[chosen,1:]=f.sample(prob[chosen,1:])
            charges['conditional_entries']+=int(chosen.sum())*sum(map(len,f.ds.values()))
    require(np.array_equal((forecast(x,board)+offset)%7,np.tile(y,(count,1))),'sample support')
    return board,laws,charges,rng


def action(x,y):
    boards,laws,costs,rng=posterior(x,y,384)
    paid={tuple(w) for w in x if on(w)}
    use=Counter(on(w)[0] for w in x if len(on(w))==1)
    menu=[]
    early=sum(bool(on(w)) for w in x)<14
    for a in KEYS:
        if early and use[a]>=2:
            continue
        for i in range(1,32,2):
            menu.append(tuple(a*((i>>j)&1) for j in range(5)))
    if not early:
        # RandomState uses the same scalar MT19937 seed convention.
        triples=rng.randint(0,2**32,(4096,5),dtype='u4')%3
        good=iter(triples[(triples==1).any(1)&(triples==2).any(1)])
        for a in KEYS:
            for b in range(1,a):
                if all(elimination(l.ds,l.edges|{(b,a)})[1]<=3500000 for l in laws if l.mass):
                    for _ in range(24):
                        menu.append(tuple((0,a,b)[i] for i in next(good)))
    freq=menu_hist(menu,boards).reshape(-1,7)
    require((freq.sum(1)==384).all())
    p=np.arange(385)/384
    amounts=-p*np.log2(np.maximum(p,1/384))
    utility=amounts[freq].sum(1)
    registered={q[:5] for q in paid}
    for j,w in enumerate(menu):
        if w in registered:
            for s in range(13):
                if w+(s,) in paid:
                    utility[13*j+s]=-1
                    costs['repeated_positions']+=1
    # Scan improvements with the exact comparison tolerance.
    previous=-1.
    winner=-1
    for j in range(len(utility)):
        if utility[j]>previous+1e-12:
            winner=j
            previous=utility[j]
    require(winner>=0)
    costs.update(menu_positions=len(utility),menu_words=len(menu),hypothetical_paths=len(menu)*384)
    return [*menu[winner//13],winner%13],freq[winner].tolist(),[f.mass for f in laws],dict(costs)


def mass_close(logged,expected):
    require(np.allclose(logged,list(map(float,expected)),rtol=1e-13,atol=0),'mode masses')


def purchases(root):
    receipts={}
    entries=[]
    work=Counter()
    stats=Counter()
    for t in archive(root,'buy-rival'):
        verify(t,'rival')
        aug=Counter(orders=32,moves=256)
        x,y=t['x'],t['y']
        offset=(y[0]-2)%7
        require(len(t['events'])==32)
        for n,e in enumerate(t['events']):
            require(e['n']==n and e['before']==t['seals'][n] and e['opening']==(n<2))
            if n<2:
                continue
            sig=sha([x[:n],[(v-offset)%7 for v in y[:n]]])
            if sig not in receipts:
                receipts[sig]=action(x[:n],y[:n])
            w,bins,masses,bill=receipts[sig]
            require(w==x[n] and e['offset']==offset and bins==e['forecast'],'choice')
            mass_close(e['masses'],masses)
            require(bill==e['work'],'purchase charge')
            entries.append([sig,w,bins,masses])
            aug.update(bill)
            stats['actions']+=1
            stats['uniquely_possible_law']+=int(sum(v>0 for v in masses)==1)
        require(t['work']==dict(aug))
        work.update(aug)
    return dict(stats=dict(stats),unique_prefixes=len(receipts),work=dict(work),digest=sha(entries))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(json.dumps(purchases(p.parse_args().root),sort_keys=True,indent=2))
