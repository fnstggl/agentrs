"""Fit generic conjunctive restrictions on set, clear or read, using packed eight-tick trials."""
from itertools import permutations
import numpy as np
from .records import require

ROLE=np.asarray(list(permutations(range(12),4)))
PAIRS=np.asarray(list(permutations(range(12),2)))
UNARY=24+2*len(PAIRS)
PLACES=('read','set','clear')


def flags(x):
    a=np.asarray(x)
    return np.packbits((a[:,:,None]>>np.arange(12))&1,axis=1,bitorder='little')[:,0,:].T.copy()


def target(y):
    return np.packbits(np.asarray(y)^y[0][0],axis=1,bitorder='little')[:,0]


def count(z):
    return np.bitwise_count(z).sum(-1,dtype=np.int32)


def hold(a,b):
    gate=(~b)&254
    for shift in (1,2,4):
        a=a|(gate&(a<<shift))
        gate=gate&(gate<<shift)
    return a<<1


def fields(v,ids):
    i,j,k,l=ROLE[ids].T
    return v[i]&~v[j],v[k]&~v[l]


def bank(v,memory=False):
    i,j=PAIRS.T
    terms=v[i]&~v[j]
    items=[v,~v,terms,~terms]
    if memory:
        items.append(hold(*fields(v,slice(None))))
    return np.concatenate(items)


def parents(v,y):
    a,b=fields(v,slice(None))
    state=hold(a,b)
    eligible=np.flatnonzero((y&~state==0).all(1))
    gates=np.flatnonzero((y&~v==0).all(1))
    col=np.repeat(gates,len(eligible))
    ids=np.tile(eligible,len(gates))
    loss=count((v[col]&state[ids])^y)
    return np.stack((col,ids),1),loss


def signals(v,parents):
    g,r=parents.T
    a,b=fields(v,r)
    return v[g],a,b,hold(a,b)


def descriptors(v,y,rows):
    g,a,b,p=signals(v,rows)
    fp=(g&p)&~y
    last=lambda t:t<<1
    future=lambda t:t>>1
    silent=p&~g
    writes=a&~p
    clears=p&b&~a
    cols=[g,a,b,p,g&p,fp,silent,writes,clears,p&a,p&~b,a&b]
    for x in (a,b,p,g,writes,clears):
        cols.extend([z&x for z in (y,fp,future(y),future(fp),last(y),last(fp),
                        y>>2,fp>>2,last(silent))])
    for t in (y,fp):
        cols.extend([t&hold(a|b,g),t&hold(p,a|b),t&hold(a,g|b),t&hold(a&g,b),
                     t&last(clears),t&last(g),t&last(a&~g)])
    return np.stack([count(z) for z in cols],1).astype('float32')/(8*len(y))


def proposals(v,y,ids,fragments,position):
    g,a,b,state=(z[:,None] for z in signals(v,ids))
    z=fragments[None]
    if position==0:
        out=g&state&z
    elif position==1:
        out=g&hold(a&z,b)
    else:
        require(position==2,'place')
        out=g&hold(a,b|z)
    return count(out^y)


def estimate(v,y,rows,fragments,position):
    g,a,b,p=signals(v,rows)
    base=count((g&p)^y)[:,None]
    losses=proposals(v,y,rows,fragments,position)
    loss=np.concatenate((base,losses),1)
    choice=loss.argmin(1)
    return choice-1,loss[np.arange(len(rows)),choice],base[:,0]


def apply(v,rows,ids,fragments,position):
    g,a,b,p=signals(v,rows)
    f=fragments[ids]
    value=(g&p&f if position==0 else g&hold(a&f,b) if position==1 else g&hold(a,b|f))
    return np.where(ids[:,None]==-1,g&p,value)
