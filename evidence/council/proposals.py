"""Learned predictions determine a stream of candidate ballot programs."""
import ctypes as ct
from functools import lru_cache
from random import Random
import gzip
import json
import numpy as np
import torch
from .network import counts,load
from .records import path,require,canonical,digest,HERE
from .interface import NATURAL

NAMES = ('start','short','live','shuffle','flat','fresh')


@lru_cache(1)
def native():
    lib = ct.CDLL(str(HERE/'.cache'/'council_ballots.so'))
    p = ct.c_void_p
    lib.council_edit.argtypes = [p,p,p]
    lib.council_score.argtypes = [ct.c_int,p,p,ct.c_int,p,p,p]
    for op in (lib.council_edit,lib.council_score):
        op.restype = ct.c_int
    return lib


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    native()
    rows = json.loads(gzip.decompress(path('theta').read_bytes()))
    models = []
    for h,row in enumerate(rows):
        require(row['h']==h,'practice history')
        table = {}
        for k,r in zip(NAMES[:4],row['models'],strict=True):
            require(r['h']==h and r['variant']==('trained' if k=='live' else k),'weight link')
            require(r['sha']==digest(canonical(r['theta'])),'weight mutation')
            table[k] = (load(r['theta']),r['sha'])
        models.append(table)
    require(len(models)==8,'practice coverage')
    return models


def code(appeal,ranks):
    return ('+' if appeal else '-')+''.join(chr(97+i) for v in ranks for i in v[1:])


def decode(s):
    require(len(s) in (25,73) and s[0] in ('-','+'),'invalid ballot bytes')
    return s[0]=='+',[[0]+[ord(t)-97 for t in s[j:j+24]] for j in range(1,len(s),24)]


def relation(orders):
    # Ascending item lists, including idle. Return majority relation i defeats j.
    ranks = np.argsort(np.asarray(orders),axis=1)
    return (ranks[:,:,None]>ranks[:,None,:]).sum(0)>len(orders)//2


def strength(net,x,y,features=counts):
    if net is None:
        return np.zeros((25,25),np.int32),0.,None
    with torch.no_grad():
        logits,policy = net(features([x],[y]))
    raw = logits[0].numpy()
    margin = np.rint(1000*np.tanh(raw.astype(float)/2)).astype(np.int32)
    return margin,float(policy[0]),digest(raw.tobytes())


def turn(name,n,net,x,y,bank,features=counts):
    p,route,forecast = strength(net,x[:n],y[:n],features)
    rng = Random(862000+n)
    natural = NATURAL[1:]
    first = sorted(natural,key=lambda i:int(p[i,1:].sum()))
    def random_order():
        return rng.sample(natural,24)
    if name=='flat':
        first = random_order()
    orders = np.tile(np.arange(25,dtype=np.int32),(13,3,1))
    orders[0,0,1:] = first
    for j in range(12):
        middle = random_order()
        if j<4 and j<len(bank):
            orders[1+j] = bank[j]
        elif j<8 and name!='flat':
            orders[1+j,:,1:] = [first,middle,middle[::-1]]
        else:
            orders[1+j,:,1:] = [random_order(),middle,random_order()]
    initial = digest(orders.tobytes())
    bills = np.zeros((13,4),np.int32)
    require(native().council_edit(orders.ctypes.data,p.ctypes.data,bills.ctypes.data)==0,'edit')
    values = []
    seen = set()
    for j,seq in enumerate(orders):
        effective = seq[:1] if j==0 else seq
        wins = relation(effective)
        gains = int(p[1:,1:][wins[1:,1:]].sum())
        key = wins.tobytes()
        if j:
            values.append((gains,j,key))
            seen.add(key)
    sorted_slots = sorted(values,key=lambda a:-a[0])
    leaders = []
    admitted = set()
    for gain,j,key in sorted_slots:
        if key not in admitted:
            leaders.append(j)
            admitted.add(key)
    new = [orders[j].copy() for j in leaders[:4]]
    stats = dict(n=n,forecast=forecast,margin=digest(p.tobytes()),route=route,
                 initial=initial,after=digest(orders.tobytes()),charges=bills.sum(0).tolist(),
                 values=[t[0] for t in values],survival=leaders[:4],duplicates=12-len(seen))
    if n!=len(x):
        return stats,new,None
    graphs = [(False,[NATURAL]),(False,np.argsort(orders[0,:1],axis=1).tolist())]
    for j in range(1,13):
        graphs.append((route>0,np.argsort(orders[j],axis=1).tolist()))
    for j in leaders[:2]:
        graphs.append((route<=0,np.argsort(orders[j],axis=1).tolist()))
    keys,candidates,utility = set(),[],[]
    for appeal,ranks in graphs:
        z = relation(np.argsort(ranks,axis=1))
        key = (appeal,z.tobytes())
        if key not in keys:
            keys.add(key)
            candidates.append(code(appeal,ranks))
            utility.append(int(p[1:,1:][z[1:,1:]].sum()))
    stats['collapsed'] = len(graphs)-len(keys)
    return stats,new,(candidates,utility)


def generate(name,models,x,y):
    source = 'live' if name=='fresh' else name
    require((name=='flat' or source in models) and len(x)==len(y),'proposer')
    net,sha,*features = models.get(source,(None,None))
    stages = [len(x)] if name=='fresh' else list(range(4,len(x)+1,4))
    bank,trace = [],[]
    for n in stages:
        item,bank,last = turn(name,n,net,x,y,bank,*features)
        trace.append(item)
    return dict(theta=sha,trace=trace,proposals=last[0],utility=last[1])


def rank(x,y,programs):
    a,b = [np.ascontiguousarray(v,np.int32) for v in (x,y)]
    n = len(x)
    require(a.shape==(n,9) and b.shape==(n,8),'prefix shapes')
    rows = np.zeros((len(programs),76),np.int32)
    for i,s in enumerate(programs):
        appeal,ranks = decode(s)
        rows[i,0] = 1 if len(ranks)==1 else 2+int(appeal)
        rows[i,1:1+25*len(ranks)] = np.argsort(ranks,axis=1).ravel()
    values = np.empty((len(rows),2),np.float64)
    bill = np.zeros(19,np.uint64)
    status = native().council_score(n,a.ctypes.data,b.ctypes.data,len(rows),
                                    rows.ctypes.data,values.ctypes.data,bill.ctypes.data)
    require(status==0 and np.all(np.isfinite(values)),'posterior')
    return dict(values=dict(zip(programs,values.tolist())),bill=bill.tolist())
