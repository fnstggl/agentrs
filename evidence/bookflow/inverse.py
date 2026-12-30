"""Cold and incremental exhaustive public inverse. No host calls."""
from itertools import permutations
from functools import lru_cache
from collections import Counter
import numpy as np
from lab.graph import check
from work.route import canonical,digest

TYPES=('keep','wire','status','balance')
# Polarity is fitted after export. Keep and invert share the initial graph.
BASE=('keep',)
SLOTS={'status':(4,3),'balance':(5,4)}


@lru_cache(None)
def layouts(tag,collapsed):
    n,m=SLOTS[tag]
    keys=[tuple(range(n))] if collapsed else list(permutations(range(8),n))
    flags=list(permutations(range(1,8),m))
    return np.asarray(keys,np.int16),np.asarray(flags,np.int16)


def simulate(data,name,assignments,work):
    # Vectorized independent state for each candidate and reset tape.
    k=len(assignments)
    z,t,_=data.shape
    work['rows']+=k*t*z
    y=np.empty((k,z,t),dtype=np.int16)
    if name=='keep':
        y[:]=data[:,:,8]
        return y
    if name=='wire':
        return data[:,:,8+assignments[:,0]].transpose(2,0,1)
    key,flag=SLOTS[name]
    check(assignments.shape==(k,key+flag))
    p=assignments[:,:key].T
    q,put,value,report=p[:4]
    f,g,w=(assignments[:,key:].T+8)[:3]
    j=np.arange(k)[:,None]
    r=np.arange(z)[None,:]
    mapping=np.broadcast_to(np.arange(4,dtype=np.int16),(k,z,4)).copy()
    state=np.zeros((k,z,4),np.int16)
    for i,event in enumerate(data.transpose(1,2,0)):
        addr=mapping[j,r,event[q]]
        y[:,:,i]=event[8]!=(state[j,r,addr]>0)
        m=event[put]
        mapping[j,r,m]=np.where(event[f],event[value],mapping[j,r,m])
        b=event[report]
        if name=='status':
            state[j,r,b]=np.where(event[g],event[w],state[j,r,b])
        else:
            c=event[p[4]]
            state[j,r,c]=np.where(event[g],0,state[j,r,c])
            state[j,r,b]+=event[w]-event[assignments[:,-1]+8]
    return y


def starting(data,work):
    # On same-key commissioning tapes every key field is equal within
    # a row. Permuting the field assignment cannot affect any query.
    first=data[:8]
    check(len(first)==8 and (first[:,:,:8]==first[:,:,:1]).all())
    bank={'keep':np.empty((1,0),np.int16),'wire':np.arange(1,8,dtype=np.int16)[:,None]}
    for name in SLOTS:
        keys,flags=layouts(name,True)
        all_keys,_=layouts(name,False)
        work['represented']+=len(all_keys)*len(flags)
        bank[name]=np.hstack([np.repeat(keys,len(flags),axis=0),flags])
    work['represented']+=8
    return bank


def unpack(bank):
    out={}
    for tag,group in bank.items():
        if tag not in SLOTS:
            out[tag]=group
        else:
            keys,_=layouts(tag,False)
            n=SLOTS[tag][0]
            out[tag]=np.column_stack((np.tile(keys,(len(group),1)),
                         np.repeat(group[:,n:],len(keys),axis=0)))
    return out


def size(bank):
    return sum(map(len,bank.values()))


def phase_one(rows,work):
    x,y=map(lambda v:np.asarray(v,dtype=np.int16),zip(*rows))
    bank=starting(x,work)
    # A mixed output sample forces a bijection on a binary feature.
    check(y.min()!=y.max())
    out={}
    for tag,bindings in bank.items():
        v=simulate(x,tag,bindings,work)
        signed=(v!=y)
        out[tag]=bindings[(signed==signed[:,0:1,0:1]).all((1,2))]
    work['initial']=size(bank)
    work['survived']=size(out)
    return unpack(out)


def polarity(bank,first):
    x,y=first
    flip={}
    for tag,arr in bank.items():
        if tag=='wire':
            pred=np.array(x[0])[8+arr[:,0]]
        else:
            pred=np.full(len(arr),x[0][8])
        flip[tag]=(pred!=y[0]).astype(np.int16)
    return flip


def reduce_bank(bank,flips,row,work):
    x,y=row
    x=np.array([x],np.int16)
    out,heads={},{}
    for tag,arr in bank.items():
        if not len(arr):
            out[tag],heads[tag]=arr,flips[tag]
            continue
        z=simulate(x,tag,arr,work)[:,0]
        ok=((z!=flips[tag][:,None])==y).all(1)
        out[tag],heads[tag]=arr[ok],flips[tag][ok]
    check(size(out)>0)
    return out,heads


def specs(bank):
    return [(name,*values) for name,arr in bank.items() for values in arr.tolist()]


def prepare(prefix):
    work=Counter()
    bank=phase_one(prefix[:8],work)
    work['opened']=size(bank)
    flip=polarity(bank,prefix[0])
    for row in prefix[8:]:
        bank,flip=reduce_bank(bank,flip,row,work)
    return bank,flip,work


def forecast(bank,flips,options,work):
    data=np.asarray(options,np.int16)
    predictions=[]
    for tag,values in bank.items():
        if len(values):
            raw=simulate(data,tag,values,work)
            predictions.append(raw^flips[tag][:,None,None])
    return np.concatenate(predictions)


def choose(bank,flips,options,work):
    # Score the exact response partition, including every emitted bit.
    n=size(bank)
    check(n>0)
    if n==1:
        index=0
        y=forecast(bank,flips,options[:1],work)[:,0]
        scores=[]
    else:
        check(len(options[0])==12)
        predicted=forecast(bank,flips,options,work)
        codes=predicted@(2**np.arange(12))
        scores=[]
        for v in codes.T:
            weights=np.bincount(v)
            scores.append(n*n-int(weights@weights))
        index=int(np.argmax(scores))
        y=predicted[:,index]
    work['choices']+=len(scores)
    return index,dict(n=n,scores=scores,index=index,first=y[0].tolist(),predictions=digest(y.tobytes()))


def select(bank,flips,design,work):
    support=specs(bank)
    check(len(support)>0)
    choice=0
    if len(support)>1:
        predicted=forecast(bank,flips,design,work)[:,:,-1].astype(np.int64)
        n=len(predicted)
        counts=predicted.sum(0)
        hits=np.where(predicted,counts,n-counts).sum(1)
        choice=int(hits.argmax())
    return support[choice],dict(first=support[0],count=len(support),
        slates={k:len(v) for k,v in bank.items()},space=digest(canonical(support)),selected=choice)
