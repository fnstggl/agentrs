"""Complete grammar sweep plus separate consistency checks of the limited search."""
import ctypes as C
from functools import lru_cache
import sys
import numpy as np
from .records import FIRST,CACHE,read,archive,measure,total,canonical,digest,require
from .search import prepare,model,predict
from .edits import signals
from .bind import best,materialize

PTR=np.ctypeslib.ndpointer(dtype=np.uint64,flags=('C_CONTIGUOUS','ALIGNED'))


@lru_cache(1)
def library():
    f=C.CDLL(str(CACHE/'sweep.so')).marking_all
    f.argtypes=[C.c_int]*3+[PTR]*3+[np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')]
    f.restype=C.c_int
    return f


def packed(z):
    return np.ascontiguousarray(z,dtype=np.uint8).view(np.uint64)


def sweep(data):
    v,y,flag,rows,loss,desc,terms=data
    out=np.empty((len(rows),3,2),dtype=np.int32)
    if len(rows):
        a=packed(np.stack(signals(v,rows),axis=1))
        b=packed(terms)
        c=packed(y)
        require(terms.shape==(12168,len(y)) and a.shape==(len(rows),4,len(c)),'packing')
        require(library()(len(c),len(rows),len(terms),a,b,c,out)==0,'shape')
    return out.reshape(-1,2)


def select(data,values,net):
    v,y,flag,rows,errors,desc,terms=data
    code,loss=best(v,y,flag,rows,errors,[])
    if not loss:
        return code,-1
    if net is None:
        ids=np.arange(len(values))
    else:
        scores=predict(net,desc)
        ids=np.argsort(scores.ravel(),kind='stable')
    possible=np.flatnonzero(values[ids,0]<len(terms))
    require(len(possible)>0,'true computation absent')
    j=int(ids[possible[0]])
    g,r=rows[j//3]
    return [int(g),int(r),j%3,int(values[j,0])],int(possible[0])


def solve(data,values,net,x,y):
    code,index=select(data,values,net)
    graph=materialize(code,x,y)
    require(graph['head']['errors']==0,'compilation')
    return dict(graph,code=code,index=index)


@lru_cache(1)
def prior(h):
    return measure(model,h,'live',1000)


def unit(t,h):
    x,y=t['x'],t['y']
    logs,arms={},{}
    (net,sig),loading=prior(h)
    for n,tag in ((16,''),(32,'-cold')):
        a,d=x[:n],y[:n]
        data,common=measure(prepare,a,d)
        values,cost=measure(sweep,data)
        logs[str(n)]=dict(prefix=digest(canonical([a,d])),prepare=common,sweep=cost,load=loading,
                        processes=len(values)*12168,parents=digest(data[3].tobytes()),sig=sig,
                        records=values.tolist())
        for m,estimator in (('first',None),('rank',net)):
            q,c=measure(solve,data,values,estimator,a,d)
            arms[m+tag]=dict(q,select=c,cost=total(common,cost,c,*([loading] if estimator else [])))
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,logs=logs)


def verify(v,prev):
    require(prev['sha']==v['sha'],'membership')
    for p,log in v['logs'].items():
        old=prev['logs'][p]
        require(log['parents']==old['parents'] and log['prefix']==old['prefix'],'identical scope')
        for m,j in old['notes'].items():
            for item in j['offers']:
                first,n=log['records'][item['site']]
                require(n==item['exact'] and ((item['loss']>0 and first==12168) or
                    (item['loss']==0 and first==item['code'][-1])),'coverage discrepancy')
        rank=v['arms']['rank'+('-cold' if p=='32' else '')]['index']
        require((rank<24)==(old['notes']['live']['loss']==0),'order')


if __name__=='__main__':
    for b in sys.argv[1:]:
        t=read('tapes-'+b)
        archive('full-'+b,lambda g,k:unit(t[g,k],g-FIRST))
        q=read('full-'+b)
        original=read('search-'+b)
        for i,z in q.items():
            verify(z,original[i])
