"""Independent engineering draws for wrong-graph prices. No purchases or receiver data."""
from itertools import combinations
from math import log,sqrt
import json
import numpy as np

SEED=6971311
BATCH=2048
N=131072
PAIRS=np.asarray([(1<<i)+(1<<j) for i,j in combinations(range(16),2)],np.uint16)
SCALE=sum((100-f-m)**2 for f in (2,5,10) for m in (2,5,10))/90000


def sample(r,n):
    words=r.permuted(np.broadcast_to((1<<np.arange(16)).astype(np.uint16),(n,24,16)),axis=2)
    count=r.integers(2,6,size=(n,24,1))
    return (words*(np.arange(16)<count)).sum(axis=2,dtype=np.uint16)


def outputs(graph,tape,posted):
    reference=np.zeros(len(graph),np.uint16)
    out=[]
    for row in tape.T:
        signal=((row^reference)[:,None]&graph==graph).any(1)
        reference=np.where(signal,row,reference) if posted else row
        out.append(signal)
    return np.stack(out,axis=1)


def prices(truth,other):
    # Allow an oracle a different probability for each candidate bit,
    # even fitting it on these same 48 frames.
    loss=np.zeros(len(truth))
    for j in (False,True):
        ok=(other==j)
        one=(truth&ok).sum(axis=1)
        zero=(~truth&ok).sum(axis=1)
        loss+=one*zero/np.maximum(1,one+zero)
    return [int(np.sum(truth!=other)),float(loss.sum())]


def main():
    r=np.random.default_rng(SEED)
    totals={}
    for _ in range(N//BATCH):
        rows=np.broadcast_to(PAIRS,(BATCH,120))
        whole=r.permuted(rows,axis=1)
        graphs={'true':whole[:,:16],'near':whole[:,1:17],
                'far':r.permuted(rows,axis=1)[:,:16]}
        walk=np.bitwise_xor.accumulate(sample(r,BATCH),axis=1)
        sparse=sample(r,BATCH)
        for mode in ('Adjacent','Posted'):
            z={name:np.concatenate([outputs(G,t,mode=='Posted') for t in (walk,sparse)],axis=1)
               for name,G in graphs.items()}
            for name in ('near','far'):
                cells=totals.setdefault(mode+'_'+name,[0,0.])
                d,l=prices(z['true'],z[name])
                cells[0]+=d
                cells[1]+=l
    report=dict(draws=N,seed=SEED,batch=BATCH,
        simultaneous_radius=dict(clean=sqrt(log(16/.05)/(2*N)),
                                oracle_loss=SCALE*sqrt(log(16/.05)/(2*N))/4))
    for key,(d,l) in totals.items():
        report[key]=dict(clean=d/(N*48),true_rates_loss=d*SCALE/(N*48),
                         oracle_loss=l*SCALE/(N*48))
    print(json.dumps(report,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
