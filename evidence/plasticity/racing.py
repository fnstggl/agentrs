from circuit import *
from lessons import problem,schedule
from verify import load
import time,json

fast=ct.CDLL(str(Path(__file__).with_name('race.so')))
fast.race.argtypes=lib.step.argtypes+[i]
fast.race.restype=i

def race(parent,x,y,trials,seed,weights=uniform,cap=10000000):
    history=np.ascontiguousarray(np.stack([x,y],axis=2),np.int32)
    assert history.ndim==3 and 0<=history.min()<=history.max()<=8 and 12<=trials<=500000
    assert len(x)*x.shape[1]<100000 and 0<cap<=100000000
    w=np.ascontiguousarray(weights,np.float64)
    assert w.shape==(4,5) and (w>=0).all() and np.allclose(w.sum(1),1)
    memory=np.zeros((0,W),np.int32) if parent is None else np.ascontiguousarray(parent,np.int32)
    assert memory.ndim==2 and len(memory)<=S
    validate(memory)
    out=np.empty((S,W),np.int32)
    meta=np.empty((S,5),np.int32)
    bill=np.zeros(16,np.int32)
    count=fast.race(ptr(memory),len(memory),ptr(history),len(x),x.shape[1],trials,seed,
                   ptr(w),ptr(out),ptr(meta),ptr(bill),cap)
    assert 0<count<=S and bill[14]<=cap and bill[:6].sum()<=trials
    validate(out[:count])
    return out[:count],meta[:count],bill

def repeat(r,weights):
    seed=178491+r['id']
    x,y,g,_=problem(seed)
    test={}
    for name,result in r['arms'].items():
        b=None
        detail=[]
        w=uniform if name=='uniform' else weights[:,::-1] if name=='scramble' else weights
        order=np.arange(32)
        if name=='reverse':order[8:16]=order[8:16][::-1]
        for j,(n,graph,info,stats) in enumerate(result['log']):
            inp=(b,x[order[:n]],y[order[:n]],sum(stats[:6]),seed+31000+j*31,w)
            clock=time.process_time()
            b,m,k=race(*inp)
            elapsed=time.process_time()-clock
            clock=time.process_time()
            original,meta,old=evolve(*inp)
            base=time.process_time()-clock
            assert np.array_equal(b,original) and np.array_equal(meta,m)
            assert graph==b[0].tolist() and info==m[0].tolist() and stats==old.tolist()
            detail.append([k.tolist(),elapsed,base])
        test[name]=detail
    return test

if __name__=='__main__':
    weights=np.array(json.load(open('prior.json'))['weights'])
    with open('costs.jsonl','x') as f:
        for record in load():
            print(json.dumps(repeat(record,weights),separators=(',',':')),file=f,flush=True)
