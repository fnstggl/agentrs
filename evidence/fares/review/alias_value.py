"""Can even one additional legal reply improve the conditional ceiling?"""
import json
from pathlib import Path
import resource
import sys
import time
import numpy as np
if __package__:
    from . import alias as a
else:
    import alias as a


def next_bound(row,cells,lookup,fit,obs,costs):
    # Conditional score with the 17th chosen question, before its answer.
    weighted=np.zeros((9,512,17),dtype=object)
    penalty=np.minimum(4,np.abs(np.arange(17)[:,None]-np.arange(17)))
    for h,used in enumerate(row['terms']):
        if not used:
            continue
        counts=np.zeros((9,512,17),dtype=np.int64)
        for lo in range(0,used,2048):
            idx=a.names(lookup,cells[h,lo:min(used,lo+2048)])
            pred=a.add(fit,idx)
            assert np.all(np.count_nonzero(pred[:,:16]==obs,1)==h)
            bank=(a.add(costs,idx)+17*np.arange(512,dtype=np.int32)+
                  (512*17)*pred[:,16,None].astype(np.int32))
            counts+=np.bincount(bank.ravel(),minlength=9*512*17).reshape(counts.shape)
        weighted+=(counts@penalty).astype(object)*72**h
    past=weighted.sum(0)
    assert int(past.min(axis=1).sum())==row['min_loss']
    loss=int((past[None]+71*weighted).min(axis=2).sum())
    assert loss<=80*row['min_loss']
    return dict(min17=loss,lower17=(80*a.NUM*row['retained']-loss)/
                (80*a.NUM*row['normalizer']))


def main(record):
    start=time.process_time()
    rows=json.loads(Path(record).read_bytes())['cases']
    buyers={b:a.bind(a.archive('buy-'+b)) for b in ('active','rival')}
    out=[]
    cached=None
    for row in rows:
        b,g,k=row['buyer'],row['g'],row['law']
        if b not in buyers:
            continue
        t=buyers[b][g,k]
        assert a.digest([t['x'][:16],t['y'][:16]])==row['prefix']
        assert t['events'][16]['before']==a.digest([t['x'][:16],t['y'][:16],t['x'][16]])
        if cached!=(g,k):
            masks,keys,_,lookup,costs=a.prep(row['shown'],a.make_goals(g),k=='Extend')
            cached=(g,k)
        obs=np.asarray(list(map(abs,t['y'][:16])),dtype=np.uint8)
        fit=a.charges(masks,t['x'][:17],k=='Extend')
        # Supply an arbitrary valid synthetic row to the unused alias monitor.
        free=np.arange(17)
        idx=a.names(lookup,np.array([[a.bits(free[:5]),a.bits(free[5:9]),
                                     a.bits(free[9:13])]],dtype=np.uint32))
        one=a.add(fit,idx)[0,:16].copy()
        hist,cells,_=a.count(fit[:,:16],keys,obs,one)
        assert hist==row['hist']
        v=next_bound(row,cells,lookup,fit,obs,costs)
        out.append(dict(g=g,buyer=b,law=k,upper16=row['upper'],
                        gain=v['lower17']-row['upper'],**v))
    summary={}
    for b in buyers:
        for k in a.LAWS:
            v=[r for r in out if r['buyer']==b and r['law']==k]
            summary[b+'/'+k]=dict(floor=a.average(v,'lower17'),
                                   gain=a.average(v,'gain'),
                                   positive=sum(t['gain']>0 for t in v))
    return dict(cases=out,summary=summary,cpu=time.process_time()-start,
                rss_kib=resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    print(json.dumps(main(sys.argv[1]),sort_keys=True,separators=(',',':')))
