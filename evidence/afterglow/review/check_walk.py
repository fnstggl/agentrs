"""Independent nomination, accepted sequences and measured walk outcomes."""
from pathlib import Path
from collections import Counter,defaultdict
from math import fsum
import json,time
import numpy as np
from afterglow.review import read_deploy as G
if __package__:
    from .check_reach import BUYERS,W,T,P,sha,require,native,many,lower
else:
    from check_reach import BUYERS,W,T,P,sha,require,native,many,lower

METHODS=('joint','uniform','likelihood','marginal','shuffled')
TRAIN=Path('work/.cache/afterglow/training')


def preference(g,s,x,y):
    actions,bank=P.construction(s)
    fake=P.synthetic(len(x))
    inputs,_=P.forecasts(bank,actions,x,y,fake)
    coef=P.weights(W.HERE,TRAIN,g-W.FIRST,100)
    advice={m:np.zeros(len(actions)) if m=='uniform' else P.scores(m,coef,inputs) for m in METHODS}
    shared=dict(proposals=len(actions),alternatives=len(bank),synthetic=fake,
        edits=sha(actions.tobytes()),candidates=sha(bank.tobytes()),
        forecasts=P.seal(inputs),evaluations=(len(x)+4)*len(bank),parameters=P.seal(coef))
    return actions,advice,shared


def sequence(start,actions,ops):
    """Replay accepted edits outside C++ up to the winning visit."""
    data=P.array(start)
    for op in ops:
        assert op&1 and 0<=op<16*len(actions)
        p,j,k,t=actions[op//16]
        move=op//4%4
        i,l=10*p+j+1,10*p+k+1
        if move in (0,2,3):
            data[i],data[l]=data[l],data[i]
        if move in (1,2,3):
            if t<=1:
                data[i+5]=(int(data[i+5])+t)%3+1
            else:
                links=[(j+v)%5 for v in range(1,5)]
                idx=links.index(int(data[81+j]))
                data[81+j]=links[(idx+t-1)%4]
    return P.decode(data)


def score_losses(profiles,x,y):
    # Direct replay from reset. Preserve both signed slope intervals and the
    # soft bias regularizer used in search, separate from the grading OLS.
    predicted=many(profiles,x)
    target=y.ravel()
    h=target.sum()/(len(target)+.35)
    k=predicted.sum(1)/(len(target)+.35)
    centered=predicted-k[:,None]
    variance=(centered*centered).sum(1)+.35*k*k
    cov=(centered*(target-h)).sum(1)+.35*k*h
    gain=np.where(cov<0,-1,1)*np.clip(abs(cov)/np.maximum(variance,1.e-10),.85,1.15)
    b=h-k*gain
    return ((target-gain[:,None]*predicted-b[:,None])**2).sum(1)+.35*b*b


def replay(t,x,y,s,actions,advice,logged):
    code=P.array(s)
    rank=np.ascontiguousarray(advice,np.float64)
    assert len(rank)==len(actions) and np.isfinite(rank).all()
    trace=np.zeros((12,1600),np.int32)
    best=np.zeros((12,86),np.int32)
    log=np.zeros((12,5),np.float64)
    native().readback(len(x),*(a.ctypes.data for a in (x,y,code,rank,trace,best,log)))
    j=int(log[:,0].argmin())
    ops=[int(v) for v in trace[j,:int(log[j,1])] if int(v)&1]
    stats=dict(paths=12,length=1600,prior=sha(rank.tobytes()),log=log.tolist(),
               trace=[sha(path.tobytes()) for path in trace],selection=j,
               unique=len(np.unique(best,axis=0)),distinct=int((best!=code).any(1).sum()),
               best=sha(best.tobytes()),sequence=ops,orders=int(log[:,4].sum()),
               evaluations=12*1601)
    for field,val in stats.items():
        require(logged[field]==val,(t['g'],t['k'],field))
    selected=P.decode(best[j])
    assert sequence(s,actions,logged['sequence'])==selected
    direct=score_losses(np.vstack([best,code]),x,y)
    assert np.allclose(direct[:-1],log[:,0],rtol=0.,atol=1.e-7)
    assert np.max(direct[:-1])<=direct[-1]+1.e-7
    return selected,trace,float(direct[-1]-direct[j])


def record(row,t,a,cap,stats):
    x=np.ascontiguousarray(t['x'][:cap],np.int32)
    y=np.ascontiguousarray(t['y'][:cap],np.float64)
    suffix='-cold' if cap==32 else ''
    key=sha([x.tolist(),y.tolist()])
    base=a['arms']['reheat-minimum'+suffix]
    start=base['s']
    require(base['prefix']==key and lower(start)==base['raw'] and sha(base['raw'].encode())==base['sha'])
    dynamic=start[0]>=2
    if dynamic:
        actions,pref,seal=preference(t['g'],start,x,y)
    stats['dynamic' if dynamic else 'static']+=1
    arms=row['arms']
    pair=arms['joint'+suffix]
    identical=arms['identity'+suffix]
    assert dict(identical,cost=pair['cost'])==pair
    receipt=[]
    saved=None
    for m in (*METHODS,'identity'):
        r=arms[m+suffix]
        work=r['work']
        require(r['prefix']==key and work['anchor']==base['sha'])
        require(all(r['cost'][key]>=base['cost'][key] for key in ('cpu','wall','kib')))
        if not dynamic:
            assert work==dict(anchor=base['sha'],evaluations=0,sequence=[])
            assert r['raw']==base['raw'] and r['s']==start
        else:
            raw,trace,improvement=replay(t,x,y,start,actions,pref['joint' if m=='identity' else m],work)
            assert work['proposal']==seal and raw==r['s']
            if saved is None:
                saved=trace
            assert np.array_equal(trace&14,saved&14)
            uniform=(trace&2)==0
            assert np.array_equal(trace[uniform]>>4,saved[uniform]>>4)
            stats['steps']+=trace.size
            stats['evaluations']+=work['evaluations']
            stats['orders']+=work['orders']
            stats['accepted']+=int((trace&1).sum())
            stats['preference_steps']+=int((~uniform).sum())
            stats['changed_winners']+=int(raw!=start)
            stats['strict_improvements']+=int(improvement>1.e-7)
            if m=='uniform':
                stats['preference_changes']+=int((trace>>4!=saved>>4).sum())
        assert lower(r['s'])==r['raw'] and sha(r['raw'].encode())==r['sha']
        receipt.append([r['sha'],sha(work)])
    return receipt


def check(buyer):
    data=[W.archive(W.HERE,name+'-'+buyer) for name in ('buy','base','walk')]
    stats=Counter()
    trail=[]
    for t,a,w in zip(*data,strict=True):
        assert t['sha']==a['sha']==w['sha']==sha([t['x'],t['y']]) and w['audit']=='joint'
        assert set(w['arms'])=={m+s for m in (*METHODS,'identity') for s in ('','-cold')}
        for n in (16,32):
            trail.append(record(w,t,a,n,stats))
    return dict(stats=stats,sha=sha(trail))


if __name__=='__main__':
    import sys
    t=time.process_time()
    print(json.dumps(dict(buyers={b:check(b) for b in (sys.argv[1:] or BUYERS)},
                    cpu_seconds=time.process_time()-t),indent=2,sort_keys=True))
