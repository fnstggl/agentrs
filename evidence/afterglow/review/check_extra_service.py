"""Independent replay of repeated service, cached sufficient statistics and grades."""
from collections import Counter, defaultdict
from math import fsum
import json,time
import numpy as np
from afterglow.review import read_terminal as R, read_pairs as P
if __package__:
    from .check_extra import W,M,T,read,Judge,sha,total,paid
else:
    from check_extra import W,M,T,read,Judge,sha,total,paid

MODES=('fresh','cache','increment','warm','erase','alt','fast','final')
CAPS=(16,20,24,32)
EMPTY=sha(b'')
STATES=W.HERE.parent/'work/.cache/afterglow'


def reconstruct(t,base,walk,learned,n):
    h=t['g']-W.FIRST
    x=t['x'][:n]
    y=t['y'][:n]
    tag='-cold' if n==32 else ''
    first=base['arms']['reheat-minimum'+tag]
    s=first['s']
    release=learned['arms']['joint-learning'+tag]
    assert first['prefix']==release['prefix']==sha([x,y])
    if s[0]<2:
        assert release['s']==s
        return P.array(s)[None],0
    moves,rank,metadata=R.prepare(W.HERE,STATES,h,s,x,y)
    bank,keep,_,_=R.walk(s,x,y,moves,rank['joint'],metadata,walk['arms']['joint'+tag])
    j=R.nominate(R.inputs(bank,x,y,keep),R.regression(W.HERE,STATES,h),keep)['learning']
    assert release['s']==P.decode(bank[j]) and release['work']['bank']==sha(bank.tobytes())
    return bank[keep],int(keep[:j].sum())


def middle(t,anchor,n):
    """From the separately regenerated Reheat start, recover a 20/24 bank."""
    h=t['g']-W.FIRST
    x,y=t['x'][:n],t['y'][:n]
    assert n in (20,24) and anchor['prefix']==sha([x,y])
    s=anchor['s']
    assert M.lower(s)==anchor['raw'] and sha(anchor['raw'].encode())==anchor['sha']
    u=anchor['work']
    assert u['minimum']==s and (u['chains'],u['steps'],u['style'])==(20,6600,1)
    assert abs(u['logs'][u['first']][0]-paid(s,x,y))<1.e-7
    code=P.array(s)
    if s[0]<2:
        return code[None],0
    moves,rank,_=R.prepare(W.HERE,STATES,h,s,x,y)
    trace=np.empty((12,1600),dtype='<i4')
    best=np.empty((12,86),dtype='<i4')
    results=np.empty((12,5),dtype='<f8')
    words=np.ascontiguousarray(x,dtype='<i4')
    answers=np.ascontiguousarray(y,dtype='<f8')
    preference=np.ascontiguousarray(rank['joint'],dtype='<f8')
    assert words.shape==answers.shape==(n,6) and preference.shape==((320 if s[0]==2 else 800),)
    R.kernel().readback(n,*(part.ctypes.data for part in
                            (words,answers,code,preference,trace,best,results)))
    snapshots=R.recover(code,moves,trace,results[:,1],best)
    winner=int(np.argmin(results[:,0]))
    best[[0,winner]]=best[[winner,0]]
    bank=np.vstack([best,snapshots,code])
    keep=R.unique(bank)
    data=R.inputs(bank,x,y,keep)
    assert abs(data[-1][0]-results[winner,0])<1.e-7
    j=R.nominate(data,R.regression(W.HERE,STATES,h),keep)['learning']
    return bank[keep],int(keep[:j].sum())


def rows(bank,x):
    if bank[0,0]>=2:
        return P.rollout(bank,x).astype(float)
    assert len(bank)==1
    spec=W.D01 if bank[0,0]==0 else [1,[bank[0,1:6].tolist()],[]]
    return W.signal(spec,x)[0].ravel()[None].astype(float)


def moments(bank,x,y):
    z=rows(bank,x)
    return np.stack([z.sum(1),np.square(z).sum(1),(z*np.ravel(y)).sum(1)],axis=1)


def errors(bank,x,y):
    z=rows(bank,x)
    t=np.ravel(y)
    v=z-z.mean(1)[:,None]
    a=np.square(v).sum(1)
    slopes=(v*(t-t.mean())).sum(1)/np.where(a>0,a,1.)
    return np.square(t-t.mean()-slopes[:,None]*v).mean(1)


def increment(old,bank,x,y,m):
    updated=old+moments(bank,x[m:],y[m:])
    assert np.allclose(updated,moments(bank,x,y),atol=1.e-9,rtol=0)
    u,v,w=updated.T
    t=np.ravel(y)
    variance=v-u*u/len(t)
    slope=(w-t.mean()*u)/np.where(variance>0,variance,1)
    err=np.maximum(0,np.var(t)-slope*slope*variance/len(t))
    direct=errors(bank,x,y)
    assert np.allclose(err,direct,atol=1.e-11,rtol=0)
    j=int(np.argmin(err))
    assert direct[j]<=direct.min()+1.e-11
    return j,float(err[j]),updated


def recall(h,mode,bank,old,x,y,m):
    if mode=='increment':
        return increment(old,bank,x,y,m)
    j=0
    if mode=='warm' and len(bank)>1:
        # The independent 109-slot reader masks the padded tail exactly.
        keep=np.arange(109)<len(bank)
        pad=np.vstack((bank,np.repeat(bank[:1],109-len(bank),axis=0)))
        j=R.nominate(R.inputs(pad,x,y,keep),R.regression(W.HERE,STATES,h),keep)['learning']
    return j,float(errors(bank,x,y)[j]),None


def seal(bank,x,y,old):
    if bank is None:
        return b''
    return W.binary(dict(n=len(x),prefix=sha([x,y]),bank=bank.tolist(),
                         stats=old.tolist() if old is not None else None))


def verify_state(w,prior,wire):
    assert w['prior']==prior
    assert type(w['memory']) is str and len(bytes.fromhex(w['memory']))==32
    assert w['memory']==sha(wire) and w['bytes']==len(wire)


def review():
    fields=[read(s) for s in ('buy-active','base-active','walk-active','last-active','service','service_anchors')]
    stats=Counter()
    prices=defaultdict(list)
    trials=defaultdict(list)
    activity=Counter()
    storage=Counter()
    digests=[]
    for t,b,f,z,r,added in zip(*fields,strict=True):
        assert added['sha']==t['sha']==b['sha']==f['sha']==z['sha']==r['sha'] and t['cost']==r['buy']
        assert set(r['arms'])==set(MODES)
        group,k=t['g'],t['k']
        judge=Judge(T.verify(t,'active'),group,stats)
        known={n:reconstruct(t,b,f,z,n) for n in (16,32)}
        prices['buyer'].append(r['buy'])
        assert set(added['arms'])=={'20','24'}
        for n in (20,24):
            anchor=added['arms'][str(n)]
            prices['regeneration'].append(anchor['cost'])
            known[n]=middle(t,anchor,n)
        for mode in MODES:
            steps=r['arms'][mode]
            ds=(32,) if mode=='final' else CAPS
            assert set(steps)=={str(n) for n in ds}
            previous=[]
            old=None
            bank=None
            last=0
            prior=EMPTY
            carried=0
            for n in ds:
                x,y=t['x'][:n],t['y'][:n]
                item=steps[str(n)]
                q=judge.run(t,item,n,previous)
                previous=[item['cumulative']]
                trials[f'{mode}/{n}/{k}'].append(q)
                w=item['work']
                code=P.array(item['body']['s'])
                j,nn=w['index'],w['count']
                assert 0<=j<nn<=109
                if mode=='erase':
                    other=r['arms']['cache'][str(n)]
                    assert item['body']==other['body'] and w==other['work']
                if not carried:
                    assert w['reason']=='start' and w['error'] is None
                else:
                    assert w['reason']==('rebuild' if w['error']>1.2 else 'reuse')
                    idx,err,old=recall(group-W.FIRST,mode,bank,old,x,y,last)
                    assert abs(w['error']-err)<1.e-10,(group,k,mode,n,w['error'],err)
                    if w['reason']=='reuse':
                        assert idx==j and np.array_equal(code,bank[j])
                    stats['checked_recall']+=1
                    if w['reason']=='reuse':
                        assert nn==carried
                if w['reason']!='reuse':
                    ref='alt' if mode in ('alt','fast') else 'fresh'
                    selected=r['arms'][ref][str(n)]
                    assert item['body']==selected['body']
                    assert [j,nn]==[selected['work']['index'],selected['work']['count']]
                    bank=code[None] if nn==1 else None
                    if ref=='alt':
                        assert nn==1
                    else:
                        bank,idx=known[n]
                        assert nn==len(bank) and j==idx and np.array_equal(code,bank[j])
                        if n in (16,32):
                            assert item['body']['raw']==z['arms']['joint-learning'+('-cold' if n==32 else '')]['raw']
                    old=None
                    if mode=='increment' and bank is not None:
                        old=moments(bank,x,y)
                if mode in ('fresh','alt','final'):
                    carried=0
                    wire=b''
                else:
                    if mode in ('fast','cache','erase'):
                        bank=code[None]
                        carried=1
                    else:
                        carried=nn
                    assert bank is not None
                    wire=seal(bank,x,y,old)
                verify_state(w,prior,wire)
                stats['verified_wires']+=1
                storage[mode]=max(storage[mode],w['bytes'])
                prior=w['memory']
                last=n
                activity[f"{mode}/{w['reason']}"]+=1
                digests.append([item['body']['sha'],w['memory'],item['score']['prefix']])
            prices[mode].extend(previous)
            stats['peak_cumulative_cpu']=max(stats['peak_cumulative_cpu'],previous[0]['cpu'])
    work={m:total(*u) for m,u in prices.items()}
    means={name:fsum(v)/8 for name,v in trials.items()}
    assert all(len(v)==8 for v in trials.values())
    base=work['fresh']['cpu']
    bought=work['buyer']['cpu']
    comparison={}
    for m in MODES:
        price=work[m]['cpu']
        loss={f'{n}/{k}':means[f'fresh/{n}/{k}']-means[f'{m}/{n}/{k}']
              for n in ((32,) if m=='final' else CAPS) for k in W.KINDS}
        worst_mean=max(loss,key=loss.get)
        comparison[m]=dict(save_fit=1-price/base,save_total=1-(price+bought)/(base+bought),
            max_loss=loss[worst_mean],at=worst_mean)
    return dict(stats=stats,costs=work,activity=activity,peak_serialized_bytes=storage,
                q=means,against_fresh=comparison,digest=sha(digests))


if __name__=='__main__':
    tic=time.process_time()
    result=review()
    result['cpu_seconds']=time.process_time()-tic
    print(json.dumps(result,sort_keys=True,indent=1))
