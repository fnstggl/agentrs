"""Trace specialized inversion and backoff, independent of the primary grade reader."""
import argparse
from functools import lru_cache
from collections import Counter
from pathlib import Path
import json
import numpy as np
if __package__:
    from .read_world import OPEN,archive,profiles,require,sha,simulate
    from .read_deploy import signature
    from .read_tape import FIXED,layout,verify,compare_gauge
else:
    from read_world import OPEN,archive,profiles,require,sha,simulate
    from read_deploy import signature
    from read_tape import FIXED,layout,verify,compare_gauge


def flat(t):
    v=t['y'][0][0]-4
    tops=[row[0]-v for row in t['y'][2:13]]
    return [1,[[0,0,0,h,h,h,0,0] for h in tops]]


def forecast_rival(t,stats):
    x,y=t['x'],t['y']
    shift=y[0][0]-4
    rng=np.random.default_rng(403152)
    prior=np.zeros((192,12,8),dtype='i8')
    prior[:,:,3:6]=4
    prior[:,1:,3:6]=rng.integers(3,6,(192,11,3))
    prior[:,1:,:3]=rng.integers(3,size=(192,11,3))
    prior[:,1:,0]=0
    prior[:96,1:,6:]=rng.integers(1,3,(96,11,2))
    require(x[:13]==OPEN+[w[:5]+[10*i+4]for i,w in enumerate(layout()[:11],1)])
    init=early(prior.tobytes())
    costs=Counter(orders=32,moves=256,inputs=576,outputs=192)
    require(len(t['events'])==32)
    for j,(e,row) in enumerate(zip(t['events'],x)):
        require((e['before'],e['n'])==(t['seals'][j],j))
        check=None
        if j<13:
            require(e['policy']==('opening' if j<2 else 'gauge'))
            check=init[:,j]+(shift if j else 0)
            count=192
        else:
            w=e['inference']
            require(e['policy'] in ('beam','explore'))
            for k in ('factor_entries','flat_trials','checked_orders','equalities','unions','elimination_cells'):
                costs[k]+=w.get(k,0)
            cand=flat(t)
            isflat=matches(cand,x[:j],y[:j],shift)
            require(isflat==w.get('flat',False))
            if isflat:
                count=1
                check=simulate(cand,[row])[0]+shift
            elif 'fallback' in w:
                count=192
                check=np.stack([simulate([3 if l<96 else 2,r[1:].tolist()],[row])[0][0]
                              for l,r in enumerate(prior)])+shift
            else:
                posterior(w,j,256,shift)
                count=w['retained']
            if 'plan' in e:
                p=e['plan']
                for key in ('candidates','trials','filtered'):
                    costs[key]+=p[key]
                require(count>1 and len(p['responses'])==len(p['beam'])==5)
                require((e['policy']=='explore')==(p['responses'][0]==1))
            if e['policy']=='explore':
                require(row==rng.integers(120,size=6).tolist())
            else:
                require('plan' in e)
        if check is not None:
            require(sha(check.astype('<i8').tobytes())==e['predictions'])
            require([int(np.bincount(c).argmax())for c in check.T]==e['forecast'])
            stats['verified_forecasts']+=1
        else:
            stats['conditional_forecasts']+=1
        costs['forecast_placements']+=count*6
    require(dict(costs)==t['work'])




@lru_cache
def early(blob):
    rows=np.frombuffer(blob,dtype='i8').reshape(192,12,8)[:,1:]
    sequence=OPEN+[w[:5]+[i*10+4] for i,w in enumerate(layout()[:11],1)]
    return np.stack([simulate([2+int(i<96),v.tolist()],sequence)[0]for i,v in enumerate(rows)])


def posterior(w,n,limit,h):
    p,q=w['neutral'],w['keyed']
    require(0<=p<=q and q>0 and w['offset']==h)
    require(w['relative']==q/(p*(1<<21)+q))
    require(0<w['retained']<=limit and w['checked_orders']==n*w['retained'])
    require(w['fully_listed']==(p in (0,q) and w['retained']==q))


def matches(s,x,y,h):
    return (simulate(s,x)[0]+h).tolist()==y


def check(root,buyer):
    records=[archive(root,r+'-'+buyer) for r in ('buy','base','challenge')]
    stats=Counter()
    receipt=[]
    for t,old,c in zip(*records,strict=True):
        truth,h=verify(t,buyer)
        target=signature(truth)
        x,y=t['x'],t['y']
        if buyer=='rival':
            forecast_rival(t,stats)
        if buyer=='bridge':
            compare_gauge(t,truth)
            require(len(t['events'])==32)
            for n,e in enumerate(t['events']):
                require(e['ordinal']==n+1 and e['stage']==('anchor' if n<2 else
                     'geometry' if n<13 else 'key' if n<20 else 'center'))
                if n<13:
                    z=simulate([0,[]],[x[n]])[0][0]+(h if n else 0)
                    require(z.tolist()==e['forecast'])
            require(all(q%10//2-p%10//2 in (0,1)for w in x[20:]for p,q in zip(w,w[1:])))
        require(t['sha']==c['sha']==old['sha'] and c['audit'] is None)
        require(set(c['arms'])=={'center','bridge','center-cold','bridge-cold'})
        for n,tag in ((16,''),(32,'-cold')):
            center=all(w[:5]==v[:5]for w,v in zip(x[2:13],layout()[:11]))
            bridge=(x[:min(n,20)]==(OPEN+layout())[:n] and
                    all(q%10//2-p%10//2 in (0,1)for w in x[20:n]for p,q in zip(w,w[1:])))
            for name,allowed in (('center',center),('bridge',bridge)):
                a=c['arms'][name+tag]
                w=a['work']
                d=w['inversion']
                peer=old['arms']['consensus'+tag]
                eq=signature(a['s'])==target
                stats['cases']+=1
                if w['fallback']:
                    if allowed:
                        require(name=='center' and d['fallback']=='separator')
                        stats['separator']+=1
                    require(w['parent']==peer['sha'])
                    require({**a,'work':peer['work'],'cost':peer['cost']}==peer)
                    require(all(a['cost'][k]>=v for k,v in peer['cost'].items()))
                    stats['fallback_'+name]+=1
                else:
                    require(allowed and matches(a['s'],x[:n],y[:n],h))
                    if name=='bridge':
                        require(d['supported'] and d['shift']==h)
                        if d['resolved']:
                            require(eq and n>=20)
                            stats['resolved']+=1
                        stats['bridge']+=1
                    elif d['flat']:
                        require(d['offset']==h and profiles(a['s'])==profiles(flat(t)))
                        stats['flat']+=1
                    else:
                        posterior(d,n,768,h)
                        require(0<=d['choice']<d['retained'] and d['pair_tests']==1440*d['retained'])
                        require(d['certified']==(d['fully_listed'] and d['transfer_agreement']))
                        if d['certified']:
                            require(eq)
                            stats['certified']+=1
                        if d['transfer_agreement']:
                            require(d['choice']==0)
                            pair=np.array([[10*i+r//2,10*j+2*s+r%2]for i in range(12)
                                    for j in range(12)for s in range(3)for r in range(2 if s==0 else 4)])
                            z=simulate(a['s'],pair)[0][:,1].astype('u1')
                            require(sha(z.tobytes()*d['retained'])==d['transfers'])
                        else:
                            require(d['mock_placements']==d['retained']*128*28)
                            require(0<=d['estimated']<=d['unrestricted']<=1)
                        stats['structural']+=1
                receipt.append([t['g'],t['k'],n,name,a['sha'],w['fallback'],eq])
    return dict(stats=stats,digest=sha(receipt))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    a=p.parse_args()
    print(json.dumps({b:check(a.root,b)for b in (*FIXED,'active','bridge','rival')},
          sort_keys=True,indent=2))
