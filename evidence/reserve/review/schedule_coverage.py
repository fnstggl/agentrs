"""Post-selection diagnostics on the retained alternatives, with calibrated heads."""
from collections import Counter

import numpy as np
from reserve.review import guided_bank as bank

r,h,check=bank.r,bank.h,bank.check
STRUCTURAL=('Reserve','Fill')
CAPS=('16/16','16/32','32/32')


def mistakes(train,paid,goal,truth):
    """A row per candidate. Count goal errors using the paid majority only."""
    wins=np.zeros_like(train,dtype=np.int8)
    wins[:,paid==1]=1
    wins[:,paid==0]=-1
    signed=(wins*train).sum(axis=1)
    head1=(signed>=0).astype(np.uint8)
    head0=(wins.sum(1)-signed>0).astype(np.uint8)
    decisions=np.where(goal,head1[:,None],head0[:,None])
    return np.count_nonzero(decisions!=truth,axis=1).tolist()


def inspect(key,tape,goal,fit,reported,name):
    check(tape['sha']==fit['sha']==reported['sha'],'retained bank record')
    if key[1] not in STRUCTURAL:
        return {}
    truth,flip=h.world(*key)
    target=np.asarray(goal['y'],np.uint8).ravel()
    paid=np.asarray(tape['y'],np.uint8).ravel()
    table={}
    for n,suffix in ((16,''),(32,'-cold')):
        log=fit['log'][str(n)]
        models,prices=bank.programs(log['bank'])
        train,_=bank.run(models,tape['x'])
        held,_=bank.run(models,goal['x'])
        check(np.array_equal(prices[:,1],
             np.count_nonzero(train[:,:14*n]!=(paid[:14*n]^flip),axis=1)),'paid errors')
        exact=[i for i,candidate in enumerate(models)
               if prices[i,1]==0 and h.witness(candidate,truth) is None]
        tied=prices[:,0]==log['best']
        main=log['main']
        for cap in ([16,32] if n==16 else [32]):
            grade=reported['arms'][name+suffix][str(cap)]
            loss=mistakes(train[:,:14*cap],paid[:14*cap],held,target)
            best=loss.index(min(loss))
            check(not grade['ok'] or loss[main]==round((1-grade['q'])*3072),'deployed loss')
            head=r.head(h.evaluate(tape['x'][:cap],models[best]),paid[:14*cap].tobytes())
            z=h.evaluate(goal['x'],models[best])
            check(sum(p!=q for p,q in zip(r.classify(head,z),target.tobytes()))==loss[best],
                  'Hall extreme replay')
            item=dict(retained=len(models),minimum=int(tied.sum()),consistent=int((prices[:,1]==0).sum()),
                  exact=exact,picked=main,best=best,errors=loss,eligible=grade['ok'],
                  tied=min(v for v,t in zip(loss,tied) if t),minimum_error=loss[best],chosen=loss[main])
            if 'alt' in log:
                item['alternative']=log['alt']
            table[f'{n}/{cap}']=item
    return table


def buyer(root,name,mode,tapes,held,support=False):
    tag=mode+'-'+name
    fits,grades=[r.read(root,k+tag) for k in ('','go-')]
    submitted=r.read(root,'support-'+tag) if support else None
    per_law={law:{cap:Counter() for cap in CAPS} for law in STRUCTURAL}
    records=[]
    for key,tape in tapes.items():
        table=inspect(key,tape,held[key],fits[key],grades[key],mode)
        if submitted:
            entry=submitted[key]
            check(entry['sha']==tape['sha'] and entry['banks']==r.digest(fits[key]['log']),'support lock')
            r.same(entry['table'],table,'support errors')
        if not table:
            continue
        records.append([key,table])
        for cap,values in table.items():
            losses=values['errors']
            best=values['minimum_error']
            picked=values['chosen']
            per_law[key[1]][cap].update(banks=1,entries=len(losses),selected=picked,any=best,
                same_deficit=values['tied'],reachable=int(bool(values['exact'])),
                chosen_exact=int(values['picked'] in values['exact']),perfect=int(best==0),
                acceptable=int((3072-best)/3072>=.97),selection_gap=int(picked>best))
    return dict(sha=r.digest(records),submitted=support,summary=per_law)
