"""Replay Rival conditional on the public factor beam and question-price code."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
from pages.review import rival as engine, rival_buyer as design
if __package__:
    from .read_world import HERE,OPEN,archive,sha,require
    from .read_tape import verify
    from .read_pool import outputs
else:
    from read_world import HERE,OPEN,archive,sha,require
    from read_tape import verify
    from read_pool import outputs


def canonical(bank):
    a=bank.copy()
    ids=a[:,2:]
    first=(ids[:,:,None]==np.arange(4)).argmax(1)
    remap=first.argsort(1).argsort(1)
    ids[:]=np.take_along_axis(remap,ids,axis=1)
    require(np.array_equal(a[:,:2],bank[:,:2]))
    return a


def evidence(m,x,y):
    z=outputs(m,x)
    loss=np.count_nonzero(z!=y,axis=(1,2))
    return np.column_stack([loss,np.size(y)-loss])


def refit(x,y,bill):
    a,d,w=engine.fit(x,y,(2,2048,48))
    require(np.array_equal(a,canonical(a)))
    require(np.array_equal(d,evidence(a,x,y)))
    bill['fits']+=1
    bill['stops']+=int(w['stop'])
    bill['forecast_history']+=w['ticks']+w['simple_ticks']
    for stats in w['search']:
        for k in engine.FIELDS:
            if k!='omitted_lower':
                bill[k]+=stats[k]
        bill['forecast_history']+=stats['checked']
    if len(a)==28:
        return a,d
    top=a[28+int(d[28:].min(1).argmin())]
    i,j=np.triu_indices(28,1)
    mask=top[2+i]!=top[2+j]
    i,j=i[mask]+2,j[mask]+2
    proposal=np.tile(top,(len(i),1))
    loc=np.arange(len(i))
    proposal[loc,i]=top[j]
    proposal[loc,j]=top[i]
    u=proposal.copy()
    u[:,0]=5-u[:,0]
    m=np.unique(np.vstack((a,u,proposal)),axis=0)
    bill['swap_trials']+=2*len(i)
    bill['swap_additions']+=len(m)-len(a)
    bill['forecast_history']+=np.size(y)*len(m)
    return m,evidence(m,x,y)


def acquire(t,report,changed,removal,entries):
    verify(t,'rival')
    rng=np.random.default_rng(424701)
    main,marker=design.broad(rng)
    initial=design.prior(rng)
    bill=Counter()
    earliest=None
    first_removal=None
    for n,event in enumerate(t['events']):
        x=t['x'][:n]
        y=t['y'][:n]
        if n<8:
            m,p=design.seedbank(initial,x,y,bill)
            if n:
                d=evidence(m,x,y)
            else:
                d=np.zeros((len(m),2))
        else:
            m,d=refit(x,y,bill)
            p=engine.weights(m,d)
        # Check the replayed vote against weights formed by rates, not logits.
        prior=np.choose(m[:,0],[.2,.1/27,.1/(384 if n<8 else engine.COUNT),.1/(384 if n<8 else engine.COUNT)])
        w=prior[:,None]*np.power(1./19,d-d.min())
        w/=w.sum()
        require(abs(p-w).max()<1.e-12)
        policy='opening'if n<2 else 'direct'if n<4 else 'marker' if n<11 and p[:28].sum()>.65 else 'direct' if n<8 else 'adaptive'
        support=len(m)
        gain=None
        local=None
        if n>=8 and len(m)>28:
            a=canonical(m)
            unique,first=np.unique(a,axis=0,return_index=True)
            removed=len(m)-len(unique)
            reject=np.setdiff1d(np.arange(len(m)),first)
            report['renumbered']+=int(np.any(a!=m))
            report['redundant']+=int(removed>0)
            report['duplicate_rows']+=removed
            report['maximum_removed']=max(report['maximum_removed'],removed)
            report['max_mass']=max(report['max_mass'],float(p[reject].sum()))
            if not np.array_equal(m,unique):
                v=engine.weights(unique,d[first])
                require(np.array_equal(evidence(unique,x,y),d[first]))
                rng2=deepcopy(rng)
                if n<11 and v[:28].sum()>.65:
                    q=marker[n-4]
                else:
                    q=design.choose(unique,v,rng2,Counter())[0]
                # Isolate redundancy alone by keeping original order and labels.
                if removed:
                    keep=np.sort(first)
                    temp=engine.weights(m[keep],d[keep])
                    if n<11 and temp[:28].sum()>.65:
                        q0=marker[n-4]
                    else:
                        q0=design.choose(m[keep],temp,deepcopy(rng),Counter())[0]
                    report['removal_only_differences']+=int(q0!=t['x'][n])
                    if q0!=t['x'][n] and first_removal is None:
                        first_removal=n+1
                        removal.append([t['g'],t['k'],n+1,removed,len(m),q0,t['x'][n]])
                if q!=t['x'][n]:
                    report['canonical_differences']+=1
                    if earliest is None:
                        earliest=n+1
                        local=[t['g'],t['k'],earliest,removed,len(m),q,t['x'][n]]
                        changed.append(local)
        if policy=='adaptive':
            word,gain,support=design.choose(m,p,rng,bill)
        else:
            word=OPEN[n]if n<2 else marker[n-4]if policy=='marker'else main[n-2]
        require(word==t['x'][n]and policy==event['policy'])
        z=outputs(m,[word])[:,0,:]
        bill['forecast_ticks']+=z.size
        pred=.05+.9*(p[:,0]@z+p[:,1]@(1-z))
        require(pred.tolist()==event['forecast']and gain==event['information'])
        require(support==event['support']and len(m)==event['members'])
        require(event['trials']==bill['questions'] and event['simple']==float(p[:28].sum()))
        report['orders']+=1
        report['adaptive']+=int(policy=='adaptive')
        entries.append([t['sha'],n,sha(m.tobytes()),sha(event)])
    require(dict(bill)==t['work'],'work')


def audit(root):
    report=Counter()
    changed=[]
    removal=[]
    entries=[]
    for t in archive(root,'buy-rival'):
        acquire(t,report,changed,removal,entries)
    return dict(report=report,first=changed,removal_first=removal,digest=sha(entries))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(audit(p.parse_args().root),sort_keys=True,separators=(',',':')))
