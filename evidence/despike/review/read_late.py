"""Delayed information readback. Operates on supplied offers and paid observations."""
from collections import Counter,defaultdict
import argparse
import json
import math
import gzip
from pathlib import Path

import numpy as np

if __package__:
    from .read_world import CASES,KINDS,HERE,OPEN,clean,display,eligible,fit,perturb,require,sha,world
    from .read_machine import inspect
    from .read import targets
    from .read_tape import fixed
    from .read_service import ZERO,account,receipt,offer
else:
    from read_world import CASES,KINDS,HERE,OPEN,clean,display,eligible,fit,perturb,require,sha,world
    from read_machine import inspect
    from read import targets
    from read_tape import fixed
    from read_service import ZERO,account,receipt,offer

ARMS=dict(start='start',frozen='real',reopen='real',fresh='real',rival='real',
          repeat='repeat',truncate='truncate',neutral='neutral')
WARM=('reopen','repeat','truncate','neutral','mutation')


def histories(row,s,pol):
    g=row['g']
    rng=np.random.default_rng([91026,g])
    periods=rng.integers(8,size=(30,4))
    neutral=OPEN+periods[:,np.arange(35)%4].tolist()
    orders=neutral[:24]+fixed(g,'spread')[0][-8:]
    noise=perturb(g)
    def answers(words):
        return ((display(clean(s,words),pol)+noise)%8).tolist()
    full=answers(orders)
    routine=answers(neutral)
    require(full[:24]==routine[:24])
    logs=row['tapes']
    source={'real':(orders,full,8),'neutral':(neutral,routine,8),
            'start':(orders[:16],full[:16],16),'truncate':(orders[:24],full[:24],8),
            'repeat':(orders[:16]*2,full[:16]*2,0)}
    require(set(logs)==set(source))
    for k,(x,y,n) in source.items():
        t=logs[k]
        require(t['x']==x and t['y']==y and t['sha']==sha([x,y]),'tape')
        require([t[j]for j in ('orders','moves','replies')]==[n,37*n,4*n],'purchase count')
        if k=='repeat':
            require(t['cost']==ZERO and t['ok'] is True)
        else:
            require(eligible(t['cost'])==t['ok'])
    require(sum(t['orders']for t in logs.values())==40)
    return logs


def search_check(w,x,y,proposed,initial):
    n=len(x)
    m=4*n
    calls=Counter()
    age=np.lib.stride_tricks.sliding_window_view(np.asarray(x),32,axis=1)[:,:,::-1]
    obs=np.asarray(y)[:,:,None]
    lag=np.minimum(np.count_nonzero(age!=obs,axis=(0,1)),np.count_nonzero(age!=7-obs,axis=(0,1)))
    head,errors=fit(clean(proposed,x),y)
    count=3072 if initial else 6144
    chains=48 if initial else 80
    require(w['chains']==chains and w['count']==count and w['kind']==int(not initial))
    require(w['seed']==93011+w['kind'] and w['force'] is False)
    stopped=int(lag.min())*20<=3*m
    require(w['lag']==lag.argmin() and w['errors'][0]==lag.min() and w['stop']==stopped,'lag')
    require(len(w['errors'])==1+(0 if stopped else 2*chains))
    require(w['rates'][0]==count*(len(w['errors'])-1))
    require(all(type(z)is int and 0<=z<=m for z in w['errors']))
    require(len(w['subset'])==len(set(w['subset'])) and w['winner'] in w['subset'])
    require(all(0<=i<len(w['errors'])for i in w['subset']))
    order=sorted(w['subset'],key=lambda i:(w['errors'][i]-6*(i==0),i))
    require(order==w['subset'] and 0 in order)
    require(w['errors'][w['winner']]==min(errors),'candidate loss')
    require(min(fit(clean(w['minimum'],x),y)[1])==min(w['errors']),'minimum')
    if stopped:
        require(proposed==[[int(lag.argmin())]] and w['proposals']==sha([proposed]))
    extra=len(w['subset'])*(512+m)
    require(w['ticks']==m*(32+w['rates'][0]+len(w['errors'])-1)+extra,'work')
    calls['ticks']+=w['ticks']
    calls['tested']+=w['rates'][0]
    calls['stops']+=int(stopped)
    return errors,calls


def decision(entry,name,x,y,old):
    w=entry['work']
    model=entry['body']['s']
    require(w['input']==sha([x,y]),'fit history')
    if name=='frozen':
        require(entry['charge']==ZERO and model==old and set(w)=={'input'})
        return Counter()
    candidate=w['offer']
    if name=='rival':
        err=fit(clean(candidate,x),y)[1]
        counts=offer(w['search'],len(x),err)
    else:
        err,counts=search_check(w['search'],x,y,candidate,name=='start')
    if name in WARM:
        pre=fit(clean(old,x),y)[1]
        hold=min(pre)<=min(err)
        require(w['prior']==old and w['losses']==[pre,err] and w['retained'] is hold,'guard')
        require(model==(old if hold else candidate),'selection')
        counts['retained']+=int(hold)
        counts['paid_tie']+=int(min(pre)==min(err))
        counts['choice_comparisons']+=2*len(x)*4
    else:
        require(model==candidate)
    return counts


def orbit(s):
    if s==[[0]]:
        return [s]
    if len(s)==1:
        age=s[0][0]
        vals=[a for a in range(1,32) if a%4==age%4]
        k=vals.index(age)
        return [[[v]] for v in vals[k:]+vals[:k]]
    return [sorted(sorted((v+4*j)%32 for v in group)for group in s)for j in range(8)]


def ceiling(levels):
    """Exact best mean hits for one common vector and one bit per alternative."""
    m,n=levels.shape
    require(1<=m<=8 and levels.min()>=0 and levels.max()<8)
    index=8*np.arange(n)
    best=0
    for mask in range(1<<(m-1)):
        signs=((mask>>np.arange(m))&1)[:,None]
        assigned=levels^(7*signs)
        bins=np.bincount((assigned+index).ravel(),minlength=8*n).reshape(n,8)
        best=max(best,int(bins.max(1).sum()))
    return best


def upper(s,pol,x,streams):
    menu=orbit(s)
    m=len(menu)
    require(menu[0]==s and len({sha(t)for t in menu})==m)
    require(all(np.array_equal(clean(s,x[:24]),clean(t,x[:24]))for t in menu))
    out=np.stack([display(clean(t,np.vstack(streams)),pol).ravel()for t in menu])
    # Pair by involution. Nonzero lags divisible by four have a seventh
    # option, age 28, fixed instead of pairing with an illegal age zero.
    if m==7:
        i=(s[0][0]//4)-1
        peer=((i^1)-i)%7 if i<6 else 0
    else:
        peer=m//2
    diff=np.count_nonzero(out[0]!=out[peer])
    inv=np.count_nonzero(out[0]!=7-out[peer])
    pair=2*out.shape[1]-int(min(diff,inv))
    require(pair==ceiling(out[[0,peer]]))
    hits=ceiling(out)
    return dict(alternatives=m,pair=pair,orbit=hits,per=out.shape[1])


def audit(root):
    records=json.loads(gzip.decompress((root/'late.json.gz').read_bytes()))
    require([(v['g']-2000,v['k'])for v in records]==CASES)
    figures=defaultdict(list)
    meters=defaultdict(Counter)
    examples=[]
    pairs=[]
    events=Counter()
    cases=[]
    for p in records:
        g,k=p['g'],p['k']
        s,pol=world(g,k)
        logs=histories(p,s,pol)
        tests,target,_=targets(g,s,pol)
        controls=p['arms']
        require(set(controls)==set(ARMS))
        start=controls['start']
        old=start['body']['s']
        full=logs['real']['x']
        actual=display(clean(s,full),pol)
        guess=display(clean(old,full),start['score']['head'])
        mist=np.flatnonzero(np.any(guess!=actual,axis=1))
        first=int(mist[0])if len(mist)else -1
        require(p['first']==first and p['late']==(first>=24),'late stratum')
        cert=upper(s,pol,full,tests)
        pairs.append([g,k,cert])
        events['late']+=int(first>=24)
        events['purchases']+=sum(t['orders']for t in logs.values())
        events['moves']+=sum(t['moves']for t in logs.values())
        events['replies']+=sum(t['replies']for t in logs.values())
        require(controls['fresh']['work']['offer']==controls['reopen']['work']['offer'])
        require(controls['fresh']['work']['search']==controls['reopen']['work']['search'])
        events['warm_cold_program_difference']+=int(controls['reopen']['body']!=controls['fresh']['body'])
        events['warm_cold_hit_difference']+=int(controls['reopen']['score']['hits']!=controls['fresh']['score']['hits'])
        require(controls['frozen']['body']==start['body'])
        require(controls['frozen']['score']['features']==start['score']['features'])
        q={}
        for name,tag in ARMS.items():
            e=controls[name]
            t=logs[tag]
            require(e['source']==tag)
            x,y=t['x'],t['y']
            meters[name].update(decision(e,name,x,y,old))
            err,fee=receipt(e,x,y,tests,target,t['ok'])
            sc=e['score']
            q[name]=sc['q']
            meters[name]['requests']+=1
            meters[name]['misses']+=int(not sc['ok'])
            meters[name]['head_ties']+=int(err[0]==err[1])
            meters[name]['changes']+=int(e['body']['s']!=old)
            meters[name]['cpu']+=fee['cpu']
            # Sensitivity only. The atomic grade uses each recorded request's
            # new fit plus head, and each tape's most recent purchase block.
            related=[logs['start']['cost']]
            if tag not in ('start','repeat'):
                related.append(logs['truncate']['cost'])
            if tag in ('real','neutral'):
                related.append(logs[tag]['cost'])
            if name in WARM or name=='frozen':
                related.extend([start['charge'],start['score']['fee']])
            inclusive=account(related+[fee])
            meters[name]['inclusive_misses']+=int(not eligible(inclusive))
            meters[name]['inclusive_cpu']+=inclusive['cpu']
            figures[k+' '+name].append(sc['q'])
            if first>=24:
                figures['late '+name].append(sc['q'])
            cases.append([g,k,name,sc['prefix'],sc['artifact'],sha(e['work']),err,sc['hits'],sc['q']])
        events['sign_changes']+=int(start['score']['head']!=controls['frozen']['score']['head'])
        obs=logs['real']['y']
        edited=obs[:24]+display(obs[24:],1).tolist()
        alt=p['mutation']
        meters['mutation'].update(decision(alt,'mutation',full,edited,old))
        meters['mutation']['misses']+=int(not eligible(alt['charge']))
        meters['mutation']['cpu']+=alt['charge']['cpu']
        _,sample,raw=inspect(alt['body'],full,tests)
        other,los=fit(sample,edited)
        changed=controls['reopen']
        reference=changed['score']
        correct=display(raw,other)
        given=np.frombuffer(bytes.fromhex(reference['features']),dtype='u1')
        events['changed_offer']+=int(alt['work']['offer']!=changed['work']['offer'])
        events['changed_body']+=int(alt['body']['sha']!=reference['artifact'])
        events['changed_raw']+=int(np.any(raw!=given))
        events['changed_display']+=int(np.any(correct!=display(given,reference['head'])))
        examples.append([g,k,first,other,los,alt['body']['sha'],int((correct==target).sum()),q])
    limits={}
    for k in KINDS:
        block=[b for _,kind,b in pairs if kind==k]
        data=[[b['pair']/(2*b['per']),b['orbit']/(b['per']*b['alternatives'])]for b in block]
        limits[k]=[math.fsum(v)/8 for v in zip(*data)]
    return dict(events=events,work=meters,mean={k:math.fsum(v)/len(v)for k,v in figures.items()},
                bounds=limits,provenance=sha(cases),units=examples,orbits=pairs)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(audit(p.parse_args().root),sort_keys=True,indent=2))
