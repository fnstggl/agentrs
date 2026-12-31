"""Delayed information readback. Operates on supplied offers and paid observations."""
from collections import Counter,defaultdict
import argparse
import json
import math
import gzip
from pathlib import Path

import numpy as np

if __package__:
    from .read_world import CASES,KINDS,HERE,OPEN,clean,targets,eligible,fit,perturb,require,sha,world
    from .read_machine import inspect
    from .read_service import ZERO,account,receipt,offer
else:
    from read_world import CASES,KINDS,HERE,OPEN,clean,targets,eligible,fit,perturb,require,sha,world
    from read_machine import inspect
    from read_service import ZERO,account,receipt,offer

ARMS=dict(start='start',frozen='real',reopen='real',fresh='real',rival='real',
          repeat='repeat',truncate='truncate',neutral='neutral')
WARM=('reopen','repeat','truncate','neutral','mutation')



def histories(row,s,pol,focused=False):
    g=row['g']
    rng=np.random.default_rng([33098 if focused else 33096,g])
    if focused:
        a,b=map(int,rng.choice(28,2,replace=False))
        neutral=OPEN+[[8*a,8*b+7]*3 for _ in range(30)]
    else:
        neutral=OPEN+[[8*int(t)+7*(i%2) for i,t in enumerate(rng.choice(28,6,replace=False))]
                      for _ in range(30)]
    orders=neutral[:24]
    for _ in range(8):
        i,j=map(int,rng.choice(28,2,replace=False))
        orders.append([8*i+5,8*j+2,8*i+3,8*i,8*i,8*j+6])
    noise=perturb(g)
    def answers(words):
        return (clean(s,words)^pol^noise).tolist()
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
        require([t[j]for j in ('orders','moves','replies')]==[n,20*n,6*n],'purchase count')
        if k=='repeat':
            require(t['cost']==ZERO and t['ok'] is True)
        else:
            require(eligible(t['cost'])==t['ok'])
    require(sum(t['orders']for t in logs.values())==40)
    return logs



def search_check(w,x,y,proposed,initial):
    n=len(x)
    m=6*n
    calls=Counter()
    cmp=[[0,0,[]]]+[[1,i,[]]for i in range(1,28)]
    simple=[fit(clean(t,x),y)for t in cmp]
    losses=[min(e)for _,e in simple]
    winner=min(range(28),key=lambda i:losses[i]-2*(i==0))
    head,errors=fit(clean(proposed,x),y)
    steps,chains=(1536,48) if initial else (3072,80)
    require(w['chains']==chains and w['steps']==steps and w['kind']==int(not initial))
    require(w['seed']==33082+w['kind'] and w['force'] is False)
    stopped=losses[winner]*100<12*m
    require(w['simple']==winner and w['errors'][:28]==losses and w['stop']==stopped,'simple')
    require(len(w['errors'])==28+(0 if stopped else 2*chains))
    require(w['rates'][0]==steps*(len(w['errors'])-28))
    require(all(type(z)is int and 0<=z<=m for z in w['errors']))
    order=w['subset']
    require(len(order)==len(set(order))==len(w['flip']) and w['winner'] in order)
    require(all(0<=i<len(w['errors'])for i in order))
    adj=[w['errors'][i]-7*(i<28)-2*(i==0) for i in order]
    require(adj==sorted(adj))
    for i,(a,_)in enumerate(simple):
        require(i in order and w['flip'][order.index(i)]==a)
    j=w['winner']
    require(w['errors'][j]==min(errors) and w['flip'][order.index(j)]==head,'candidate loss')
    if j<28:
        require(proposed==cmp[j])
    require(min(fit(clean(w['minimum'],x),y)[1])==min(w['errors']),'minimum')
    if stopped:
        # No missing structural rows here. Regenerate the complete synthetic
        # matrix using the independent interpreter, comparing its digest.
        bank=bytes(v for i in range(28)for v in [int(i>0),i]+[0]*28)
        require(w['proposals']==sha(bank))
        rng=np.random.default_rng(33084)
        seq=rng.integers(224,size=(64,12))
        stay=rng.random((32,12))<.6
        for i,row in enumerate(stay):
            for j in range(1,12):
                if row[j]:
                    seq[i,j]=8*(seq[i,j-1]//8)+seq[i,j]%8
        z=np.asarray([clean(cmp[k],seq)[:,1:].ravel()^simple[k][0]for k in order])
        require(w['forecast']==sha(z.tobytes()))
        prob=np.exp((min(adj)-np.array(adj))/.8)
        d=2.*z-1
        value=d@((prob/prob.sum())@d)
        require(w['winner']==order[int(np.argmax(value))],'medoid')
    extra=len(order)*(768+m)
    require(w['ticks']==m*(len(w['errors'])+w['rates'][0])+extra,'work')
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
        counts=offer(w['search'],len(x))
    else:
        err,counts=search_check(w['search'],x,y,candidate,name=='start')
    if name in WARM:
        pre=fit(clean(old,x),y)[1]
        hold=min(pre)<=min(err)
        require(w['prior']==old and w['losses']==[pre,err] and w['retained'] is hold,'guard')
        require(model==(old if hold else candidate),'selection')
        counts['retained']+=int(hold)
        counts['paid_tie']+=int(min(pre)==min(err))
        counts['choice_comparisons']+=2*len(x)*6
    else:
        require(model==candidate)
    return counts



def ceiling(a,b):
    d=int(np.count_nonzero(a!=b))
    return 2*a.size-min(d,a.size-d)


def twins(rows):
    paired=[]
    for g in sorted(rows):
        (t,a),(u,b)=rows[g]
        require((t['k'],u['k'])==('Neighbor','Header') and a.size==b.size==5888)
        for q in ('start','repeat','truncate','neutral'):
            require(t['tapes'][q]['sha']==u['tapes'][q]['sha'])
            require(t['arms'][q]['body']==u['arms'][q]['body'])
        r,s=t['tapes']['real'],u['tapes']['real']
        require(r['x']==s['x'] and r['y'][:24]==s['y'][:24])
        diff=np.count_nonzero(np.asarray(r['y'])[24:]!=s['y'][24:],axis=1)
        require(np.isin(diff,[0,3]).all())
        cap=ceiling(a,b)
        hits={m:int(t['arms'][m]['score']['hits']+u['arms'][m]['score']['hits'])for m in ARMS}
        require(all(hits[q]<=cap for q in ('start','repeat','truncate','neutral','frozen')))
        paired.append(dict(g=g,changed_orders=int((diff>0).sum()),max_common_hits=cap,
                           actual_hits=hits,distinct_bits=int(np.count_nonzero(a!=b))))
    require(len(paired)==8)
    return dict(max_common_q=sum(p['max_common_hits']for p in paired)/(16*5888),pairs=paired)


def audit(root,focused=False):
    stage='focused' if focused else 'late'
    offset=3000 if focused else 2000
    records=json.loads(gzip.decompress((root/(stage+'.json.gz')).read_bytes()))
    require([(v['g']-offset,v['k'])for v in records]==CASES)
    figures=defaultdict(list)
    meters=defaultdict(Counter)
    examples=[]
    pairs=defaultdict(list)
    events=Counter()
    cases=[]
    for p in records:
        g,k=p['g'],p['k']
        s,pol=world(g,k)
        logs=histories(p,s,pol,focused)
        tests,target,_=targets(g,s,pol)
        controls=p['arms']
        require(set(controls)==set(ARMS))
        start=controls['start']
        old=start['body']['s']
        full=logs['real']['x']
        actual=clean(s,full)^pol
        guess=clean(old,full)^start['score']['head']
        mist=np.flatnonzero(np.any(guess!=actual,axis=1))
        first=int(mist[0])if len(mist)else -1
        require(p['first']==first and p['late']==(first>=24),'late stratum')
        if k in ('Neighbor','Header'):
            pairs[g].append((p,target))
        events[k+'_late']+=int(first>=24)
        events[k+'_clean']+=int(first<0)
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
        if k in ('Header','Neighbor'):
            for name,v in q.items():
                figures['structural '+name].append(v)
                if first>=24:
                    figures['structural_late '+name].append(v)
            if first>=24:
                for name in ('fresh','rival','neutral','frozen'):
                    outcome='win' if q['reopen']>q[name] else 'tie' if q['reopen']==q[name] else 'loss'
                    events['late_vs_'+name+'_'+outcome]+=1
        events['sign_changes']+=int(start['score']['head']!=controls['frozen']['score']['head'])
        obs=logs['real']['y']
        edited=obs[:24]+(1-np.asarray(obs[24:])).tolist()
        alt=p['mutation']
        meters['mutation'].update(decision(alt,'mutation',full,edited,old))
        meters['mutation']['misses']+=int(not eligible(alt['charge']))
        meters['mutation']['cpu']+=alt['charge']['cpu']
        _,sample,raw=inspect(alt['body'],full,tests)
        other,los=fit(sample,edited)
        changed=controls['reopen']
        reference=changed['score']
        correct=raw^other
        given=np.unpackbits(np.frombuffer(bytes.fromhex(reference['features']),dtype='u1'))
        events['changed_offer']+=int(alt['work']['offer']!=changed['work']['offer'])
        events['changed_body']+=int(alt['body']['sha']!=reference['artifact'])
        events['changed_raw']+=int(np.any(raw!=given))
        events['changed_display']+=int(np.any(correct!=(given^reference['head'])))
        examples.append([g,k,first,other,los,alt['body']['sha'],int((correct==target).sum()),q])

    return dict(events=events,work=meters,mean={k:math.fsum(v)/len(v)for k,v in figures.items()},
                bounds=twins(pairs),provenance=sha(cases),units=examples)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--focused',action='store_true')
    opts=p.parse_args()
    print(json.dumps(audit(opts.root,opts.focused),sort_keys=True,indent=2))
