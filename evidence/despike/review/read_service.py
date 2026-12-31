"""Reconstruct repeated deliveries from the original Cover transcripts."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import json
import math

import numpy as np

if __package__:
    from .read import targets
    from .read_machine import inspect
    from .read_tape import verify
    from .read_world import HERE,KINDS,archive,binary,clean,display,eligible,fit,require,sha
else:
    from read import targets
    from read_machine import inspect
    from read_tape import verify
    from read_world import HERE,KINDS,archive,binary,clean,display,eligible,fit,require,sha


MODES=('fresh','fast','cache','narrow','increment','final')
STEPS=(16,20,24,32)
ZERO=dict(kib=0,cpu=0.,wall=0.)


def account(fees):
    for a in fees:
        if a!=ZERO:
            eligible(a)
    return dict(kib=max(a['kib'] for a in fees),
                cpu=sum(a['cpu'] for a in fees),wall=sum(a['wall'] for a in fees))


def receipt(row,x,y,tests,target,purchase,roll=None):
    """Check the actual artifact and score with an independently fitted head."""
    body=row['body']
    score=row['score']
    require(body['sha']==sha(body['raw'].encode()),'artifact hash')
    _,paid,raw=inspect(body,x,tests)
    pol,err=fit(paid,y)
    require(set(score)=={'artifact','prefix','fee','execution','head','ok','features',
                         'hits','q','strata'},'score fields')
    require(sha([x,y])==score['prefix'] and body['sha']==score['artifact'],'grade keys')
    require(pol==score['head'] and type(score['head'])is int,'head')
    require(score['features']==raw.astype('u1').tobytes().hex(),'scored ticks')
    hit=(display(raw,pol)==target).reshape(2,-1).sum(1).tolist()
    require(sum(hit)==score['hits'] and hit==score['strata'],'strata')
    fee=account([row['charge'],score['fee']])
    eligible(score['execution'])
    valid=eligible(fee) and purchase
    if roll is not None:
        roll.extend([row['charge'],score['fee']])
        total=account(roll)
        actual=row['cumulative']
        require(eligible(total)==eligible(actual) and
                all(math.isclose(total[k],actual[k],rel_tol=0,abs_tol=1.e-12)for k in total),'total')
        valid=valid and total['cpu']<=20 and total['kib']<=524288
    q=sum(hit)/4096 if valid else 0.
    require(valid is score['ok'] and q==score['q'],'eligibility')
    return err,fee


def offer(w,count,errors,small=False):
    # A conditional check of a recorded proposal and its public dimensions.
    require(w['error']==min(errors) and w['complete'] is False,'offered fit')
    require(w['control_ticks']==32*4*count and w['verification_ticks']==w['survivors']*4*count)
    require(0<=w['selected']<w['survivors'] and len(bytes.fromhex(w['bank']))==32)
    require(w['stop']==(not w['searches']))
    effort=Counter(beam_calls=1,control_ticks=w['control_ticks'],
        verification_ticks=w['verification_ticks'],synthetic_ticks=w['synthetic_ticks'])
    for s in w['searches']:
        g=s['branches']
        require(g in (3,5) and s['observations']==4*(count-2))
        require(s['group_count']==math.comb(32,15//g))
        request={3:[24,56,64],5:[80,224,384,640,64]} if small else {
            3:[128,256,384],5:[512,2048,3072,4096,384]}
        require(s['capacity']==request[g] and len(s['sizes'])==g)
        require(all(0<q<=u for q,u in zip(s['sizes'],s['capacity'])))
        require(s['partial_nodes']==1+sum(s['sizes'][:-2]))
        require(s['partial_trials']==s['group_count']*s['partial_nodes'])
        require(s['final_nodes']==s['sizes'][-2] and
                s['final_trials']==s['group_count']*(s['final_nodes']-s['node_cut']))
        for step in ('partial','final'):
            trials=s[step+'_trials']
            overlap=s[step+'_conflicts']
            require(0<=overlap<=trials)
            effort['trials']+=trials
            effort['overlap']+=overlap
    return effort


def transition(mode,x,y,previous,row):
    old=previous or {}
    n=len(x)
    w=row['work']
    model=row['body']['s']
    incremental=mode=='increment'
    uses_cache=mode in ('increment','narrow','cache')
    expected=dict(old=sha(binary(old)if old else b''),input=sha([x,y]),seen=n,action='initial')
    work=Counter()
    if old:
        require(uses_cache,'unexpected state')
        # Recompute from the full prefix, then verify the suffix-only identity.
        prev=old['s']
        raw=clean(prev,x)
        count=fit(raw,y)[1]
        k=old.get('n',0)
        if k:
            require(fit(raw[:k],y[:k])[1]==old['err'],'stored calibration')
            extra=fit(raw[k:],y[k:])[1]
            require((np.array(extra)+old['err']).tolist()==count,'update')
        use=100*min(count)<=15*(4*n)
        expected.update(action='reuse' if use else 'refresh',old_errors=count,checked=n-k)
        work['checked']+=n-k
        if use:
            require(prev==model,'reused identity')
    err=fit(clean(model,x),y)[1]
    if expected['action']!='reuse':
        expected.update(beam=w['beam'])
        work.update(offer(w['beam'],n,err,mode in ('narrow','fast')))
        if incremental:
            work['recount']+=n
            expected['recount']=n
    latest=dict(s=model)if uses_cache else {}
    if incremental:
        latest.update(n=n,err=err)
    payload=binary(latest)if latest else b''
    expected.update(new=sha(payload),bytes=len(payload))
    require(w==expected,'state or decision')
    work[expected['action']]+=1
    work['state_bytes']+=len(payload)
    work['head_rows']+=n
    return latest,work


def average(values):
    return math.fsum(values)/len(values)


def audit(root):
    tapes=archive(root,'buy-cover')
    staged=archive(root,'service')
    full=archive(root,'alt-cover')
    receipts=[]
    costs=defaultdict(Counter)
    data=defaultdict(list)
    sizes=Counter()
    max_fee=Counter()
    for t,p,baseline in zip(tapes,staged,full,strict=True):
        s,pol=verify(t,'cover')
        tests,target,_=targets(t['g'],s,pol)
        require(p['sha']==t['sha']==baseline['sha'] and p['buy']==t['cost'],'tape')
        require(set(p['arms'])==set(MODES))
        for mode in MODES:
            app=p['arms'][mode]
            deadlines=(32,) if mode=='final'else STEPS
            require(set(app)==set(map(str,deadlines)))
            state={}
            charges=[]
            for n in deadlines:
                x,y=t['x'][:n],t['y'][:n]
                r=app[str(n)]
                require(set(r)=={'body','charge','score','cumulative','work'})
                state,bill=transition(mode,x,y,state,r)
                errors,fee=receipt(r,x,y,tests,target,t['ok'],charges)
                w=r['work']
                sc=r['score']
                c=r['cumulative']
                bill['requests']+=1
                bill['misses']+=int(not sc['ok'])
                bill['sign_ties']+=int(errors[0]==errors[1])
                costs[mode].update(bill)
                sizes[mode]=max(sizes[mode],w['bytes'])
                max_fee[mode]=max(max_fee[mode],fee['cpu'])
                if 'beam' in w:
                    peer='fast' if mode in ('fast','narrow') else 'fresh'
                    ref=p['arms'][peer][str(n)]
                    require(r['body']==ref['body'] and w['beam']==ref['work']['beam'],'conditional replay')
                if mode=='fresh' and n in (16,32):
                    v=baseline['arms']['rival'+('-cold' if n==32 else '')]
                    require(v['prefix']==w['input'] and v['sha']==r['body']['sha'],'endpoint release')
                if mode=='increment':
                    other=p['arms']['cache'][str(n)]
                    require(r['body']==other['body'] and sc['head']==other['score']['head'],'incremental')
                data[mode,t['k'],n].append((sc['q'],fee['cpu'],c['cpu'],t['cost']['cpu']+c['cpu']))
                receipts.append([t['g'],t['k'],n,mode,r['body']['sha'],sha(w),
                                 errors,sc['head'],sc['hits'],sc['ok'],fee,c])
    summary={}
    for m in MODES:
        stats=costs[m]
        stats.update(max_state=sizes[m],max_request_cpu=max_fee[m])
        t=[q for k in KINDS for q in data[m,k,32]]
        stats['total_cpu']=math.fsum(q[2] for q in t)
        stats['including_purchase']=math.fsum(q[3] for q in t)
        summary[m]=dict(stats)
    by_class={}
    for (m,k,n),values in data.items():
        require(len(values)==8)
        by_class[f'{m} {k} {n}']=[average(x)for x in zip(*values)]
    versus={}
    for m,peer in [('fast','fresh'),('cache','fresh'),('narrow','fast'),
                   ('narrow','fresh'),('increment','fresh'),('increment','cache')]:
        a,b=summary[m],summary[peer]
        ratios=[1-a[z]/b[z]for z in ('total_cpu','including_purchase')]
        pairs=[(k,n,by_class[f'{m} {k} {n}'],by_class[f'{peer} {k} {n}'])
               for k in KINDS for n in STEPS]
        loss=max(y[0]-x[0]for _,_,x,y in pairs)
        saving=min(1-x[3]/y[3]for _,_,x,y in pairs)
        versus[m+' '+peer]=dict(save=ratios[0],with_purchase=ratios[1],max_loss=loss,
                    min_save=saving,below_price_target=[[k,n]for k,n,x,y in pairs if x[3]>.8*y[3]])
    return dict(summary=summary,means=by_class,versus=versus,digest=sha(receipts))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(audit(p.parse_args().root),sort_keys=True,indent=2))
