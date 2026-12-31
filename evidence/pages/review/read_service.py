"""Reconstruct repeated deliveries from the original adaptive transcripts."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import json
import math

import numpy as np

if __package__:
    from .read_machine import inspect
    from .read_world import (HERE,KINDS,OPEN,archive,binary,clean,eligible,fit,perturb,
                             require,sha,targets,world)
else:
    from read_machine import inspect
    from read_world import (HERE,KINDS,OPEN,archive,binary,clean,eligible,fit,perturb,
                            require,sha,targets,world)


def verify(t):
    x,y=t['x'],t['y']
    require(x[:2]==OPEN and len(x)==len(y)==len(t['events'])==32)
    for a,high in ((x,224),(y,2)):
        require(all(len(row)==6 and all(type(j)is int and 0<=j<high for j in row)for row in a))
    s,h=world(t['g'],t['k'])
    require(y==(clean(s,x)^h^perturb(t['g'])).tolist() and t['sha']==sha([x,y]),'acquisition')
    seals=[sha([x[:j],y[:j],w]) for j,w in enumerate(x)]
    require(t['seals']==seals)
    for j,e in enumerate(t['events']):
        require(j==e['n'] and seals[j]==e['before'] and len(e['forecast'])==6)
    fields=('resets','styles','heights','placements','reads','moves','replies','extra_moves')
    require([t[a]for a in fields]==[32,192,192,192,32,640,192,0])
    require(eligible(t['cost'])is t['ok'])
    return s,h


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
    require(score['features']==np.packbits(raw).tobytes().hex(),'scored ticks')
    hit=((raw^pol)==target).reshape(2,-1).sum(1).tolist()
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
    q=sum(hit)/5888 if valid else 0.
    require(valid is score['ok'] and q==score['q'],'eligibility')
    return err,fee


def offer(w,count,small=False):
    # Check only billed work and supplied dimensions. No search or ranking replay.
    require(len(bytes.fromhex(w['bank']))==32 and w['members']>=28)
    require(w['ticks']==6*count*w['members'] and w['simple_ticks']==28*6*count)
    require(w['stop']==(not w['search']))
    effort=Counter(beam_calls=1,printed_ticks=w['ticks']+w['simple_ticks'],
                   exchange_trials=w['exchange_trials'],synthetic_ticks=w['synthetic_ticks'])
    for s in w['search']:
        width,limit=(4096,64) if small else (49152,256)
        require(s['limit']==limit and s['width']==width)
        require(s['checked']==s['retained']*6*count and s['retained']<=s['complete_walks'])
        require(s['branches']-s['full']-s['dropped']==s['beam_parents']-s['runs']+s['complete_walks'])
        for key in ('branches','dropped','full','checked','local_assignments','factor_lookups'):
            effort[key]+=s[key]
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
        use=100*min(count)<=15*(6*n)
        expected.update(action='reuse' if use else 'refresh',old_errors=count,checked=n-k)
        work['checked']+=n-k
        if use:
            require(prev==model,'reused identity')
    err=fit(clean(model,x),y)[1]
    if expected['action']!='reuse':
        expected.update(beam=w['beam'])
        work.update(offer(w['beam'],n,mode in ('narrow','fast')))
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
    tapes=archive(root,'buy-rival')
    staged=archive(root,'service')
    full=archive(root,'alt-rival')
    receipts=[]
    costs=defaultdict(Counter)
    data=defaultdict(list)
    sizes=Counter()
    max_fee=Counter()
    max_total=Counter()
    max_rss=Counter()
    for t,p,baseline in zip(tapes,staged,full,strict=True):
        s,pol=verify(t)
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
                bill['perfect']+=int(sc['hits']==5888)
                costs[mode].update(bill)
                sizes[mode]=max(sizes[mode],w['bytes'])
                max_fee[mode]=max(max_fee[mode],fee['cpu'])
                max_total[mode]=max(max_total[mode],c['cpu'])
                max_rss[mode]=max(max_rss[mode],c['kib'])
                if 'beam' in w:
                    peer='fast' if mode in ('fast','narrow') else 'fresh'
                    ref=p['arms'][peer][str(n)]
                    require(r['body']==ref['body'] and w['beam']==ref['work']['beam'],'conditional replay')
                if mode=='fresh' and n in (16,32):
                    v=baseline['arms']['rival'+('-cold' if n==32 else '')]
                    require(v['prefix']==w['input'] and v['sha']==r['body']['sha'],'endpoint release')
                if mode=='final':
                    ref=p['arms']['fresh']['32']
                    require(r['body']==ref['body'] and sc['head']==ref['score']['head'],'final')
                if mode=='increment':
                    other=p['arms']['cache'][str(n)]
                    require(r['body']==other['body'] and sc['head']==other['score']['head'],'incremental')
                data[mode,t['k'],n].append((sc['q'],fee['cpu'],c['cpu'],t['cost']['cpu']+c['cpu']))
                receipts.append([t['g'],t['k'],n,mode,r['body']['sha'],sha(w),
                                 errors,sc['head'],sc['hits'],sc['ok'],fee,c])
    summary={}
    for m in MODES:
        stats=costs[m]
        stats.update(max_state=sizes[m],max_request_cpu=max_fee[m],
                     max_cpu=max_total[m],max_kib=max_rss[m])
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
    # Strong non-cache alternative among the two fresh methods by mean Q,
    # breaking quality ties by lower cumulative CPU including common purchase.
    against={}
    for m in ('cache','narrow','increment'):
        cells=[]
        for k in KINDS:
            for n in STEPS:
                nominal=by_class[f'{m} {k} {n}']
                peers=[(p,by_class[f'{p} {k} {n}'])for p in ('fresh','fast')]
                name,ref=max(peers,key=lambda t:(t[1][0],-t[1][3]))
                loss=ref[0]-nominal[0]
                saved=1-nominal[3]/ref[3]
                cells.append([k,n,name,loss,saved])
        against[m]=dict(max_loss=max(v[3]for v in cells),
                       min_saved=min(v[4]for v in cells),
                       harm=[[k,n]for k,n,_,delta,_ in cells if delta>.02],
                       price=[[k,n]for k,n,_,_,cut in cells if cut<.2])
    return dict(summary=summary,means=by_class,versus=versus,
                stronger_fresh=against,digest=sha(receipts))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    print(json.dumps(audit(p.parse_args().root),sort_keys=True,indent=2))
