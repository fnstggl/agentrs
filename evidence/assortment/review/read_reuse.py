"""Readback of the stripped routing instruction on the 40 recipient installations."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
import numpy as np

if __package__:
    from . import replay_service as svc, read_distribution as rd
else:
    import replay_service as svc, read_distribution as rd

check=rd.check
digest=rd.digest
KINDS=svc.KINDS
ARMS=('absent','deleted','intact','restore','wrong','misleading')
HOLD=(0,1,2)
TOP=(0,2,2)


def fourth(hist):
    ids=np.argsort(-np.asarray(hist),kind='stable')
    best,second=map(int,ids[:2])
    if hist[second]==0:
        return [255-(1<<best)]*2+[255],best
    last=255-(1<<best)
    return [last-(1<<second)]*2+[last],second


def confirm_tape(t,d):
    check(d['installation']==d['g']+1000 and all(d[field]==v for field,v in t.items()),'receipt')
    spec,c=svc.device(d['installation'],t['k'])
    x=[[1]*3,[2]*3,[255]*3]
    top=svc.tally(spec,x)[2]
    test,v=fourth(top)
    x.append(test)
    plain=svc.tally(spec,x)
    check((plain[3,v]==0)==bool(spec[0]),'law separation')
    y=np.roll(plain,c,axis=1).tolist()
    check((t['x'],t['y'])==(x,y) and digest([x,y])==t['sha'],'offers')
    check(t['seals']==[digest([x[:i],y[:i],w]) for i,w in enumerate(x)],'prior commitment')
    check((t['moves'],t['fields'],t['replies'],t['resets'])==(20,96,32,4),'prices')
    check(len(t['bills'])==4,'price coverage')
    for fee in t['bills']:svc.meter(fee)
    fresh=svc.menus([712350,d['installation']],128)
    return fresh,np.roll(svc.tally(spec,fresh),c,axis=1)


def strip(item):
    spec=item['spec']
    raw=svc.represent(spec)
    check(item['raw'].encode()==raw and item['sha']==digest(raw) and item['bytes']==len(raw),
          'donor code')
    vm=json.loads(raw)
    nodes=vm['nodes']
    slots=[node[1] for node in nodes if node[0]=='read']
    check(slots==list(range(len(vm['initial']))),'state identifiers')
    reads=[nodes[node[2]][1] for node in nodes if node[0]=='select' and nodes[node[2]][0]=='read']
    check(reads==slots and len(reads) in (0,6),'selector inputs')
    return HOLD if slots else TOP


def sender(t,b,grade):
    check((t['g'],t['k'],t['sha'])==(b['g'],b['k'],b['sha'])==
          (grade['g'],grade['k'],grade['sha']),'donor installation')
    check(t['sha']==digest([t['x'],t['y']]) and
          (t['moves'],t['replies'],t['fields'],t['resets'],t['extra_moves'])==(160,256,768,32,0)
          and t['ok']==svc.ok(t['cost']),'donor purchase')
    dev,c=svc.device(t['g'],t['k'])
    check(t['y']==np.roll(svc.tally(dev,t['x']),c,axis=1).tolist() and
          t['seals']==[digest([t['x'][:j],t['y'][:j],u]) for j,u in enumerate(t['x'])],
          'donor responses')
    lock=b['arms']['learned']
    wire=strip(lock)
    check(lock['prefix']==digest([t['x'][:16],t['y'][:16]]),'donor horizon')
    fresh=svc.menus([712350,t['g']],128)
    gold=np.roll(svc.tally(dev,fresh),c,axis=1)
    raw=lock['raw'].encode()
    computed=svc.score(t,16,lock['spec'],(fresh,gold),raw,{})
    result=grade['arms']['learned']['16']
    eligible=t['ok'] and svc.ok(svc.price([lock['cost'],result['fee']]))
    check(all(computed[k]==result[k] for k in computed)
          and result['q']==(sum(computed['strata'])/1536 if eligible else 0.)
          and result['ok']==eligible,'donor grade')
    return wire,lock['sha'],lock['cost']


def offers(public):
    # Draw only from the unrotated full tally, preserving its multiplicities.
    c=public[0].index(6)
    first=[j for j in range(8) for _ in range(public[2][(c+j)%8])]
    common=first[0]==first[-1]
    rng=np.random.default_rng(772131)
    options=[]
    for i in range(128):
        profile=[]
        for j in (first[:1] if common else first):
            rest=[u for u in range(8) if u!=j]
            profile.append([j]+[rest[k] for k in rng.permutation(7)])
        if common:
            profile*=6
            if i==0 and c<2 and first[0]==0:
                profile=[list(range(8)) for _ in range(6)]
        for mode in (0,1):
            options.append([mode,profile])
    return options


def simulate(specs,x):
    # Look up natural picks by ranking position, then apply retention as a
    # separate membership operation on the immediately preceding choice.
    priority=np.array([s[1] for s in specs],dtype='u1').argsort(2).astype('u1')
    hold=np.array([s[0] for s in specs],bool)
    last=None
    for mask in np.asarray(x,dtype=int).T:
        offered=(mask[:,None]>>np.arange(8))&1
        natural=np.where(offered[None,:,None,:],priority[:,None],9).argmin(3)
        if last is None:
            last=natural
        else:
            keep=((mask[None,:,None]>>last)&1).astype(bool)
            last=np.where(hold[:,None,None]&keep,last,natural)
    return (last[:,:,:,None]==np.arange(8)).sum(2)


def costs(forecasts):
    # Absolute deviations from sorted prefix sums, independently per bin.
    flat=forecasts.reshape(len(forecasts),-1)
    index=flat.argsort(axis=0)
    order=np.take_along_axis(flat,index,axis=0)
    prefix=order.cumsum(0)
    j=np.arange(len(flat))[:,None]
    left=(j+1)*order-prefix
    right=prefix[-1:]-prefix-(len(flat)-j-1)*order
    sums=np.empty_like(flat)
    np.put_along_axis(sums,index,left+right,axis=0)
    return sums.sum(1)


def choose(ids,proxy,packet):
    keep=ids
    conflict=False
    if packet is not None:
        check(packet in (HOLD,TOP),'message')
        same=ids[(ids%2)==int(packet==HOLD)]
        if len(same):
            keep=same
        else:
            conflict=True
    values=costs(proxy[keep])
    return dict(index=int(keep[values.argmin()]),eligible=keep.tolist(),costs=values.tolist(),
                wire=list(packet) if packet is not None else None),conflict


def record(charges,tag,c):
    svc.meter(c)
    charges[tag]+=c['cpu']
    charges['peak_kib']=max(charges['peak_kib'],c['kib'])


def evaluate(t,d,sources,stats,fees,scenario):
    goal=confirm_tape(t,d)
    g,k=t['g'],t['k']
    packets=[]
    for role,law in (('donor',k),('other','Static' if k=='Sticky' else 'Sticky')):
        packet,sha,price=sources[g,law]
        meta=d[role]
        check(meta['wire']==list(packet) and meta['artifact']==sha and meta['discovery']==price,
              'origin')
        record(fees,role+'_strip',meta['strip'])
        packets.append(packet)
    wire,conflict=packets
    check(d['wire_bytes']==len(rd.canonical(wire))==7,'canonical length')
    wires=(None,None,wire,wire,TOP if wire==HOLD else HOLD,conflict)
    stats['misleading_same']+=int(wire==conflict)
    stats['correct_wire']+=int((wire==HOLD)==(k=='Sticky'))
    stats['same_shift']+=int(svc.device(g,k)[1]==svc.device(g+1000,k)[1])
    if k in ('Static','Sticky'):
        stats['same_shift_dynamic']+=int(svc.device(g,k)[1]==svc.device(g+1000,k)[1])
    for bill in t['bills']: record(fees,'purchase',bill)
    stats.update(recipient_orders=4,moves=20,settings=96,bins=32,primary_messages=1,primary_wire_bytes=7)
    check(set(d['steps'])=={'3','4'},'caps')
    cache={}
    score=np.empty((2,len(ARMS)))
    for j,n in enumerate((3,4)):
        r=d['steps'][str(n)]
        record(fees,'shared',r['shared'])
        x,y=t['x'][:n],t['y'][:n]
        specs=offers(y)
        true=np.roll(y,-y[0].index(6),axis=1)
        paid=simulate(specs,x)
        loss=(np.abs(paid-true)).sum((1,2))
        ids=np.flatnonzero(loss==loss.min())
        check(r['candidates']==dict(offers=digest(specs),choices=ids.tolist(),loss=loss.tolist()),
              'paid losses')
        stats['positive_min_'+str(n)]+=int(loss.min()>0)
        if loss.min()>0:
            stats[f'nonzero_minimum_{n}_{g}_{k}']=int(loss.min())
        stats['both_laws_'+str(n)]+=int(len(set(ids%2))==2)
        stats['wrong_optimum_'+str(n)]+=int((k=='Sticky') not in set(ids%2))
        proxy=simulate(specs,scenario)
        previous={}
        row=r['arms']
        check(set(row)==set(ARMS),'coverage')
        for u,(arm,message) in enumerate(zip(ARMS,wires,strict=True)):
            cell=row[arm]
            if message not in previous:
                previous[message]=choose(ids,proxy,message)
            work,ignored=previous[message]
            spec=specs[work['index']]
            check(cell['spec']==spec and cell['work']==work,'medoid')
            stats[arm+'_ignored_'+str(n)]+=int(ignored)
            stats['medoid_ties']+=int(work['costs'].count(min(work['costs']))>1)
            stats['selected_mode_differs_from_device']+=int(spec[0]!=(k=='Sticky'))
            raw=svc.represent(spec)
            grade=cell['result']
            calculated=svc.score(t,n,spec,goal,raw,cache)
            record(fees,'fit_including_shared',cell['cost'])
            record(fees,'head',grade['fee'])
            record(fees,'execute',grade['execution'])
            check(all(cell['cost'][key]>=r['shared'][key] for key in cell['cost']),'shared charge')
            eligible=svc.ok(svc.price(t['bills'][:n])) and svc.ok(svc.price([cell['cost'],grade['fee']]))
            q=sum(calculated['strata'])/1536 if eligible else 0.
            check(all(grade[k]==v for k,v in calculated.items()) and grade['q']==q and
                  grade['ok']==eligible,'outcome')
            score[j,u]=q
            stats.update(outcomes=1,misses=int(not eligible))
            if arm in ('restore','deleted'):
                origin=row['absent' if arm=='deleted' else 'intact']
                check(cell['work']==origin['work'] and
                      all(grade[k]==origin['result'][k] for k in calculated),'restored')
        stats['intact_changed_'+str(n)]+=int(row['intact']['spec']!=row['absent']['spec'])
        stats['misleading_wrong_'+str(n)]+=int(row['misleading']['spec']==row['wrong']['spec'])
    stats['distinct_recipient_programs']+=len(cache)
    return score


def summarize(scores):
    report={}
    for law in (*KINDS,'structural','all'):
        ids=[KINDS.index(law)] if law in KINDS else ([3,4] if law=='structural' else range(5))
        for j,n in enumerate((3,4)):
            # One paired mean per group across the included conditions.
            group=scores[:,:,j,:][:,ids].mean(1)
            cell={}
            for arm in ('absent','intact','wrong','misleading'):
                q=group[:,ARMS.index(arm)]
                delta=q-group[:,0]
                cell[arm]=dict(q=float(q.mean()),gain=float(delta.mean()),
                               harms=int((delta<-.02).sum()),worst=float(delta.min()))
            report[law+'_'+str(n)]=cell
    return report


def run(path):
    base,donors,previous,tapes,items=(rd.read(path/(stage+'.json.gz')) for stage in
        ('buy-rival','joint-rival','grade-joint-rival','buy-reuse','reuse'))
    cases=[(g,k) for g in range(svc.FIRST,svc.FIRST+8) for k in KINDS]
    for source in (base,donors,previous,tapes,items):
        check([(v['g'],v['k']) for v in source]==cases,'census')
    stats=Counter()
    cost=Counter()
    registry={}
    for t,d,a in zip(base,donors,previous,strict=True):
        registry[t['g'],t['k']]=sender(t,d,a)
        record(cost,'donor_purchases',t['cost'])
        record(cost,'donor_fit',registry[t['g'],t['k']][2])
        record(cost,'donor_head',a['arms']['learned']['16']['fee'])
    scenario=svc.menus(773182,48)
    matrix=np.stack([evaluate(t,d,registry,stats,cost,scenario)
                     for t,d in zip(tapes,items,strict=True)]).reshape(8,5,2,6)
    return dict(counts=stats,pricing=cost,paired=summarize(matrix),score_digest=digest(matrix))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('assortment'))
    args=p.parse_args()
    start=time.process_time()
    print(json.dumps(run(args.root),sort_keys=True,separators=(',',':')))
    print('CPU seconds',time.process_time()-start,file=sys.stderr)
