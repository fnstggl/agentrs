"""Recipient and fragment readback on the specified synthetic transfer range only."""
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

if __package__:
    from . import read_practice as rp, read_mixture as rm
else:
    import read_practice as rp, read_mixture as rm

check=rp.check
digest=rp.digest
CASES=list(product(range(964200,964208),rp.KINDS))
EMPTY=bytes([255]*3)
WRITES=[bytes(row) for row in rp.ARCS[3].tolist()]


def hardware(group,law):
    check((group,law) in CASES,'recipient')
    fresh=np.random.default_rng(group)
    table=np.zeros(14,int)
    table[1]=2
    labels=2+(np.arange(12)+5)%12
    table[labels]=np.array([-2,-1,1,2])[fresh.integers(4,size=12)]
    stripe=int(fresh.integers(1,14))
    if stripe!=1:
        stripe=int(labels[stripe-2])
    # Recipient orientation is reversed using the donor's public draw law.
    donor=np.random.default_rng(group-1000)
    donor.integers(4,size=12)
    donor.integers(1,14)
    h=2*int(donor.integers(2))-1
    return table,stripe,{'Keep':-1,'Flip':1}.get(law,h)


def observations(group,law,x,thresholds):
    table,stripe,sign=hardware(group,law)
    state=np.zeros((3,len(x)),int)
    out=np.zeros_like(x)
    z=np.zeros_like(x)
    for j in range(x.shape[1]):
        k=x[:,j]//2
        d=2*(x[:,j]%2)-1
        if law in ('Hold','Undo'):
            score=np.array([2,1,1])@state
        elif law=='Stripe':
            score=5-10*(k==stripe)
        else:
            score=5
        z[:,j]=sign*d*score
        yes=thresholds[:,j]<(.5+z[:,j]/20)
        out[:,j]=2*yes-1
        pushed=np.vstack((d*table[k],state[:2]))
        no=np.vstack((state[1:],np.zeros(len(x),int))) if law=='Undo' else state
        state=np.where(yes[None,:],pushed,no)
    return out,z


def receipt(t):
    g,k=t['g'],t['k']
    check((g,k) in CASES,'membership')
    r=np.random.default_rng(130002)
    x=np.zeros((16,12),int)
    x[0]=1
    for i in range(2,16):
        x[i]=2*(r.permutation(13)[:12]+1)+r.integers(2,size=12)
    noise=np.random.default_rng(g+100000).random(x.shape)
    y,_=observations(g,k,x,noise)
    orders,replies=x.tolist(),y.tolist()
    seals=[digest([orders[:i],replies[:i],w]) for i,w in enumerate(orders)]
    check(t['x']==orders and t['y']==replies and t['seals']==seals and
          t['sha']==digest([orders,replies]),'buyer')
    check((t['moves'],t['fields'],t['replies'])==(224,384,192),'cost')
    check(t['ok']==eligible(t['cost']),'buyer cap')
    return x,y


def goals(g,k):
    check((g,k) in CASES,'group')
    rng=np.random.default_rng(g+200000)
    x=rng.integers(28,size=(256,24))
    return (x,*observations(g,k,x,rng.random(x.shape)))


def parse(raw):
    item=json.loads(raw)
    check(json.dumps(item,sort_keys=True,separators=(',',':'))==raw,'raw')
    return item


def execute(raw,x,y):
    # Only operate on canonical programs of the two release forms.
    vm=parse(raw)
    nodes=[(n[0],*n[1:]) for n in vm['nodes']]
    state=list(vm['initial'])
    tokens=np.empty((len(x),x.shape[1]*2),int)
    tokens[:,::2]=x
    tokens[:,1::2]=28+(y==1)
    results=np.empty_like(x)
    for t,v in enumerate(tokens.T):
        future=state.copy()
        a=[]
        for op,*p in nodes:
            if op=='constant': q=p[0]
            elif op=='input': q=v
            elif op=='read': q=state[p[0]]
            elif op=='write':
                future[p[0]]=a[p[1]]
                q=None
            elif op=='combine': q=a[p[0]]+a[p[1]]
            elif op=='select': q=np.where(a[p[0]],a[p[1]],a[p[2]])
            elif op=='compare': q=a[p[0]]==a[p[1]]
            elif op=='gather': q=np.asarray(p[1])[a[p[0]]]
            elif op=='affine': q=a[p[0]]*p[1]+p[2]
            else: raise ValueError('unsupported opcode')
            a.append(q)
        state=future
        if not t%2:
            results[:,t//2]=a[vm['out']]
    check(abs(results).max()<=8,'forecast support')
    return results


def direct(spec,x,y):
    j,g,w,weights=spec
    d=(x%2)*2-1
    if j>=0:
        return d*np.where((x//2==j)&(j!=0),-5,5)
    s=np.zeros((3,len(x)),int)
    out=np.zeros_like(x)
    gains=np.array(g)
    for t in range(x.shape[1]):
        out[:,t]=d[:,t]*(weights@s)
        fields=np.vstack((np.zeros(len(x),int),gains[x[:,t]//2]*d[:,t],s))
        s=np.where(y[:,t]>0,fields[w[1]],fields[w[0]])
    return out


def assess(lock,prefix,goal):
    raw=lock['raw']
    x,y=prefix
    X,Y,Z=goal
    train=execute(raw,x,y)
    check(np.array_equal(train,direct(lock['spec'],x,y)),'prefix implementation')
    odds=(train*y).ravel()
    pos=math.prod((10+odds).tolist())
    neg=math.prod((10-odds).tolist())
    h=-1 if neg>pos else 1
    forecasts=execute(raw,X,Y)
    check(np.array_equal(forecasts,direct(lock['spec'],X,Y)),'goal implementation')
    displayed=h*forecasts
    errors=abs(Z-displayed)
    minima=0
    for z in np.unique(forecasts):
        target=Z[forecasts==z]
        minima+=min(int(abs(target-j).sum()) for j in range(-8,9))
    return dict(ae=int(errors.sum()),tail=int(errors[:,-6:].sum()),hits=int((errors==0).sum()),
                exact=int((errors.sum(axis=1)==0).sum()),floor=min(int(errors.sum()),int(abs(Z+displayed).sum())),
                relaxed=minima,feature=digest(forecasts.astype('i1')),prediction=digest(displayed.astype('i1')),
                error=errors.astype('u1').tobytes().hex(),head=h,prefix=digest([x.tolist(),y.tolist()]),
                artifact=digest(raw.encode()))


def eligible(*clocks):
    return max(c['kib'] for c in clocks)<=524288 and sum(c['cpu'] for c in clocks)<=5


def extract(arm):
    spec=arm['spec']
    check(all(arm[k]==v for k,v in rp.program(spec).items()),'sender provenance')
    if spec[0]!=-1:
        return EMPTY
    v=bytes(spec[2][0])
    check(v in WRITES,'donor')
    return v


def menu(lib,x,y):
    # Current recipient tape alone. Confirm scores independently as ratios.
    raw,vals,extra,_=rm.estimate(lib,3,[x],[y])
    a,w=raw[0],vals[0]
    ctrl,baseline,prod=rp.control(x,y)
    scores=extra[0,:,0]*10
    odds=[rm.rational(item,design,y) for item,design in zip(a,rp.directions(x,y))]
    check(max(abs(math.log(float(v))-u) for v,u in zip(odds,scores))<1e-10,'fresh evidence')
    bypass=prod>max(odds)*10**x.size
    check(bypass==(baseline>scores.max()/x.size),'admission')
    return a,w,ctrl,bypass,scores,odds


def decide(bank,wire):
    check(type(wire) is bytes and (wire==EMPTY or wire in WRITES),'wire')
    rows,w,ctrl,bypass,scores,odds=bank
    weighted=[q*(17 if token==wire else 1) for q,token in zip(odds,WRITES)]
    rank=scores.copy()
    if wire!=EMPTY:
        rank[WRITES.index(wire)]+=math.log(17.)
    selected=int(rank.argmax())
    check(weighted[selected]==max(weighted),'exact weight')
    spec=[ctrl,[],[],[]] if bypass else [
        -1,w[selected].tolist(),[list(WRITES[selected]),[1,2,3]],[2,1,1]]
    work=dict(fragment=wire.hex(),scores=scores.tolist(),index=selected,bypass=bypass,
              bank=digest(rows),transmitted=3)
    return rp.program(spec),work

ARMS=('intact','empty','delete','restore','wrong','mislead','known')


def packet(tag,wire,other,k):
    if tag in ('empty','delete'):
        return EMPTY
    if tag=='known':
        return {'Hold':bytes((2,3,4)),'Undo':bytes((3,4,0))}.get(k,EMPTY)
    if tag=='mislead':
        return other
    if tag=='wrong' and wire!=EMPTY:
        return bytes(0 if c else i+2 for i,c in enumerate(wire))
    return wire


def charge(a,b):
    return {k:(max(a[k],b[k]) if k=='kib' else a[k]+b[k]) for k in a}


def compare(lock,record,expected,claim,source,t,scored):
    check(lock['work']==claim and lock['prefix']==t['sha'],'receiver choice')
    check(all(lock[k]==v for k,v in expected.items()),'release')
    check(lock['origin']==(source['sha'] if source else None) and
          lock['discovery']==(source['cost'] if source else None),'donor link')
    check(lock['cost']==charge(lock['fit'],lock['transmit']),'recipient clock sum')
    check(set(record)=={'16'},'grade cap')
    g=record['16']
    ok=t['ok'] and eligible(lock['cost'],g['fee'])
    q=1-scored['ae']/98304 if ok else 0.
    check(g['ok']==ok and g['q']==q and all(g[k]==v for k,v in scored.items()),'grade')
    return q


def summaries(result):
    # Dimensions [buyer,recipient,condition,treatment].
    # Keep decliner and threshold comparisons integer-exact.
    unit=98304
    points=np.rint(result*unit).astype('i8')
    index=ARMS.index('empty')
    delta=points-points[:,:,:,index,None]
    tables={}
    for group,inds in (('all',range(5)),('dynamic',[3,4]),('Hold',[3]),('Undo',[4]),('static',[0,1,2])):
        table=tables[group]={}
        for i,label in enumerate(ARMS):
            if label in ('restore','delete'):
                continue
            local=delta[:,:,inds,i]
            changes=local.sum((0,2))
            scale=unit*len(inds)*len(result)
            data=dict(mean=float(points[:,:,inds,i].mean()/unit),paired=float(changes.mean()/scale),
                      group_harms_over_02=int((50*changes < -scale).sum()),
                      group_declines=int((changes<0).sum()),
                      individual_harms_over_02=int((50*local < -unit).sum()),
                      positive=int((local>0).sum()),negative=int((local<0).sum()))
            if group in ('Hold','Undo') and label!='empty':
                data['paired_by_group']=(changes/scale).tolist()
            table[label]=data
    return tables


def run(root,lib):
    t=rp.archive(root/'buy-recipient.json.gz')
    check([(a['g'],a['k']) for a in t]==CASES,'recipient census')
    histories=[receipt(v) for v in t]
    menus=[menu(lib,x,y) for x,y in histories]
    expected_goals=[goals(g,k) for g,k in CASES]
    result=np.zeros((len(rp.BUYERS),8,5,len(ARMS)))
    output={}
    stats=Counter()
    totals={name:Counter() for name in ('acquisition','intact_donor_fit','encode','recipient_fit',
                                      'calibration','execution')}
    for tape in t:
        rp.cost(tape['cost'],totals['acquisition'])
        stats.update(recipients=1,orders=16,fields=tape['fields'],responses=tape['replies'],
                     moves=tape['moves'])
    changes=Counter()
    for j,buyer in enumerate(rp.BUYERS):
        donors,transfers,grades=(rp.archive(root/f'{tag}-{buyer}.json.gz')
                                 for tag in ('mix','send','grade-send'))
        check([(a['g']+1000,a['k']) for a in donors]==CASES,'donor list')
        originals={(a['g']+1000,a['k']):a['arms']['live'] for a in donors}
        for i,(tape,r,gradeset) in enumerate(zip(t,transfers,grades,strict=True)):
            g,k=CASES[i]
            check(all(tape[z]==r[z]==gradeset[z] for z in ('g','k','sha')),'tape')
            check(gradeset['goals']==[digest(v.astype('i1')) for v in expected_goals[i]],
                  'fresh goal replay')
            check(set(r['arms'])==set(gradeset['arms'])==set(ARMS),'treatment count')
            source=originals[g,k]
            rival=originals[g,'Undo' if k=='Hold' else 'Hold']
            wire=extract(source)
            misleading=extract(rival)
            rp.cost(source['cost'],totals['intact_donor_fit'])
            stats.update(pairs=1,no_fragment=int(wire==EMPTY),
                         misleading_same_wire=int(wire==misleading),
                         intact_true_rule=int(k in ('Hold','Undo') and
                            wire==packet('known',wire,misleading,k)))
            absent=r['arms']['empty']
            baseline=gradeset['arms']['empty']['16']
            for q,arm in enumerate(ARMS):
                message=packet(arm,wire,misleading,k)
                predicted,decision=decide(menus[i],message)
                metadata=None if arm in ('empty','known') else rival if arm=='mislead' else source
                deploy=r['arms'][arm]
                record=gradeset['arms'][arm]
                key=(i,predicted['sha'])
                if key not in output:
                    output[key]=assess(predicted,histories[i],expected_goals[i])
                result[j,g-964200,i%5,q]=compare(deploy,record,predicted,decision,
                                                  metadata,tape,output[key])
                for group,fee in [('encode',deploy['transmit']),('recipient_fit',deploy['fit']),
                                  ('calibration',record['16']['fee']),
                                  ('execution',record['16']['execution'])]:
                    rp.cost(fee,totals[group])
                stats.update(releases=1,transmitted=len(message),ticks=6144,
                             missed_caps=int(not record['16']['ok']))
                changes[arm+'_graph']+=int(deploy['raw']!=absent['raw'])
                changes[arm+'_forecast']+=int(record['16']['prediction']!=baseline['prediction'])
                if arm=='intact' and k in ('Hold','Undo'):
                    changes[k+'_graph']+=int(deploy['raw']!=absent['raw'])
                if arm=='intact':
                    stats['intact_bypass']+=int(decision['bypass'])
                if arm in ('delete','restore'):
                    orig='empty' if arm=='delete' else 'intact'
                    target=r['arms'][orig]
                    check(deploy['raw']==target['raw'] and deploy['work']==target['work'] and
                          record['16']['prediction']==gradeset['arms'][orig]['16']['prediction'],
                          'restoration')
    stats.update(distinct_recipient_artifacts=len(output))
    return dict(counts=stats,changes=changes,costs=totals,paired=summaries(result),
                complete_scores=digest(result.astype('<f8')))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('library')
    p.add_argument('--root',type=Path,default=Path('backlog'))
    args=p.parse_args()
    start=time.process_time()
    report=run(args.root,rm.library(args.library))
    print(json.dumps(report,sort_keys=True,separators=(',',':')))
    print('CPU seconds',time.process_time()-start,file=sys.stderr)
