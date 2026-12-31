"""Recipient installation, binder decisions, actual scores and rejected alternatives."""
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
import math
from random import Random
import json
import sys

import numpy as np

if __package__:
    from . import field_check as d
else:
    import field_check as d

r,check,sha,plain=d.records,d.check,d.sha,d.plain
DYNAMIC=r.LAWS[3:]


def bind(values,order):
    return [[v[j] for j in p] for v,p in zip(values,order,strict=True)]


def inspect_donor(fit,tape,net):
    x,y=r.evidence(tape,'challenge')
    z=fit['caps']['16']
    check(sha([x[:16],y[:16]])==z['sha'],'donor prefix')
    m=z['models']['live']
    check(m['kind']=='induced' and m['edit']=='none','donor kind')
    features=d.source(x[:16],y[:16])
    w,state=d.infer(net,features,6)
    check(m['v']==w and m['rule']==features[0] and
          sha(state)==z['bill']['paths']['live']['retained'],'donor learned projection')
    raw=d.raw(m)
    check(sha(raw)==m['sha'] and len(raw)==m['bytes'],'donor graph')
    return {k:m[k] for k in ('rule','v')}


def packets(own,other):
    rule,v=own['rule'],own['v']
    return dict(intact=own,restore=own,deleted={},none={},timing=dict(rule=rule),
                weights=dict(v=v),misleading=other,opposite=dict(v=v,rule=d.RULES[int(rule==d.RULES[0])]),
                wrong=dict(rule=rule,v=[[-z for z in a] for a in v]))


def institution(g,k):
    s=r.site(g,k)
    gen=Random(3100000+g)
    order=[gen.sample(range(8),8) for _ in range(2)]
    target=dict(k=k,v=bind(s['v'],order),offset=6+4*gen.random(),scale=2+gen.random(),sign=-s['sign'])
    words=r.schedule('blocks')[:8]
    means=r.clean(target,r.direct(k,target['v'],words))
    y=[t+e for t,e in zip(means,r.noise(g+3000000))]
    goals=r.goals(g+3300000)
    future=r.clean(target,r.direct(k,target['v'],goals))
    return order,words,y,goals,future


def evaluate(vm,rule,vector,y,target):
    h,n,values=vm.evaluate(d.selected(rule,vector))
    s=d.grade(h,values,y,target)
    a,b=s['head']
    loss=float(((a+b*np.array(values[:len(y)])-y)**2).sum())
    return dict(sha=h,bytes=n,loss=loss,rule=rule,v=vector),s


def audit(root,net):
    fit,tapes=(r.archive(root,k,'challenge') for k in ('sites','tapes'))
    records=json.loads((root/'recipient-bind.json').read_bytes())
    grades=json.loads((root/'recipient-grade.json').read_bytes())
    expected=list(product(r.GROUPS,DYNAMIC))
    for arr in (records,grades):
        check([(a['g'],a['k']) for a in arr]==expected,'recipient membership')
    pieces={}; bills={}; donor_times=[]; donor_paid=Counter()
    for f,t in zip(fit,tapes,strict=True):
        if f['k'] in DYNAMIC:
            key=(f['g'],f['k'])
            pieces[key]=inspect_donor(f,t,net)
            bills[key]=f['caps']['16']['cost']
            donor_times.append(t['cost'])
            donor_paid.update(t['purchases']['16'])
            check(r.allowed(t['cost'],30),'donor acquisition')
    rows={k:[] for k in DYNAMIC}
    installs={k:Counter() for k in DYNAMIC}
    clocks=defaultdict(list)
    checks=Counter()
    paid=Counter()
    prior={plain(w) for g in r.GROUPS for w in r.goals(g)}
    new=set()
    for o,z in zip(records,grades,strict=True):
        g,k=o['g'],o['k']
        order,x,y,goals,target=institution(g,k)
        check(o['x']==x and o['y']==y and o['price']==r.tariff(x) and o['order']==order,'installation')
        check(z['goals']==sha(goals) and z['target']==target,'recipient goals')
        if k==DYNAMIC[0]:
            ids={plain(w) for w in goals}
            check(len(ids)==128 and not (prior&ids or new&ids),'fresh goal lists')
            new.update(ids)
        price=r.tariff(x)
        paid.update(price)
        clocks['acquire'].append(o['cost'])
        clocks['donor_fit'].append(bills[g,k])
        clocks['grade'].append(z['cost'])
        check(o['donor_fit']==bills[g,k] and r.allowed(z['cost'],float('inf')),'costs')
        packet=packets(pieces[g,k],pieces[197100+(g-197099)%8,k])
        check(o['donor']==sha(d.raw(d.selected(**packet['intact']))) and
              set(o['models'])==set(packet)==set(z['scores']),'source identity')
        vm=d.Machine(x+goals)
        features=d.source(x,y)
        local_rule=features[0]
        w,state=d.infer(net,features,6)
        local,s0=evaluate(vm,local_rule,w,y,target)
        sample={}
        for arm,sent in packet.items():
            record=o['models'][arm]
            check(record['local']==local and record['estimate']==sha(state),'local alternative')
            check(record['packet']==sent and len(plain(sent))==record['wire'],'wire packet')
            proposal,alt=evaluate(vm,sent.get('rule',local_rule),bind(sent['v'],order)
                                  if 'v' in sent else w,y,target)
            use=proposal['loss']<=local['loss']+1
            chosen=proposal if use else local
            check(proposal==record['proposed'] and use is record['accept'] and
                  chosen==record['chosen'],'acceptance')
            eligible=(r.allowed(record['cost'],15) and r.allowed(o['cost'],30)
                      and r.allowed(o['donor_fit'],15))
            real=alt if use else s0
            credit=real['hits'] if eligible else 0
            check(dict(real,eligible=eligible,credit=credit)==z['scores'][arm],'score')
            clocks[arm].append(record['cost'])
            # Diagnostic only. Score the unsuppressed proposal with its own new
            # fit on exactly the same eight readings, and also the executed head.
            intercept,slope=real['head']
            if arm=='intact':
                check(s0['head']==real['head'],'intact uses same calibration as fallback')
                unit=installs[k]
                unit.update(equal_heads=int(s0['head']==alt['head']),
                            signs_lost=int(alt['head'][1]*s0['head'][1]<=0))

            locked=intercept+slope*np.asarray(alt['counts'][8:])
            same=int((abs(locked-target)<=.9).sum())
            sample[arm]=dict(accepted=use,changed=chosen['sha']!=local['sha'],
                wire=record['wire'],hits=credit,no_filter=alt['hits'],same_head=same,
                changes=sum(u!=v for u,v in zip(s0['counts'][8:],real['counts'][8:])),
                price_gap=round(proposal['loss']-local['loss'],8))
            checks.update(grades=1,failures=int(not eligible),goals=len(goals))
        check(sample['restore']==sample['intact'] and sample['deleted']==sample['none'],'restoration')
        rows[k].append(sample)
        checks.update(compiled=len(vm.seen),checked_terminal_counts=len(vm.seen)*len(vm.words))
    out={}
    for k,a in rows.items():
        out[k]={}
        for arm in a[0]:
            seq=[v[arm] for v in a]
            base=[v['none']['hits'] for v in a]
            h=[v['hits'] for v in seq]
            out[k][arm]=dict(hits=sum(h),groups=h,vs_local=[u-v for u,v in zip(h,base)],
                accepted=sum(t['accepted'] for t in seq),changed=sum(t['changed'] for t in seq),
                changed_counts=sum(t['changes'] for t in seq),wire=sum(t['wire'] for t in seq),
                no_filter=sum(t['no_filter'] for t in seq),same_head=sum(t['same_head'] for t in seq))
        out[k]['intact']['proposals']=[v['intact'] for v in a]
    m=2*math.comb(len(packet),2)
    return dict(comparisons=m,radius=math.sqrt(2*math.log(40*m)/8),intact=installs,
                inputs=list(map(sha,(fit,tapes,records,grades))),checked=checks,
                charges=dict(donor=donor_paid,recipient=paid),
                costs={k:d.times(v) for k,v in dict(clocks,donor_collection=donor_times).items()},
                unique_goals=len(new),summary=out)


if __name__=='__main__':
    paths=list(map(Path,sys.argv[1:]))
    print(plain(audit(paths[0],d.load(*paths))).decode())
