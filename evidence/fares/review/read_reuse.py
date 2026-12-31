"""Independent retrospective receiver, packet, projection and grade readback."""
import argparse
from collections import Counter
import gzip
import json
from math import prod
from pathlib import Path
import resource
import time
import numpy as np
import torch
from fares.review import read_world as W
from fares.review.read import score
from fares.review.read_guidance import public, infer
from fares.review.read_guided import candidates, check_projection
from fares.review.read_pool import simple, project
from fares.review.read_tape import verify
from fares.review.read_machine import inspect

require,sha=W.require,W.sha
ARMS=('empty','delete','intact','wrong','guard','guard-wrong','restore')
CASES=('aligned','misleading')


def anchor(groups,tag):
    return next((list(z) for z in groups if tag in z),[])


def setup(g,origin,aligned):
    r=np.random.default_rng([81384,g])
    slot=r.permutation(24).tolist()
    free=int(r.integers(1,24))
    (mode,_,groups),sign=origin
    if mode<2:
        return slot,[mode,free if mode else 0,[]],-sign
    home=anchor(groups,0)
    order=r.permutation(24).tolist()
    if aligned:
        order=home+[i for i in order if i not in home]
    partition=sorted(sorted(slot[i] for i in order[x:x+6]) for x in range(0,24,6))
    if aligned:
        require(anchor(partition,slot[0])==sorted(slot[i] for i in home))
    return slot,[mode,0,partition],-sign


def workload(g,model,sign):
    r=np.random.default_rng([81385,g])
    x=[]
    bills=[]
    for n,p in ((12,.15),(16,.55)):
        ids=r.integers(24,size=(256,n))
        jumps=(r.random(ids.shape)>=p)*np.arange(n)
        ix=np.maximum.accumulate(jumps,axis=1)
        a=np.take_along_axis(ids,ix,axis=1)
        words=a*4+r.integers(3,size=a.shape)
        x.append(words)
        bills.append(sign*W.clean(model,words))
    return x,np.concatenate(bills),sha([[t.tolist(),u.tolist()]for t,u in zip(x,bills)])


def orders(h,binding):
    r=np.random.default_rng([81387,h])
    tests=[]
    for parity in (0,1):
        eligible=[i for i in range(1,24) if i%2==parity]
        tests+=r.choice(eligible,size=4,replace=False).tolist()
    x=W.OPEN+[[1]*8]
    for tag in tests:
        x.append([binding[0]*4+3,binding[tag]*4]*4)
    for keys,d in [('abcdcdee','41414141'),('abcadbca','12111121'),
                   ('abcbdbdb','22222222'),('abcabcde','11121122'),
                   ('abcdcdee','41414141')]:
        ids=dict(zip('abcde',r.permutation(24).tolist()))
        x.append([4*ids[key]+int(t)-1 for key,t in zip(keys,d,strict=True)])
    return x


def receive(t,h,slot,s,sign):
    x=orders(h,slot)
    g=W.FIRST+1000+h
    clean=W.clean(s,x)
    require(clean.tolist()==[W.scalar(s,w) for w in x])
    y=W.displayed(g,s,sign,x).tolist()
    events=[dict(n=i,forecast=8 if sum(y[:i])>=0 else -8,
                 before=sha([x[:i],y[:i],w])) for i,w in enumerate(x)]
    require(t==dict(x=x,y=y,events=events,orders=16,moves=416,
                    stream=[81387,h],cost=t['cost'],ok=W.eligible(t['cost'])),'orders')
    return x,y,clean


def decode(packet,binding,bad):
    slots=list(packet)
    require(len(binding)==24 and sorted(binding)==list(range(24)))
    if not slots:
        return []
    require(len(slots)==6 and slots[0]==0 and slots==sorted(set(slots)) and max(slots)<24)
    if bad:
        slots=[0]+[v+1 if v<23 else 1 for v in slots[1:]]
    return [binding[j] for j in slots]


def guard(keys,x,y):
    evidence=[]
    for i in range(3,11):
        if abs(y[i])==8 or abs(y[i])==4:
            evidence.append([int(x[i][1]//4 in keys),int(abs(y[i])==4)])
    return {tuple(v) for v in evidence}=={(1,1),(0,0)},evidence


def adjusted(matrix,keys):
    result=matrix.copy()
    chosen=set(keys)
    for i in chosen:
        for j in range(24):
            if j!=i:
                result[i,j]=result[j,i]=4096 if j in chosen else -4096
    return result


def search(x,y,bias,info,basic,stats):
    # Same search replay as the independent Guide reader. Project the paid
    # errors, retaining the prior only for the generation phase.
    m,e,_,meta=candidates('guide',x,y,bias,info,basic,stats)
    w={k:meta[k]for k in ('work','errors','ticks','proposals')}
    s=project(m,e,w)
    del w['minimum']
    return s,w


def sender(row,buy,guide,root,prior,stats):
    g,k=row['g']-1000,row['k']
    require((buy['g'],buy['k'])==(guide['g'],guide['k'])==(g,k))
    truth=verify(buy,'rival')
    require(buy['sha']==guide['sha'])
    x,y=buy['x'][:16],buy['y'][:16]
    source=guide['arms']['guide']
    require(source['prefix']==sha([x,y]) and source['sha']==row['sender'])
    require(source['cost']==row['discovery'] and buy['cost']==row['acquisition'])
    W.eligible(row['transfer'])
    require(W.eligible(source['cost']) and buy['ok'])
    z,info=infer(root,prior,g-W.FIRST,public(x,y),False,10000,2)
    m,e,_,meta=candidates('guide',x,y,z,info,simple(x,y),stats)
    check_projection(m,e,meta,source)
    inspect(source,x,[x])  # Exercise the sender VM using only the fitting prefix.
    packet=bytes(anchor(source['s'][2],0))
    require(packet.hex()==row['packet'] and len(packet)==row['bytes'],'payload')
    return truth,packet


def guard_probability(agreement_pairs):
    # Independent channel with 72/80 correct and 1/80 per other magnitude.
    # For each predicted side allow agreements and ignored magnitudes,
    # subtract the event that every measurement on that side is ignored.
    numer=1
    for side in (0,1):
        allowed=[(79 if truth==side else 8) for t,truth in agreement_pairs if t==side]
        numer*=prod(allowed)-7**len(allowed)
    return numer/80**len(agreement_pairs)


def member_check(home,keys,x,y,clean):
    allow,checks=guard(keys,x,y)
    exact,pairs=guard(keys,x,clean)
    require(not home or len(pairs)==8)
    return dict(pass_guard=int(allow),tested=len(checks),agreements=sum(i==j for i,j in checks),
                clean_guard=int(exact),conditional_pass=guard_probability(pairs) if home else None,
                intersection=len(set(home)&set(keys)),correct=int(bool(home)and sorted(keys)==home))


def audit_one(row,kind,origin,packet,root,prior,stats):
    g,k=row['g'],row['k']
    h=g-1000-W.FIRST
    sample=row['cases'][kind]
    slot,s,sign=setup(g,origin,kind=='aligned')
    require(sample['binding']==slot and set(sample)=={'arms','purchase','binding','goals'})
    t=sample['purchase']
    x,y,clean=receive(t,h,slot,s,sign)
    tests,target,gd=workload(g,s,sign)
    require(sample['goals']==gd)
    arms=sample['arms']
    require(set(arms)==set(ARMS))
    prior_matrix,info=infer(root,prior,h,public(x,y),False,10000,2)
    basic=simple(x,y)
    home=anchor(s[2],slot[0])
    diagnostic={}
    for tag,keys in [('true',home),('intact',decode(packet,slot,False)),('wrong',decode(packet,slot,True))]:
        diagnostic[tag]=member_check(home,keys,x,y,clean)
    row_fees=Counter(acquisition=t['cost']['cpu'])
    cache={}
    all_marks={}
    count=Counter()
    for name in ARMS:
        data=arms[name]
        v,r=data['program'],data['mark']
        p=packet if name!='empty' else b''
        keys=decode(p,slot,name in ('wrong','guard-wrong'))
        passed,checks=guard(keys,x,y)
        active=bool(keys) and name!='delete' and (passed or not name.startswith('guard'))
        matrix=adjusted(prior_matrix,keys if active else [])
        key=matrix.tobytes()
        if key not in cache:
            cache[key]=search(x,y,matrix,info,basic,stats)
        expected,details=cache[key]
        w=dict(info,**details,checks=checks,bias=sha(key),crosswalk=sha(bytes(slot)),
               active=active,payload=p.hex(),bound=keys)
        require(v['work']==w,'proposal replay')
        require(v['s']==expected and v['prefix']==sha([x,y]),'selection')
        _,paid,forecast=inspect(v,x,tests)
        polarity,q,_=score(t,v,r,16,paid,forecast,target,stats)
        group=anchor(expected[2],slot[0])
        all_marks[name]=dict(hits=round(q*2048),active=int(active),bound=int(bool(keys)and sorted(keys)==group),
                             home=int(bool(home)and group==home),right_sign=int(polarity==sign),
                             law=expected[0],right_law=int(expected[0]==s[0]))
        count['proposals']+=len(w['errors'])
        count['trials']+=w['work'][0]
        count['ticks']+=w['ticks']
        count['projection_changed']+=int(expected!=w['medoid'])
        row_fees.update(fit=v['cost']['cpu'],head=r['fee']['cpu'],held=r['execution']['cpu'])
    for a,b in [('empty','delete'),('intact','restore'),('guard','intact' if all_marks['guard']['active'] else 'empty'),
                ('guard-wrong','wrong' if all_marks['guard-wrong']['active'] else 'empty')]:
        u,v=arms[a],arms[b]
        for key in ('raw','sha','s'):
            require(u['program'][key]==v['program'][key],'restoration')
        for key in ('head','features','exact','strata','hits','q'):
            require(u['mark'][key]==v['mark'][key],'restored grade')
    base=arms['empty']['program']
    for name,m in all_marks.items():
        v=arms[name]['program']
        m.update(diff_graph=int(v['sha']!=base['sha']),
                 diff_pool=int(v['work']['proposals']!=base['work']['proposals']))
    report=dict(g=g,k=k,diagnostics=diagnostic,scores=all_marks,case=kind)
    return report,row_fees,count


def summarize(rows):
    summary={}
    for kind in CASES:
        for k in W.KINDS:
            cases=[z for z in rows if z['case']==kind and z['k']==k]
            require(len(cases)==8)
            g={}
            for tag in ('intact','wrong','true'):
                tests=[z['diagnostics'][tag] for z in cases]
                g[tag]=dict(correct=sum(r['correct'] for r in tests),pass_guard=sum(r['pass_guard'] for r in tests),
                            pass_clean=sum(r['clean_guard'] for r in tests),
                            chance=(sum(r['conditional_pass']for r in tests)/8 if k in W.KINDS[3:] else None),
                            conflicts=sum(r['tested']-r['agreements'] for r in tests),
                            tested=sum(r['tested'] for r in tests),
                            overlap=[r['intersection']for r in tests])
            data={}
            for name in ARMS:
                results=[z['scores'][name]for z in cases]
                d=[(r['hits']-z['scores']['empty']['hits'])/2048 for z,r in zip(cases,results)]
                totals={i:sum(r[i]for r in results)for i in
                        ('right_law','right_sign','active','bound','home','diff_graph','diff_pool')}
                data[name]=dict(**totals,q=sum(r['hits']for r in results)/16384,
                                gain=sum(d)/8,positive=sum(v>0 for v in d),negative=sum(v<0 for v in d),
                                harm_over_02=sum(v<-.02 for v in d),
                                non_group=sum(r['law']<2 for r in results))
            summary[kind+'/'+k]=dict(diagnostic=g,arms=data)
    return summary


def main(root,prior):
    start=time.process_time()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x=W.archive(root,'buy-rival')
    s=W.archive(root,'guided-rival')
    with gzip.open(root/'reuse.json.gz') as f:
        transfers=json.load(f)
    require([(r['g']-1000,r['k'])for r in transfers]==W.CASES)
    rows=[]
    fees=Counter()
    count=Counter()
    stats=Counter()
    diag=[]
    for row,buy,guide in zip(transfers,x,s,strict=True):
        require(set(row)=={'g','k','sender','bytes','packet','transfer','acquisition','discovery','cases'})
        require(set(row['cases'])==set(CASES))
        origin,packet=sender(row,buy,guide,root,prior,stats)
        fees.update(sender_buy=row['acquisition']['cpu'],sender_solve=row['discovery']['cpu'],
                    sender_packet=row['transfer']['cpu'])
        count.update(sender_orders=32,sender_inputs=16,sender_bytes=len(packet),
                     nonempty=int(bool(packet)),sender_moves=buy['moves'])
        for kind in CASES:
            result,c,num=audit_one(row,kind,origin,packet,root,prior,stats)
            fees.update(c)
            count.update(num)
            count.update(orders=16,moves=416)
            rows.append(result)
            if row['k'] in ('Issue','Extend'):
                diag.append([row['g'],row['k'],kind,
                             [result['scores'][a]['hits']for a in ARMS],
                             [result['scores'][a]['law']for a in ARMS],
                             result['diagnostics']['intact']['correct'],
                             result['diagnostics']['wrong']['pass_guard']])
    return dict(checks=stats,usage=count,cpu_charges=fees,summary=summarize(rows),
                ordered_arms=list(ARMS),per_change=diag,readback=sha(rows),
                input=sha(transfers),cpu=time.process_time()-start,
                rss_kib=resource.getrusage(0).ru_maxrss)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('fares'))
    p.add_argument('--prior',type=Path)
    a=p.parse_args()
    print(json.dumps(main(a.root,a.prior or a.root.parent/'work'/'.cache'/'fares'/'prior'),
                     separators=(',',':'),sort_keys=True))
