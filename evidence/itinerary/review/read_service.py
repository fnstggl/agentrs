"""Isolate service via independent filtering of the 16-order support."""
from collections import Counter,defaultdict
import argparse,json
from pathlib import Path
import numpy as np
if __package__:
    from . import read_pages as p,read_grades as g,read_join as j
else:
    import read_pages as p,read_grades as g,read_join as j
check=p.check
METHODS=('fresh','cache','increment')
TIMES=(16,20,24,32)


def state(n,e):
    return p.pack([n,e['thread'],e['words'],e['mass']])


def lookups(t,n,a,d,expected):
    kept=[]
    tests=0
    for word in d['words']:
        v=d['h']
        steps=0
        ok=True
        for i in range(a,n):
            page=t['x'][i][1]
            for root in (0,1):
                cur=root
                for field in word:
                    cur=page[1+4*field+cur]
                if (cur+v)%4!=t['y'][i][root]:
                    ok=False
            steps+=2*len(word)
            if not ok:
                break
        if ok:
            kept.append(word)
        if len(d['words'])>1:
            tests+=steps
    check(kept==expected['words'],'independent filtering')
    return dict(start=a,inspected=len(d['words']),lookups=tests,survivors=len(kept))


def middle(t,item,n,e):
    pick,decision=j.choose(e)
    diagnostic=j.distinct(e)
    j.verify_merge(e,item['merge'])
    data=dict(selected=pick,decision=decision,options=e['words'],mass=e['mass'],
              calibration=e['h'],diagnostic=diagnostic,spec=[e['thread'],e['words'][pick]],
              prefix=p.sig([t['x'][:n],t['y'][:n]]))
    for k,v in data.items():
        check(p.pack(v)==p.pack(item[k]),('middle',k))


def audit(t,fit,judged,mid,seq,index,bills,quality,totals):
    check(t['sha']==fit['sha']==judged['sha']==mid['sha']==seq['sha'],'join')
    check(seq['buyer']==t['cost'] and seq['final']==seq['steps']['32']['fresh']['cost']
          and set(seq['steps'])==set(map(str,TIMES)) and set(mid['fits'])=={'20','24'},
          'time fields')
    spec,code=p.source(t['g'],t['k'])
    goal=p.goals(t['g'])
    truth=(p.trajectory(spec,goal)[:,-1]+code)%4
    histories={}
    spent={}
    group=t['g']-p.FIRST
    prior=16
    scope='direct' if t['k'] in p.RULES[:3] else 'dynamic'
    for n in TIMES:
        e=j.evidence(t,index[group],n)
        histories[n]=e
        row=seq['steps'][str(n)]
        check(set(row)==set(METHODS),'methods')
        if n in (16,32):
            label='join' if n==16 else 'join-cold'
            item=fit['arms'][label]
            j.validate(t,fit,n,e)
            check(set(judged['arms'][label])==({'16','32'} if n==16 else {'32'}),'joins')
        else:
            item=mid['fits'][str(n)]
            middle(t,item,n,e)
        paid,out=p.execute(item,(p.trials(t['x']),goal),bills['shared'])
        current=state(n,e)
        check(e['h']==code,'offset')
        for method in METHODS:
            counters=bills[method]
            z=row[method]
            result=z['result']
            work=z['work']
            if method=='fresh' or n==16:
                check(all(work[key]>=item['cost'][key] for key in work),'encoding fee')
                log=dict(join=n,encoded=len(current))
                if n==16:
                    check(work==row['fresh']['work'],'shared first')
                counters.update(joins=1,join_cpu=item['cost']['cpu'],
                                encode_cpu=work['cpu']-item['cost']['cpu'])
            else:
                begin=16 if method=='cache' else prior
                log=lookups(t,n,begin,histories[begin],e)
                counters.update(filtered=1,inspected=log['inspected'],lookups=log['lookups'],
                                singleton=int(log['inspected']==1),filter_cpu=work['cpu'])
            data={'fresh':b'','cache':state(16,histories[16]),'increment':current}[method]
            check(z['log']==log and z['retained']==len(data) and z['state']==p.sig(data),
                  'retained support')
            cost=p.total(work,result['fee'])
            running=cost if n==16 else p.total(cost,spent[method])
            spent[method]=running
            check(z['cost']==cost and z['cumulative']==running,'running costs')
            ok=t['ok'] and p.eligible(cost) and running['cpu']<=20 and running['kib']<=524288
            check(ok==result['ok'],'deadline')
            fake=dict(t,ok=bool(t['ok'] and running['cpu']<=20 and running['kib']<=524288))
            q=g.tally(fake,dict(item,cost=work),paid.reshape(-1,2),out,truth,result,n,counters)
            check(q['head']==code and q['counts'][code]==2*n,'service fit')
            if n in (16,32):
                historical=judged['arms'][label][str(n)]
                check(all(q[k]==historical[k] for k in q if k not in ('ok','q')),'same deployment')
            qref=row['fresh']['result']
            check(all(q[k]==qref[k] for k in q if k not in ('ok','q')),'method parity')
            counters['max_cumulative']=max(counters['max_cumulative'],running['cpu'])
            counters['max_bytes']=max(counters['max_bytes'],len(data))
            counters.update(billed_cpu=cost['cpu'],bytes_by_call=len(data))
            quality[scope+'/'+str(n)+'/'+method].update(cases=1,hits=int(256*q['q']),
                                exact=int(q['q']==1),support=len(e['words']),
                                singleton=int(len(e['words'])==1))
        prior=n
    for method in METHODS:
        totals[method][group]+=spent[method]['cpu']
    totals['last_fresh'][group]+=seq['final']['cpu']
    scores=judged['arms']['join-cold']['32']
    totals['original_32'][group]+=scores['fee']['cpu']+fit['arms']['join-cold']['cost']['cpu']


def run(root,index):
    bills=defaultdict(Counter)
    quality=defaultdict(Counter)
    totals=defaultdict(lambda:[0.]*8)
    stems=('buy-isolate','challenge-isolate','grade-challenge-isolate','middle','service')
    for t,fit,grades,mid,seq in zip(*(p.read(root,k) for k in stems),strict=True):
        try:
            audit(t,fit,grades,mid,seq,index,bills,quality,totals)
        except Exception as ex:
            raise ValueError((t['g'],t['k'])) from ex
    return dict(bills=bills,quality=quality,cpu_by_group=totals)


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('support_index',type=Path)
    arg.add_argument('--root',default=p.ROOT,type=Path)
    a=arg.parse_args()
    store=json.loads(a.support_index.read_bytes())
    print(p.pack(run(a.root,store)).decode())
