"""Independent service replay from the public adaptive support reconstruction."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse,json
import numpy as np
from itinerary.review import read_grades as grade
if __package__:
    from . import read_detour as p,read_adaptive as active
else:
    import read_detour as p,read_adaptive as active

check=p.check
POLICIES=('fresh','cache','increment')


def update(t,ledger,start,n):
    old=ledger[str(start)]['bank']
    x=t['x'][start:n]
    y=(np.asarray(t['y'][start:n])-t['y'][0][0])%4
    alive=[]
    tests=0
    for spec in old:
        reject=np.any(p.predict(spec,x)!=y,axis=1)
        if not reject.any():
            alive.append(spec)
        if len(old)>1:
            tests+=int(np.argmax(reject))+1 if reject.any() else n-start
    check(alive==ledger[str(n)]['bank'],'survivors')
    j,choice=active.choose(alive)
    check(alive[j]==ledger[str(n)]['winner'],'filtered winner')
    return dict(start=start,inspected=len(old),tests=tests,survivors=len(alive),
                decision=choice,selected=j)


def audit(t,fit,graded,mid,seq,ledger,costs,quality,sums):
    check(t['sha']==fit['sha']==graded['sha']==mid['sha']==seq['sha'],'lineage')
    check(set(mid['fits'])=={'20','24'} and set(seq['steps'])==set(map(str,active.TIMES))
          and seq['buyer']==t['cost'] and seq['final']==seq['steps']['32']['fresh']['cost'],
          'budget')
    group=t['g']-p.FIRST
    scope=t['k'] if t['k'] in ('Stay','Return') else 'direct'
    ref,code=p.source(t['g'],t['k'])
    x=p.goals(t['g'])
    truth=(p.trajectory(ref,x)[:,-1]+code)%4
    paid=p.trials(t['x'])
    stored={}
    previous={}
    for n in active.TIMES:
        if n in (16,32):
            label='rival' if n==16 else 'rival-cold'
            item=fit['arms'][label]
        else:
            item=mid['fits'][str(n)]
        record=ledger[str(n)]
        check(item['spec']==record['winner'] and item['work']==record['work'] and
              item['prefix']==p.sig([t['x'][:n],t['y'][:n]]),'full solve')
        votes,features=p.execute(item,(paid,x),costs['shared'])
        rows=seq['steps'][str(n)]
        check(set(rows)==set(POLICIES),'requests')
        for method in POLICIES:
            row=rows[method]
            c=costs[method]
            work=row['work']
            result=row['result']
            if method=='fresh':
                log=dict(rebuilt=n,encoded=0)
                check(work==item['cost'],'fresh timing')
                retained=b''
            else:
                if n==16:
                    stored[method]=n
                    log=dict(rebuilt=n,encoded=len(p.pack([n,record['bank']])))
                    check(work==rows['cache']['work'] and
                          all(work[k]>=v for k,v in item['cost'].items()),'cache initialization')
                    c.update(encoding_cpu=work['cpu']-item['cost']['cpu'])
                else:
                    log=update(t,ledger,stored[method],n)
                    if method=='increment':
                        stored[method]=n
                    c.update(filters=1,tested=log['tests'],singleton=int(log['inspected']==1),
                             filter_cpu=work['cpu'])
                j=stored[method]
                retained=p.pack([j,ledger[str(j)]['bank']])
            check(row['log']==log and row['retained']==len(retained)
                  and row['state']==p.sig(retained),'state')
            cost=p.total(work,result['fee'])
            spent=cost if n==16 else p.total(previous[method],cost)
            previous[method]=spent
            ok=spent['cpu']<=20 and spent['kib']<=524288
            check(row['cost']==cost and row['cumulative']==spent,'accumulated budget')
            q=grade.tally(dict(t,ok=t['ok'] and ok),dict(item,cost=work),votes.reshape(-1,2),
                          features,truth,result,n,c)
            check(q['head']==code and q['counts'][code]==n*2,'paid head')
            others=[rows['fresh']['result']]
            if n in (16,32):
                others.append(graded['arms'][label][str(n)])
            check(all(q[k]==r[k] for r in others for k in q if k not in ('q','ok')),'parity')
            c['max_retained']=max(c['max_retained'],len(retained))
            c['max_cumulative']=max(c['max_cumulative'],spent['cpu'])
            c.update(billed_cpu=cost['cpu'],sum_retained=len(retained))
            quality[scope+'/'+method].update(grades=1,hits=int(256*q['q']),perfect=int(q['q']==1))
    for name in POLICIES:
        sums[name][group]+=previous[name]['cpu']
    sums['final'][group]+=seq['final']['cpu']
    sums['original32'][group]+=fit['arms']['rival-cold']['cost']['cpu']+graded[
        'arms']['rival-cold']['32']['fee']['cpu']
    sums['acquire'][group]+=t['cost']['cpu']


def run(root,ledger,audit_file):
    check(p.sig(ledger)==json.loads(audit_file.read_bytes())['support_digest'],'ledger')
    costs=defaultdict(Counter)
    quality=defaultdict(Counter)
    sums=defaultdict(lambda:[0.]*8)
    names=('buy-rival','challenge-rival','grade-challenge-rival','middle','service')
    cases=[p.read(root,k) for k in names]
    for t,fit,grades,mid,s,case in zip(*cases,ledger,strict=True):
        try:
            audit(t,fit,grades,mid,s,case,costs,quality,sums)
        except Exception as e:
            raise ValueError((t['g'],t['k'])) from e
    return dict(bills=costs,quality=quality,cpu_by_group=sums)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('ledger',type=Path)
    ap.add_argument('--root',type=Path,default=p.ROOT)
    args=ap.parse_args()
    result=run(args.root,json.loads(args.ledger.read_bytes()),Path(__file__).with_name('read_adaptive.json'))
    print(p.pack(result).decode())
