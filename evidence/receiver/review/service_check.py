"""Independent state and request replay on the public Seek service streams."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from random import Random
import json
import math
import sys

from receiver.review import pool_check as sampler, execution_check as vm
from receiver.review.grade_check import KINDS
from receiver.review.preflight_check import LINEAR, check, wire, sha, charges


POLICIES=('fresh','keep','plain','flat','reservoir','cache','sample','installed')
REUSING={'keep','plain','flat','reservoir','cache'}
DEADLINES=(4,8,16,32)
SHAPES=(('12342','0013'),('123242','0013'),('41232434','0012'),('1234253642','000143'))
SOURCE=('receiver/requests.md','receiver/serve.py','receiver/host.py')


@lru_cache(None)
def questions(g,n):
    rng=Random(19596350+64*g+n)
    out=[]
    for order,parents in SHAPES:
        for i in range(64):
            words={j:448*j+64*int(p)+rng.randrange(32)*2+rng.randrange(2)
                   for j,p in enumerate(parents,1)}
            if i<8:
                out.append(tuple(words[int(k)] for k in order))
    return tuple(out)


def source(g,k,q):
    a,d,r=vm.bound.policy(g)
    flag=int(k=='invert') if k in KINDS[:2] else r
    return [vm.bound.raw(k,a,d,word)^flag for word in q]


def take(draws,order,diverse):
    first={}
    for j in order:
        first.setdefault(tuple(draws[j]),j)
    if not diverse:
        return list(first.values())[:8]
    priority=[]
    seen=set()
    extras=[]
    for (_,a,_),j in first.items():
        if a in seen:
            extras.append(j)
        else:
            priority.append(j)
            seen.add(a)
    return (priority+extras)[:8]


def make_candidates(x,y,weights):
    control,codes,values=sampler.sc.decode(x,y)
    if control:
        return {method:([control],{}) for method in POLICIES},{}
    groups,count=sampler.sc.membership(codes,values)
    plans={'installed':([LINEAR],{})}
    for size in (1,2048):
        idx,calls=sampler.ranks(19096350,size,count['count'])
        draws=sampler.retrieve(groups,idx)
        sampler.compatible(draws,codes,values)
        bill=dict(count,draws=size,paid_check_steps=size*len(codes),rng_calls=calls,
                  random_contexts=256,fork_evaluations=size*512,context_bits=size*2048)
        if size==1:
            plans['sample']=([sampler.model(draws[0])],bill)
            continue
        costs=sampler.distances(draws)
        log=dict(seed=19096350,models=sampler.fingerprint(draws),
                 distances=sampler.fingerprint(costs),bill=bill)
        selected=take(draws,range(size),False)
        plans['reservoir']=([sampler.model(draws[j]) for j in selected],
                            dict(bill,visited=selected[-1]+1 if len(selected)==8 else size))
        for label in ('live','flat'):
            v=sampler.utilities(draws,costs,weights,label)
            order=sorted(range(size),key=v.__getitem__)
            best=sampler.model(draws[order[0]])
            if label=='live':
                for mode in ('fresh','cache'):
                    plans[mode]=([best],dict(bill,valuations=size))
            for t in (('keep','plain') if label=='live' else ('flat',)):
                selected=take(draws,order,t!='plain')
                plans[t]=([sampler.model(draws[j]) for j in selected],
                          dict(bill,stable_sort=size,valuations=size))
    return plans,log


def compare_pool(pool,n,x,y,plans,ledger):
    records=pool['choices']
    logs=pool['draws'][str(n)]
    check((logs.get('2048',{})==ledger),'draw fingerprint')
    for mode,tag in [('fresh','live'),('keep','live'),('plain','live'),('flat','flat'),
                     ('sample','random'),('reservoir','random')]:
        stored=records[f'{tag}-{n}']
        check(stored['prefix']==sha([x,y]),'offer source')
        if ledger and mode in ('plain','reservoir'):
            models=[sampler.model(t) for t in stored['plain_codes']]
        else:
            models=[q for _,q in stored['pool']]
        if mode in ('fresh','sample'):
            models=models[:1]
        check(models==plans[mode][0],'rebuilt cache choices')


class Predicate:
    def __init__(self,guard):
        self.guard=guard

    def __contains__(self,pair):
        x=vm.p.bits(*pair)
        return any((x[i],x[j])==(b,c) for i,b,j,c in self.guard)


def admissible(model,delta,answers,orientation):
    name,a,d=model
    approve,eligible=Predicate(a),Predicate(d)
    for pos,(q,r) in enumerate(zip(delta,answers,strict=True),1):
        if (vm.bound.raw(name,approve,eligible,q)^orientation)!=r:
            return False,pos
    return True,len(delta)


def retained_choices(mode,old,dx,dy,orientation):
    retained=[]
    reads=0
    if mode in REUSING:
        for model in old:
            ok,n=admissible(model,dx,dy,orientation)
            if ok:
                retained.append(model)
            reads+=n
    return retained,reads


@lru_cache(256)
def encoded(k):
    tree,_,info,*_=vm.p.machine(k)
    raw=wire(tree)
    check(sha(raw)==info['sha'] and len(raw)==info['size'],'encoded graph')
    return raw.decode()


def decide(mode,proposal,x,y,queries,past):
    previous,last,errors=past
    n=len(x)
    orientation=1-y[0]
    keep,reads=retained_choices(mode,last,x[previous:],y[previous:],orientation)
    models,work=(keep,{}) if keep else proposal
    m=models[0]
    same=bool(last and last[0]==m)
    linked=wire(m)
    raw=encoded(linked)
    words=tuple(map(tuple,x))+queries
    answers=vm.responses(linked,'',words)
    costs=[int(r!=b) for r,b in zip(answers[:n],y,strict=True)]
    increment=(errors+sum(costs[previous:])) if same else sum(costs)
    check(increment==sum(costs),'incremental error cache')
    sign=int(2*increment>n)
    if mode!='installed':
        check(increment==orientation*n,'retained model consistency')
        for alt in models[1:]:
            check(admissible(alt,x,y,orientation)[0],'surviving alternative')
    state=wire([x,y,models,raw,increment])
    record=dict(sha=sha(raw.encode()),choices=models,sign=sign,paid=[increment,n-increment],
                retained=bool(keep),cached=same,fit_rows=n-previous if same else n,
                compatibility=reads,proposals=work,answers=[v^sign for v in answers[n:]],
                state_bytes=len(state))
    return record,(n,models,increment)


def censor(previous,cpu,size,peak):
    return previous or cpu>4 or size>(1<<20) or peak>(1<<20)


def audit_stream(mode,offers,x,y,q,truth,stream,totals):
    last=(0,[],0)
    cpu=wall=0.
    peak=0
    failed=False
    for label,slot in totals.items():
        n=32 if label=='once' else int(label)
        item=stream[label]
        expected,last=decide(mode,offers[n][mode],x[:n],y[:n],q[n],last)
        check(wire(expected)==wire(item['result']),'request record '+mode+' '+label)
        check(cpu<=item['cpu'] and wall<=item['wall'] and peak<=item['peak'] and
              all(math.isfinite(item[f]) for f in ('cpu','wall','peak')),'nonmonotone usage')
        cpu,wall,peak=item['cpu'],item['wall'],item['peak']
        failed=censor(failed,cpu,expected['state_bytes'],peak)
        raw=sum(u==v for u,v in zip(expected['answers'],truth[n],strict=True))
        hit=0 if failed else raw
        check((item['raw'],item['hits'],item['failed'])==(raw,hit,failed),'scoring or cap')
        fee=expected['proposals']
        slot.update(dict(calls=1,cpu=cpu,wall=wall,hits=hit,raw=raw,failed=int(failed),
                         reused=int(expected['retained']),cached=int(expected['cached']),
                         promoted=int(expected['retained'] and not expected['cached']),
                         solves=int(bool(fee)),draws=fee.get('draws',0),fit_rows=expected['fit_rows'],
                         comparisons=expected['compatibility']))
        slot['max_bytes']=max(slot['max_bytes'],expected['state_bytes'])
        slot['max_rss_kib']=max(slot['max_rss_kib'],peak)
        slot['max_cpu']=max(slot['max_cpu'],cpu)
    return cpu,wall,peak


def fixture(g,k):
    xs={n:questions(g,n) for n in DEADLINES}
    ys={n:source(g,k,q) for n,q in xs.items()}
    return xs,ys


def timing(bill,usage):
    components=[bill['fixture'],*usage]
    for j in range(2):
        check(sum(a[j] for a in components)<=bill['total'][j]+1e-7,'stream exceeds case cost')
    peak=0
    for _,_,v in usage:
        check(peak<=v<=bill['peak'],'process peak')
        peak=v


def contrasts(methods,comparison,structural):
    for name,totals in comparison.items():
        u,v=name.split('_')
        for label,record in totals.items():
            a,b=[methods[key]['once'] if label=='once' else methods[key]['online'][label]
                 for key in (u,v)]
            left,right=a['result'],b['result']
            changes=sum(i!=j for i,j in zip(left['answers'],right['answers'],strict=True))
            record.update(dict(list_changes=int(left['choices']!=right['choices']),
                               different_graph=int(left['sha']!=right['sha']),
                               different_vector=int(changes>0),bits_changed=changes,
                               hit_delta=a['hits']-b['hits'],
                               structural_reuse=int(structural and left['retained'])))


def verify(root):
    key=sampler.load(root/'serve/key')
    setup=sampler.load(root/'serve/setup')
    w=sampler.policies(root)
    stage=sampler.load(root/'pool/seek/key')
    check(key==dict(prior=stage,files=sampler.stamp(SOURCE)),'service source')
    check(stage==dict(weights=w,purchases=sampler.load(root/'buy/seek/key'),
                      files=sampler.stamp(sampler.SOURCES+sampler.EXTRA)),'pool source')
    names={f'{g}-{k}.json' for g in range(16) for k in KINDS}
    check({f.name for f in (root/'serve').glob('*.json')}==names,'service coverage')
    totals={m:{t:Counter() for t in ('4','8','16','32','once')} for m in POLICIES}
    kinds={m:{t:[0]*5 for t in ('4','8','16','32','once')} for m in POLICIES}
    comparison={k:{t:Counter() for t in ('4','8','16','32','once')}
                for k in ('keep_plain','keep_cache','fresh_cache','flat_keep')}
    evidence=[]
    plans={}
    fixture_time=0.0
    for g in range(16):
        for j,k in enumerate(KINDS):
            name=f'{g}-{k}.json'
            payload,bill=sampler.load(root/'serve'/name)
            tape=sampler.load(root/'buy/seek'/name)[0]['tape']
            pool=sampler.load(root/'pool/seek'/name)[0]
            x,y=tape['x'],tape['y']
            q,truth=fixture(g,k)
            check(y==source(g,k,x) and charges(x)==payload['charges'],'service tape')
            check(sha(list(q.values()))==payload['inputs'] and
                  sha(list(truth.values()))==payload['labels'],'service questions')
            check(set(payload['methods'])==set(POLICIES),'policy coverage')
            offers={}
            for n in DEADLINES:
                keyxy=sha([x[:n],y[:n]])
                if keyxy not in plans:
                    plans[keyxy]=make_candidates(x[:n],y[:n],w)
                offers[n],log=plans[keyxy]
                if n>=16:
                    compare_pool(pool,n,x[:n],y[:n],offers[n],log)
            usage=[]
            contrasts(payload['methods'],comparison,j>=3)
            last_peak=0
            for mode in POLICIES:
                trace=payload['methods'][mode]
                online=trace['online']
                check(set(online)==set(map(str,DEADLINES)),'deadline coverage')
                check(last_peak<=online['4']['peak'],'peak across methods')
                last_peak=trace['once']['peak']
                usage.append(audit_stream(mode,offers,x,y,q,truth,online,
                             {str(n):totals[mode][str(n)] for n in DEADLINES}))
                usage.append(audit_stream(mode,offers,x,y,q,truth,{'once':trace['once']},
                             {'once':totals[mode]['once']}))
                for label in kinds[mode]:
                    kinds[mode][label][j]+=(trace['once'] if label=='once' else online[label])['hits']
            timing(bill,usage)
            fixture_time+=bill['fixture'][0]
            evidence.append([g,k,sha(tape),sha([payload,bill])])
    return dict(files=sha(key),setup=setup,fixture_cpu=fixture_time,content=sha(evidence),
                deadlines=DEADLINES,cases=len(evidence),requests=len(evidence)*len(POLICIES)*5,
                unique_prefixes=len(plans),order=KINDS,hit_cells=kinds,methods=totals,contrasts=comparison)


if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1])),sort_keys=True,separators=(',',':')))
