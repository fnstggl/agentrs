"""Independent service replay. Shared conventional solver and graph compiler."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
from random import Random
import json
import os
import sys
import numpy as np
import torch
from prefill.review import partial
if __package__:
    from . import late_check as q
else:
    import late_check as q

c=q.c
host=q.host
ARMS=('recompute','cache','increment','certain','direct','partial','large')
SCENARIOS={'4':(4,8,16,32),'32':(32,)}
CAP=4.
LIMIT=1048576


def tests(g,n):
    rng=Random(17996350+64*g+n)
    out=[]
    for length in (5,7,9,10):
        for _ in range(8):
            head=rng.randrange(7)
            writes=[7*rng.randrange(21)+7+rng.randrange(7) for j in range(length)]
            r=rng.randrange(21)
            out.append([head]+writes+[c.LINES[r%7],154+r])
    return out


def signal(x,y):
    data=np.zeros((21,21,2,7))
    for word,v in zip(x[2:],y[2:],strict=True):
        r=word[-1]-154
        ops=tuple(divmod(a-7,7) for a in word[1:-2])
        names,add=q.event_values(ops,r,6-v if y[0]==5 else v)
        data[names,r]+=add
    return data


@torch.no_grad()
def policy(p,data):
    a=data/(6,2,1,1,1,6,1)
    f=torch.from_numpy(a.reshape(1,21,21,14).clip(-3,3).astype('<f4'))
    links,updates=q.fit.outputs(p,'live',f)
    masks=[sum(1<<j for j,v in enumerate(row) if v>0) for row in links[0].T.tolist()]
    return [0,(updates[0]>0).int().tolist(),masks]


def forced(x,y,data):
    viable=[k for k in range(2) if not np.any((data[:,:,k,4]>0)|
            ((data[:,:,k,2]>0)&(data[:,:,k,3]>0)))]
    c.check(bool(viable),'no viable mode')
    include=np.all(data[:,:,:,2][:,:,viable]>0,axis=2)
    masks=[sum(1<<j for j,v in enumerate(col) if v) for col in include.T]
    laws=[0]*21
    paid=[0]*21
    for k in viable:
        outputs=q.lookup([0,[k]*21,masks],x)
        loss=[0]*21
        for word,pred,v in zip(x[2:],outputs[2:],y[2:],strict=True):
            loss[word[-1]-154]+=abs(pred-(6-v if y[0]==5 else v))
        if k==viable[0]:
            paid=loss
            laws=[k]*21
        else:
            laws=[k if loss[j]<paid[j] else laws[j] for j in range(21)]
    return [0,laws,masks]


def conventional(x,y,scale):
    graph,stats=partial.fit(x,y,scale=scale)
    work=dict(stats['work'])
    for name in ('accepted','attempts','unused_slot'):
        work[name]=sum(a[name] for a in stats['source']['strata'].values())
    work['repairs']=len(stats['replaced'])
    return graph,work


def choose(p,x,y,partial_cache,loaded):
    decoded=6-y[1] if y[0]==5 else y[1]
    shift=next(j for j in range(7) if c.op(j,1,5)==decoded)
    blank=[shift,[0]*21,[0]*21]
    direct=q.lookup(blank,x)==[6-v if y[0]==5 else v for v in y]
    choices={'direct':(blank,{})}
    data=signal(x,y)
    network=blank if direct else policy(p,data)
    choices['recompute']=choices['cache']=network,{}
    choices['certain']=(blank if direct else forced(x,y,data)),{}
    for label,scale in (('partial',1),('large',4)):
        key=scale,c.digest([x,y])
        if key not in partial_cache:
            partial_cache[key]=conventional(x,y,scale)
        choices[label]=partial_cache[key]
    counts=None
    if not direct:
        if loaded is None:
            counts=data
        else:
            n,old=loaded
            counts=old+signal(x[:2]+x[n:],y[:2]+y[n:])
            c.check(np.allclose(counts,data,rtol=1e-12,atol=1e-12),'incremental sums')
        actual=policy(p,counts)
        c.same(actual,network,'incremental model')
    choices['increment']=network,{}
    return choices,counts


@lru_cache(1024)
def compile_program(model):
    return q.build(json.loads(model)).dump()


def orientation(z,y):
    return [sum(abs((6-a if rev else a)-v) for a,v in zip(z,y,strict=True)) for rev in (0,1)]


def retention(arm,model,raw,n,errors,last,counts):
    if arm=='recompute' or n==last:
        return 0
    head=len(c.encode([model,raw,n,errors]))+1
    if arm=='increment' and counts is not None:
        head+=len(counts.transpose(2,0,1,3).astype('<f8').tobytes())
    return head


def failed(prev,cumulative,keep,peak):
    return bool(prev or cumulative>CAP or keep>LIMIT or peak>LIMIT)


def entry(arm,bill,chosen,x,y,goals,labels,last,state,counts,cost,miss):
    n=len(x)
    model,work=chosen
    raw=compile_program(c.encode(model))
    previous,seen,loss,size=state
    reuse=previous==model
    prefix=seen if reuse else 0
    v=orientation(q.lookup(model,x[prefix:]),y[prefix:])
    if reuse:
        v=[a+b for a,b in zip(v,loss,strict=True)]
    c.same(v,orientation(q.lookup(model,x),y),'cached losses')
    guess=q.lookup(model,goals)
    if v[1]<v[0]:
        guess=[6-a for a in guess]
    rec=dict(sha=c.digest(raw.encode()),errors=v,answers=guess)
    keep=retention(arm,model,raw,n,v,last,counts)
    c.check(all(type(t) is float and 0<=t<float('inf') for t in bill['fit']+bill['execute']) and
            type(bill['peak']) is int and bill['peak']>0,'observed clock')
    cpu,wall=[sum(col) for col in zip(bill['fit'],bill['execute'],strict=True)]
    expected=dict(cpu=cpu,wall=wall,fit=bill['fit'],execute=bill['execute'],peak=bill['peak'],
                  reused=reuse,read=size,write=keep,graph=len(raw),prefix_start=prefix,work=work)
    c.same(bill,expected,'service accounting')
    total=cost+cpu
    skip=failed(miss,total,keep,bill['peak'])
    score=sum(u==v for u,v in zip(guess,labels,strict=True))
    step=dict(n=n,rec=rec,bill=expected,cumulative=total,miss=skip,hits=0 if skip else score,
              prefix=c.digest([x,y]),inputs=c.digest(goals),charges=c.charges(x,21))
    next_state=(model,n,v,keep) if keep else (None,0,[0,0],0)
    return step,next_state,score


def reconstruct(root,g,kind,p,memorized):
    name=f'{g}-{kind}.json'
    tape=q.read(root/'buy'/'information'/name)[0]['tape']
    selection=q.read(root/'select'/'information'/name)[0]
    c.same(c.digest(tape),selection['tape'],'select inputs')
    x,y=tape['x'],tape['y']
    c.same(q.events(x,y),tape['events'],'events')
    c.same(c.charges(x,21),tape['bill'],'original bill')
    device,flag=host.material(g,kind)
    c.same(host.execute(device,x,flag),y,'host')
    actual,verify=q.read(root/'service'/name)
    result={}
    unpenalized=Counter()
    for branch,ns in SCENARIOS.items():
        saved={a:(None,0,[0,0],0) for a in ARMS}
        lists={a:[] for a in ARMS}
        old=None
        for n in ns:
            options,counts=choose(p,x[:n],y[:n],memorized,old)
            if counts is not None:
                old=n,counts
            if n in (16,32):
                lock=selection['locks'][str(n)]
                c.same(lock['prefix'],c.digest([x[:n],y[:n]]),'prefix')
                for label in ('cache','certain','partial','large'):
                    graph=lock['graphs']['live' if label=='cache' else label]
                    c.same(options[label][0],graph['model'],'selected comparator')
                    c.same(c.digest(compile_program(c.encode(graph['model'])).encode()),graph['sha'],'graph')
            words=tests(g,n)
            truth=host.execute(device,words,flag)
            for arm in ARMS:
                history=lists[arm]
                previous=history[-1] if history else dict(cumulative=0.,miss=False)
                bill=actual[branch][arm][len(history)]['bill']
                step,saved[arm],score=entry(arm,bill,options[arm],x[:n],y[:n],words,truth,ns[-1],
                                            saved[arm],counts,previous['cumulative'],previous['miss'])
                history.append(step)
                unpenalized[(branch,arm,n)]+=score
            c.check(lists['cache'][-1]['rec']==lists['increment'][-1]['rec']==
                    lists['recompute'][-1]['rec'],'cache identity')
        result[branch]=lists
    for arm in ARMS:
        c.same(result['32'][arm][0]['rec'],result['4'][arm][-1]['rec'],'fresh final')
    c.same(result,actual,'service record '+name)
    return result,verify,unpenalized


def comparisons(summary,cost):
    result={}
    for branch,ns in SCENARIOS.items():
        live=summary[branch+'-increment']
        for arm in ARMS:
            if arm=='increment':
                continue
            name=branch+'-'+arm
            benchmark=summary[name]
            pair=[(cost[g,branch,'increment'],cost[g,branch,arm]) for g in range(16)]
            result[name]=dict(
                savings_percent=round(100*(1-live['cpu']/benchmark['cpu']),5),
                faster_groups=sum(a<b for a,b in pair),
                saving_ten_groups=sum(a<=.9*b for a,b in pair),
                signed_extra_hits=[live[str(n)]-benchmark[str(n)] for n in ns])
    return result


def selftest():
    c.check(not failed(False,CAP,LIMIT,LIMIT),'inclusive caps')
    c.check(failed(False,CAP+1e-9,LIMIT,LIMIT),'cpu cap')
    c.check(failed(False,0.,LIMIT+1,0) and failed(False,0.,0,LIMIT+1),'storage caps')
    c.check(failed(True,0.,0,0),'latched failure')
    same=[0,[0]*21,[0]*21]
    raw=compile_program(c.encode(same))
    size=retention('cache',same,raw,4,[0,12],32,None)
    c.check(size==len(c.encode([same,raw,4,[0,12]]))+1,'cache bytes')
    c.check(retention('recompute',same,raw,4,[0,12],32,None)==0,'no cache')
    c.check(retention('increment',same,raw,4,[0,12],32,np.zeros((21,21,2,7)))==size+49392,
            'field bytes')


def run(root,report_path=None):
    selftest()
    directory=root/'service'
    stamp=q.read(directory/'key')
    source=q.read(root/'select'/'information'/'key')['files']
    for name in ('prefill/service.py','prefill/service.md'):
        source[name]=c.digest((host.ROOT/name).read_bytes())
    c.same(stamp,source,'service key')
    for f,h in stamp.items():
        path=(host.ROOT/f).resolve()
        c.check(path.is_relative_to(host.ROOT),'source scope')
        c.same(c.digest(path.read_bytes()),h,'source')
    setup=q.read(directory/'setup')
    c.check(len(setup)==2 and all(0<=z<float('inf') for z in setup),'setup')
    p=q.weights(root)
    stored={}
    summary=defaultdict(Counter)
    raw=defaultdict(Counter)
    details=defaultdict(Counter)
    cpu=Counter()
    verification=[0.,0.]
    commits=[]
    for g,k in product(range(16),host.KINDS):
        data,bill,original=reconstruct(root,g,k,p,stored)
        commits.append(c.digest(data))
        c.check(len(bill)==2 and all(0<=z<float('inf') for z in bill),'verification times')
        verification=[a+b for a,b in zip(verification,bill,strict=True)]
        for branch,ns in SCENARIOS.items():
            for arm in ARMS:
                tag=branch+'-'+arm
                row=summary[tag]
                detail=details[tag]
                first=True
                for event in data[branch][arm]:
                    n=event['n']
                    b=event['bill']
                    row[str(n)]+=event['hits']
                    row['missed']+=int(event['miss'])
                    for j in ('cpu','wall','reused','read','write','graph'):
                        row[j]+=b[j]
                    row['peak']=max(row['peak'],b['peak'])
                    row['state']=max(row['state'],b['write'])
                    cpu[g,branch,arm]+=b['cpu']
                    raw[tag][str(n)]+=original[branch,arm,n]
                    detail.update(b['work'])
                    detail['checked']+=1
                    detail['saved_prefix']+=b['prefix_start']
                    if event['miss'] and first:
                        first=False
                        detail['failed_streams']+=1
                        detail['first_miss_'+str(n)]+=1
                    detail['max_cpu']=max(detail['max_cpu'],event['cumulative'])
    report=dict(results=summary,setup=setup)
    if report_path is not None:
        c.same(q.read(report_path),report,'published totals')
    return dict(report=report,stamps=c.digest(stamp),streams=c.digest(commits),
                nominal=raw,work=details,comparisons=comparisons(summary,cpu),
                conventional_calls=len(stored),verification=verification)


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else host.ROOT/'prefill/.cache'
    path=Path(sys.argv[2]) if len(sys.argv)>2 else None
    print(c.encode(run(root,path)).decode())
