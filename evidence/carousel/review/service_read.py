"""Independent Pulse readback. No new observations or production imports."""
from collections import Counter
import json
from pathlib import Path
from struct import pack
import sys
import time
import numpy as np
if __package__:
    from . import sequence_read as s
else:
    import sequence_read as s

DATES=(16,20,24,32)
METHODS=('fresh','cache','increment','warm','erase','frozen')
check=s.ensure
digest=s.digest


def cap(m,limit):
    check(m['cpu']>=0 and m['wall']>=0 and m['kib']>0,'invalid meter')
    return m['cpu']<=limit and m['kib']<=524288


def physical(group,kind):
    if kind in s.NAMES[:2]:
        return np.asarray(s.BASE),s.NAMES.index(kind)
    rng=np.random.default_rng(group)
    return rng.integers(-1,2,(6,7)),int(rng.integers(7))


def labels(group,kind,words):
    table,display=physical(group,kind)
    motion=np.vstack((np.zeros(6,int),table.T))
    cols=np.asarray(words).T
    old=np.arange(0,12,2)
    blocked=False
    for col in cols[:-1]:
        new=(old+np.where(blocked,0,motion[col]))%13
        overlap=(new[:,:,None]==new[:,None,:]).sum(-1)>1
        old=np.where(overlap,old,new) if kind=='Yield' else new
        blocked=overlap&np.logical_not(blocked) if kind=='Dwell' else False
    return ((((old-cols[-1,:,None])%13)<4).sum(1)+display)%7


def evidence(tape):
    g=tape['g']
    rng=np.random.default_rng([824612,1,g-1046400])
    x=[[0]*6,[0,0,0,0,0,9]]
    for j in range(30):
        p=int(rng.integers(13))
        active=int(rng.integers(1,6))
        x.append([0]*(5-active)+[j%7+1]*active+[p])
    y=labels(g,tape['k'],x).tolist()
    check(tape['x']==x and tape['y']==y and tape['sha']==digest([x,y]),'Pulse')
    check([tape[k] for k in ('moves','resets','replies','broadcasts','sites','extra_moves')]==[256,32,32,160,32,0],'actions')
    check(tape['ok']==cap(tape['cost'],5),'buyer')
    rng=np.random.default_rng([531274,g])
    goals=[np.column_stack((rng.integers(8,size=(128,n)),rng.integers(13,size=128)))for n in (8,11)]
    return x,y,goals,np.concatenate([labels(g,tape['k'],u) for u in goals])


def execute(raw,orders):
    # Vectorize over independent reset words. A write is visible next tick.
    data=json.loads(raw)
    state=data['initial']
    ticks=np.array(orders,dtype=int).T
    ticks[-2]+=8*ticks[-1]
    nodes=data['nodes']
    for word in ticks[:-1]:
        after=list(state)
        values=[]
        for op,*args in nodes:
            if op=='input':y=word
            elif op=='constant':y=args[0]
            elif op=='read':y=state[args[0]]
            elif op=='write':
                after[args[0]]=values[args[1]]
                y=None
            elif op=='compare':y=values[args[0]]==values[args[1]]
            elif op=='select':y=np.where(*(values[j] for j in args))
            elif op=='combine':y=values[args[0]]+values[args[1]]
            elif op=='gather':
                index=values[args[0]]
                check(np.all(index>=0),'gather')
                y=np.asarray(args[1])[index]
            else:raise ValueError(op)
            values.append(y)
        state=after
    return np.asarray(values[data['out']],dtype='u1')


def votes(z,y):
    return np.stack([((z+i)%7==y).sum(1) for i in range(7)],axis=1)


def choose(raw,tally,y,theta):
    heads=tally.argmax(1)
    forecast=(raw+heads[:,None])%7
    f=s.features(forecast,y)
    gain=(f@theta['joint'])[31:,0]
    slot=int(np.argmax(np.r_[0.,np.round(gain,12)]))
    return 30+slot if slot else 0


def next_choice(policy,state,fresh,tally,z,y,literal):
    # State fields are the earlier released selector and all raw and count
    # information explicitly retained by the method. No later inputs.
    prev,prior,sums,j,h=state
    n=len(y)
    if policy=='frozen' and prev:
        return j,'body',0
    if literal:
        return 0,'literal',0
    first=prev if prior is not None else 0
    if first:
        check(np.array_equal(prior,z[:,:first]),'stored raw')
    if sums is not None:
        check(np.array_equal(sums+votes(z[:,first:],y[first:]),tally),'increment')
        if policy in ('warm','erase'):
            offset=h if policy=='warm' else int(sums[0].argmax())
            if np.all((z[j,first:]+offset)%7==y[first:]):
                return j,'matches',n-first
    return fresh,None,n-first


def memory(policy,n,raw,counts,selector,offset,fixed):
    saved=policy in ('warm','frozen')
    persistent=policy in ('cache','increment','warm','erase') and raw is not None
    incremental=persistent and policy!='cache'
    j=selector if saved else 0
    h=offset if policy=='warm' and persistent else 0
    z=raw if persistent else None
    t=counts if incremental else None
    payload=pack('<BBH',n,h,j)
    if z is not None:payload+=z.astype('i1').tobytes()
    if t is not None:payload+=t.astype('<i4').tobytes()
    return (n,z,t,j,h),digest(payload),fixed+len(payload)


def score(raw_results,query,replies,goal_raw,truth,ok,sha):
    heads=[int(((raw_results+i)%7==replies).sum()) for i in range(7)]
    best=heads.index(max(heads))
    prediction=(goal_raw+best)%7
    quality=(prediction==truth).reshape(2,128).sum(1).tolist()
    return dict(artifact=sha,prefix=digest([query,replies]),hits=heads,head=best,feature=digest(goal_raw.tobytes()),
                prediction=prediction.tobytes().hex(),strata=quality,q=sum(quality)/256 if ok else 0.,ok=ok)


def unit(kernel,theta,tape,anchor,ref,service):
    x,y,pages,truth=evidence(tape)
    motion=anchor['spec'][1]
    initial=s.add(anchor['cost'],service['prior'])
    check(service['initial']==initial and service['anchor']==anchor['sha'],'acquisition')
    check(anchor['prefix']==digest([x[:16],y[:16]]) and ref['upstream']==anchor['sha'],'bound table')
    storage=451*2+sum(a.nbytes for a in theta.values())+len(json.dumps(motion,separators=(',',':')).encode())
    states={k:(0,None,None,0,0) for k in METHODS}
    cumulative={k:[] for k in METHODS}
    active={}
    skip_rows=[]
    check(set(service['steps'])==set(map(str,DATES)),'deadlines')
    last=0
    for n in DATES:
        xs,ys=x[:n],y[:n]
        full=kernel(motion,s.MOTION,xs)
        new=kernel(motion,s.MOTION,xs[last:])
        check(np.array_equal(full[:,last:],new),'new column')
        counts=votes(full,np.asarray(ys))
        literal=(ys[0]-2)%7<=1 and labels(0,'Keep',xs).tolist()==[(v-ys[0]+2)%7 for v in ys]
        if literal:check(motion==s.BASE,'protected table')
        choice=0 if literal else choose(full,counts,np.asarray(ys),theta)
        row=service['steps'][str(n)]
        check(set(row)==set(METHODS),'policy roster')
        for k in METHODS:
            item=row[k]
            j,skip,number=next_choice(k,states[k],choice,counts,full,np.asarray(ys),literal)
            if skip=='matches':
                skip_rows.append([k,tape['g'],tape['k'],n,j,choice])
            states[k],seal,size=memory(k,n,None if literal else full,counts,j,int(counts[j].argmax()),storage)
            work=dict(index=j,skip=skip,recomputed=number,seal=seal,retained=size)
            check(item['work']==work,'retention')
            if j not in active:
                artifact=s.graph([v for v in s.MENU[j] if v],motion)
                # Only held evaluation is memoized here, never used for selection.
                goal=np.concatenate([execute(artifact['raw'],words) for words in pages])
                active[j]=artifact,goal
            artifact,goal=active[j]
            paid=execute(artifact['raw'],xs)
            check(np.array_equal(paid,full[j]),'released graph')
            charge=s.add(initial,item['body']) if last==0 else item['body']
            fee=item['score']['fee']
            cumulative[k].extend((charge,fee))
            total=s.add(*cumulative[k])
            check(item['cumulative']==total and item['charge']==charge,'cost')
            good=bool(tape['ok'] and cap(s.add(charge,fee),5) and cap(total,20))
            expect=score(paid,xs,ys,goal,truth,good,artifact['sha'])
            check(all(item['score'][q]==v for q,v in expect.items()),'outcome')
            if n==16:
                check(artifact['raw']==ref['raw'],'original release')
            if k in ('cache','increment'):
                check(j==choice and expect['artifact']==row['fresh']['score']['artifact'],'cache equality')
        last=n
    release=service['steps']['32']['fresh']
    bill=s.add(initial,release['body'],release['score']['fee'])
    check(service['final']==bill and service['single_ok']==(tape['ok'] and cap(bill,5)),'single request')
    return skip_rows


def collect(rows,buy):
    summary={}
    single=sum(a['final']['cpu'] for a in rows)
    initial=sum(a['initial']['cpu'] for a in rows)
    for policy in METHODS:
        by_deadline={}
        all_cost=[]
        counts=Counter()
        stamps=Counter()
        seconds=Counter()
        costly=[]
        for n in DATES:
            by_law=Counter()
            prefix_cpu=0.
            for a in rows:
                line=a['steps'][str(n)]
                v=line[policy]
                z=v['score']
                counts[v['work']['skip'] or 'rank']+=1
                counts['columns']+=v['work']['recomputed']
                counts['graph_diff']+=int(z['artifact']!=line['fresh']['score']['artifact'])
                counts['prediction_diff']+=int(z['prediction']!=line['fresh']['score']['prediction'])
                counts['late']+=int(not z['ok'])
                counts['max_retained']=max(counts['max_retained'],v['work']['retained'])
                prefix_cpu+=v['cumulative']['cpu']
                costly.append(v['charge']['cpu']+z['fee']['cpu'])
                by_law[a['k']]+=int(z['q']*256)
                for stage,bill in [('body',v['body']),('head',z['fee']),('judge',z['execution'])]:
                    seconds[stage]+=bill['cpu']
                stamps['max_kib']=max(stamps['max_kib'],v['cumulative']['kib'])
                if n==32:
                    all_cost.append(v['cumulative']['cpu'])
                    stamps['sum_wall']+=v['cumulative']['wall']
            by_deadline[n]=dict(cpu=prefix_cpu,hits=by_law)
        summary[policy]=dict(work=counts,cpu=dict(seconds,total=sum(all_cost),peak_call=max(costly),
                                      per_group=[sum(all_cost[i:i+5]) for i in range(0,len(all_cost),5)]),
                             timings=stamps,deadlines=by_deadline)
    full=summary['fresh']['cpu']['total']
    for item in summary.values():
        item['relief_vs_fresh']=1-item['cpu']['total']/full
    revised=summary['warm']
    pairs={}
    for m,v in summary.items():
        if m=='warm':continue
        deltas=[revised['deadlines'][n]['hits'][k]-v['deadlines'][n]['hits'][k] for n in DATES for k in s.NAMES]
        pairs[m]=dict(warm_cpu_saved=1-revised['cpu']['total']/v['cpu']['total'],
                      worst_warm_quality_change=min(deltas)/2048,
                      best_warm_quality_change=max(deltas)/2048)
    return dict(methods=summary,warm_vs=pairs,requests=len(rows)*len(METHODS)*len(DATES),setup_cpu=initial,
                buyer_cpu=sum(t['cost']['cpu'] for t in buy),single_cpu=single,
                single_late=sum(not t['single_ok'] for t in rows),
                startup_max_saving_vs_fresh=1-initial/full,denominator_per_law=2048)


def run(root,folder,kernel):
    states=[s.matched(root,folder,i) for i in range(8)]
    data=[s.unpack(root,file) for file in ('buy-pulse','challenge-pulse','contact-pulse','service')]
    expected=[(g,k) for g in range(1046400,1046408) for k in s.NAMES]
    check(all([(a['g'],a['k']) for a in d]==expected for d in data),'roster')
    matched=[]
    for i,(t,a,c,r) in enumerate(zip(*data)):
        check(len({row['sha'] for row in (t,a,c,r)})==1,'join')
        matched+=unit(kernel,states[i//5],t,a['arms']['medoid'],c['arms']['learned'],r)
    return dict(collect(data[3],data[0]),matches=matched)


if __name__=='__main__':
    start=time.process_time()
    root=Path(sys.argv[2] if len(sys.argv)>2 else 'carousel')
    folder=Path(sys.argv[3] if len(sys.argv)>3 else 'work/.cache/carousel/training')
    print(json.dumps(run(root,folder,s.engine(sys.argv[1])),sort_keys=True,separators=(',',':')))
    print('Service readback CPU seconds',time.process_time()-start,file=sys.stderr)
