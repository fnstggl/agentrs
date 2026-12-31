"""Independent runoff panel reader. The archived hypotheses are inputs."""
from collections import Counter,defaultdict
from itertools import permutations,product
from fractions import Fraction
from pathlib import Path
from random import Random
import base64
import json
import lzma
import math
import sys

import numpy as np

if __package__:
    from . import check_flows as f
else:
    import check_flows as f

check,near=f.check,f.near
BUYERS=('uniform','coverage','variance')
TAGS=('mass','local','library','fixed','single','random','one','three','reverse','joint')
STAGES=((16,16),(16,32),(32,32))
PHASES=('buy','lock','grade')


def read(root):
    folder=root/'paired'
    index=json.loads((folder/'manifest.json').read_bytes())
    pieces=[]
    for i,h in enumerate(index['pieces']):
        data=(folder/f'{i}.xz.b64').read_bytes()
        check(f.sha(data)==h,'compressed part')
        pieces.append(base64.b64decode(data))
    raw=lzma.decompress(b''.join(pieces))
    data=json.loads(raw)
    check(len(raw)==index['size'] and f.sha(raw)==index['sha'] and f.canonical(data)==raw,'archive')
    check(set(data)=={f'{i:03}.{p}' for i,p in product(range(120),PHASES)}
          and index['files']==len(data),'members')
    return index['sha'],data


def valid(model):
    check(model==f.topology(model) and model[0]!='Flip','candidate grammar')
    if model[2]:
        check(model[2]==sorted(model[2]),'source order')


def packed(x):
    n=np.asarray(list(map(len,x)))
    a=np.zeros((max(n),len(n)),dtype=np.int16)
    for j,line in enumerate(x):
        a[:len(line),j]=line
    return a,n


def paths(models,x):
    # Vectorized conservation law across hypotheses, lines and storage units.
    r,b=len(models),len(x)
    cap=np.zeros((r,1,8),dtype=np.int16)
    dest=np.full((r,8),-1,dtype=np.int16)
    lag=np.zeros((r,1,1),bool)
    for i,m in enumerate(models):
        k,c,p=f.topology(m)
        if k=='Local':
            cap[i]=4
        if c:
            cap[i]=c
            for v,u in p:
                dest[i,v]=u
        lag[i]=k=='Transit'
    water=np.zeros((r,b,8),np.int16)
    queue=np.zeros_like(water)
    net=np.zeros((r,b),np.int16)
    a,n=packed(x)
    hist=[]
    for tokens in a:
        site=tokens//18
        vol=(tokens//2)%9
        dry=tokens%2
        dec=(water>0)*dry[None,:,None]
        net+=vol-dec.sum(2)
        water-=dec
        water[:,np.arange(b),site]+=vol
        extra=(water-cap).clip(min=0)
        target=dest[:,site]
        transfer=extra.sum(2)[:,:,None]*(np.arange(8)==target[:,:,None])
        water=np.minimum(cap,water+queue+np.where(lag,0,transfer))
        queue=lag*transfer
        hist.append(net-water.sum(2)-queue.sum(2))
    z=np.stack(hist,axis=2)
    return np.ascontiguousarray(z[:,np.arange(b),n-1]),z


def machine(raw,x):
    # Topology and static limits are checked before evaluating the byte stream.
    vm=f.Interpreter(raw)
    ops=[(op,(a[0],np.array(a[1],dtype=np.int64)) if op=='gather' else a) for op,a in vm.ops]
    state=[np.full(len(x),v,np.int64) for v in vm.start]
    all_rows=[]
    for tokens in packed(x)[0]:
        v=[]
        pending=state.copy()
        for op,a in ops:
            if op=='input':
                z=tokens.astype(np.int64)
            elif op=='read':
                z=state[a[0]]
            elif op=='write':
                pending[a[0]]=v[a[1]]
                z=None
            elif op=='gather':
                z=a[1][v[a[0]]]
            else:
                z=v[a[0]]+v[a[1]]
            v.append(z)
        state=pending
        all_rows.append(v[vm.out])
    return np.stack(all_rows,axis=1)


def profile(v,y):
    dot=math.fsum(m*x for m,x in zip(v,y,strict=True))
    scale=dot/max(1,sum(m*m for m in v))
    gain=math.copysign(min(1.15,max(.85,abs(scale))),scale)
    return math.fsum((m*gain-x)**2 for m,x in zip(v,y,strict=True))


def efforts(info,n,buy,bill):
    menus=3360
    tested=2+menus*(4*25+1)
    profiles=0
    if not buy:
        tested+=menus*(2+8*25+1+12*25+1)+64*(6*625+1)+len(TAGS)
        profiles=5*menus+64
    check(info['words']==n and info['features']==3202 and info['tested']==tested
          and info['profile_rows']==profiles,'candidate work')
    bill['acquisition' if buy else 'solver']+=tested


def rank(pred):
    # Independent dispersion arithmetic, then the stored runtime's float convention.
    def variance(row):
        center=math.fsum(row)/len(row)
        return math.fsum((z-center)**2 for z in row)/len(row)
    exact=[variance(values) for values in pred.T]
    spread=((pred-pred.mean(axis=0))**2).mean(axis=0)
    a=sorted(range(len(exact)),key=lambda i:-exact[i])[:2]
    b=sorted(range(len(exact)),key=lambda i:-spread[i])[:2]
    for i,j in zip(a,b):
        near(exact[i],exact[j])
    return a,b,spread


def exact_order(z,y):
    # Every observation is an exact binary64 rational. Eliminate all denominators
    # before summing squares, including those of the through-zero slopes.
    readings=list(map(Fraction,y))
    slopes=[]
    n=len(y)
    for row in z[:,:n].tolist():
        scale=sum(v*v for v in row)
        if scale:
            a=sum(v*t for v,t in zip(row,readings,strict=True))/scale
            a=max(-Fraction(23,20),min(Fraction(23,20),a))
        else:
            a=Fraction(1)
        slopes.append(a)
    size=len(slopes)
    unit=math.lcm(*(a.denominator for a in slopes))
    coeff=[int(a*unit) for a in slopes]
    scores=[]
    for values in z[:,n:].T.tolist():
        known=[m*v for m,v in zip(coeff,values,strict=True)]
        scores.append(size*sum(v*v for v in known)-sum(known)**2)
    order=sorted(range(len(scores)),key=lambda i:-scores[i])[:2]
    return order,scores


def event_check(log,x,y,menu,total):
    n=len(x)
    efforts(log,n,True,total)
    check(f.sha(menu)==log['menu'],'offer generator')
    models=log['models']
    check(len(models)==34 and f.sha(models)==log['commit'],'models commitment')
    check(models[:2]==[['Keep',[],[]],['Local',[],[]]],'buyer controls')
    for v in models:
        valid(v)
    check(len({f.sha((law,p)) for law,cap,p in models})==34,'distinct matchings')
    z=paths(models,x+menu)[0]
    v=np.ascontiguousarray(z[:,:n],dtype=float)
    costs=[profile(r,y) for r in z[2:,:n].tolist()]
    check(all(a<=b+1e-8 for a,b in zip(costs,costs[1:])),'shortlist sequence')
    slopes=np.clip((v@np.asarray(y))/np.maximum(1,(v*v).sum(axis=1)),-1.15,1.15)
    slopes[~v.any(axis=1)]=1.
    for a,b in zip(slopes,z[:,:n].tolist(),strict=True):
        near(a,f.fit(b,y))
    table=z[:,n:]*slopes[:,None]
    check(f.sha(table.tolist())==log['forecast'],'all signed forecasts')
    independent,selected,spread=rank(table)
    check(selected==log['indices'],'active pair')
    check(log['selected']==table[:,selected].tolist(),'visible forecasts')
    for i,v in zip(selected,log['values'],strict=True):
        near(float(spread[i]),v)
    rational,nums=exact_order(z,y)
    changed=[nums[i] for i in selected]!=[nums[i] for i in rational]
    total.update(offers=len(menu),forecast_values=table.size,visible_models=len(models),
                 variance_batches=1,fsum_reordered=int(independent!=selected),
                 fsum_set_changes=int(set(independent)!=set(selected)),
                 exact_reordered=int(rational!=selected),exact_set_changes=int(set(rational)!=set(selected)),
                 exact_unequal_spreads=int(changed))
    return [menu[i] for i in selected]


def tape(row,ix,total):
    g,k,p=ix
    x,y=row['x'],row['y']
    check(x[:2]==[[4],[22]] and len(x)==len(y)==32 and f.bill(x)==row['bill'],'purchases')
    check(len(row['events'])==(11 if p=='variance' else 0),'batch count')
    total.update(row['bill'])
    total['duplicates']+=32-len(set(map(tuple,x)))
    rng=Random(78817)
    def random_line():
        return [rng.randrange(144) for _ in range(6)]
    if p=='uniform':
        check(x[2:]==[random_line() for _ in range(30)],'uniform schedule')
    else:
        check(x[2:10]==[f.solo(i) for i in range(8)],'homogeneous lines')
        if p=='coverage':
            menu=[]
            for t in range(7):
                order=[0]+[1+((j-t)%7) for j in range(7)]
                menu.extend(f.alternate(order[i],order[-1-i]) for i in range(4))
            check(len({tuple(sorted(m[:2])) for m in menu})==28 and x[10:]==menu[:22],'pair coverage')
        else:
            for n,log in zip(range(10,32,2),row['events'],strict=True):
                menu=[f.alternate(i,j) for i,j in permutations(range(8),2)]
                menu.extend(random_line() for _ in range(72))
                check(x[n:n+2]==event_check(log,x[:n],y[:n],menu,total),'chosen lines')
    model,gain=f.draw(g,k)
    check(f.canonical(f.measurements(model,gain,g,x))==f.canonical(y),'all noisy readings')


def selection(group,z,x,y,n,total):
    detail=group['bill']
    models=group['models']
    efforts(detail,n,False,total)
    check(group['prefix']==f.sha([x[:n],y[:n]]) and len(bytes.fromhex(detail['order']))==32,'lock')
    cost=detail['selected_cost']
    for tag,value in zip(TAGS,cost,strict=True):
        alt=profile(z[tag][:n],y[:n])
        check(abs(alt-value)<1e-8,'represented profile cost')
    first=min(range(len(cost)),key=cost.__getitem__)
    check(TAGS[first]==detail['choice'] and models['pooled']==models[TAGS[first]],'pool selection')
    check(models['mass']==['Keep',[],[]] and models['local']==['Local',[],[]],'controls')
    check(models['library']==models['mass' if cost[0]<=cost[1] else 'local'],'library')
    check(models['fixed'][1]==[4]*8,'fixed capacities')
    check(cost[5]<=cost[4]+1e-8 and cost[7]<=cost[6]+1e-8 and cost[9]<=min(cost[3:9])+1e-8,'improvement')
    total['tied_profiles']+=sum(abs(value-cost[first])<1e-8 for value in cost)>1
    total['profile_costs']+=len(cost)


def grade_one(record,z,y,n,gain,mean,total):
    feature=z[:n]
    exact=f.fit(feature,y[:n])
    estimate=record['gain']
    near(estimate,exact)
    near(record['delta'],abs(estimate-gain))
    # Stored binary64 gain reconstructs the precise digest independent of dot order.
    pred=[v*estimate for v in z[32:]]
    check(f.sha(pred)==record['predictions'],'predicted mean digest')
    for field,counts,target in [('seen',feature,y[:n]),('score',z[32:],mean)]:
        successes,loss=f.score(counts,exact,target)
        check(successes==record[field][0],'success count')
        check(abs(loss-record[field][1])<1e-8,'absolute error')
    total.update(fits=1,unidentified=int(not any(feature)),clamped=int(abs(estimate)==1.15))
    total['max_gain_discrepancy']=max(total['max_gain_discrepancy'],abs(estimate-exact))


def assess(row,locks,grades,ix,total,out):
    g,k,p=ix
    spec,gain=f.draw(g,k)
    x,y=row['x'],row['y']
    q=f.goals(g)
    mean=[gain*f.trace(spec,v)[-1] for v in q]
    check(grades['truth']==f.sha(mean) and set(locks)==set(grades['steps'])=={'16','32'},'targets')
    check(len(set(map(tuple,q)))==128,'unique histories')
    words=x+q
    # One forward calculation per distinct byte sequence within a case.
    all_models={}
    groups={}
    for key,lock in locks.items():
        models=lock['models']
        check(set(models)==set(lock['sha'])==set(TAGS+('pooled',)),'locks')
        for m in models.values():
            valid(m)
        models=dict(models,oracle=f.topology(spec))
        check(set(models)==set(grades['steps'][key]),'arm coverage')
        groups[key]={}
        for tag,model in models.items():
            raw=f.assemble(model)
            digest=f.sha(raw)
            rec=grades['steps'][key][tag]
            check(digest==rec['sha'] and len(raw)==rec['size'],'graph receipt')
            check(tag=='oracle' or lock['sha'][tag]==digest,'locked bytes')
            groups[key][tag]=raw
            all_models[raw]=model
            total['exports']+=1
    counts,trajectories=paths(all_models.values(),words)
    usable=np.arange(trajectories.shape[2])<np.asarray(list(map(len,words)))[:,None]
    features={}
    for j,raw in enumerate(all_models):
        actual=machine(raw,words)
        check(np.array_equal(trajectories[j][usable],actual[usable]),'all observed steps')
        features[raw]=counts[j].tolist()
        total.update(local_graphs=1,step_counts=int(usable.sum()))
    for key,graph in groups.items():
        z={t:features[v] for t,v in graph.items()}
        selection(locks[key],z,x,y,int(key),total)
        for tag,v in z.items():
            rec=grades['steps'][key][tag]
            caps=('16','32') if key=='16' else ('32',)
            check(rec['counts']==f.sha(v) and set(rec['fits'])==set(caps),'terminal count digest')
            for deadline in caps:
                saved=rec['fits'][deadline]
                grade_one(saved,v,y,int(deadline),gain,mean,total)
                out[p,k,tag,int(key),int(deadline)].append(saved['score'][0])


def member(index,i,key,phase):
    record=index[f'{i:03}.{phase}']
    check(record['ix']==list(key) and record['sha']==f.sha(record['data']),'provenance')
    check(math.isfinite(record['cpu']) and math.isfinite(record['wall'])
          and min(record['cpu'],record['wall'])>=0 and record['peak']>0,'resource fields')
    return record['data']


def run(root):
    archive,index=read(root)
    totals=Counter()
    out=defaultdict(list)
    ties=[]
    for i,(g,p,k) in enumerate(product(range(82100,82108),BUYERS,f.KINDS)):
        key=g,k,p
        data,locks,grades=[member(index,i,key,s) for s in PHASES]
        before=totals['exact_set_changes']
        tape(data,key,totals)
        delta=totals['exact_set_changes']-before
        if delta:
            ties.append([g,k,delta])
        assess(data,locks,grades,key,totals,out)
    check(len(out)==3*5*12*3 and all(len(z)==8 for z in out.values()),'summary')
    compact={}
    for p,k,tag in product(BUYERS,f.KINDS,('pooled','oracle')):
        compact['/'.join((p,k,tag))]=[sum(out[p,k,tag,h,n]) for h,n in STAGES]
    return dict(archive=archive,work=totals,exact_tie_groups=ties,acceptable=compact,all_counts=f.sha([[*k,v] for k,v in sorted(out.items())]))


if __name__=='__main__':
    print(f.canonical(run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('runoff'))).decode())
