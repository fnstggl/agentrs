"""Independent replay of delayed and neutral allocation controls on archived observations."""
from collections import Counter
from io import BytesIO
from itertools import product
from math import log,pi
from pathlib import Path
from random import Random
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F

from allot.review import check_orders as a, check_policy as buyer, check_profiles as scoring
from allot.review import check_locked as locked, check_written as emitted
from aliases.review.reference import canonical,check,sha

ROOT=Path(a.__file__).resolve().parents[1]
ARMS=('early','frozen','advance','neutral','repeat','suppress','exchange','fresh','long','restore')
STATIC=[[[int(j==t) for j in range(8)] for t in row] for row in [(0,0),*product(range(1,8),repeat=2)]]
PAT=np.array(list(product((0,1),repeat=3)))


def schedule(late):
    rng=Random(190443)
    x=list(a.OPEN)
    for n in range(2,32):
        vals=[]
        while len(vals)<4:
            t=rng.randrange(256)
            if t not in vals:
                vals.append(t)
        fixed=[vals[0]]*6
        series=[vals[i] for i in (1,2,2,3,3,3)]
        x.append([series,fixed] if late and n>=24 else [fixed,series])
    return x


def paid(tape,late):
    x,y=a.evidence(tape,'late' if late else 'neutral')
    check(x==schedule(late) and tape['data']['events']==[] and
          tape['data']['work']==dict(submitted=32),'fixed probe design')
    k=tape['k']
    s=a.site(tape['g'],k)
    counts=buyer.decode(k,s['v'],buyer.columns(x,False))
    check(counts==a.count(k,s['v'],x),'physical interpretation')
    return x,y


def branch(name,x,y,other,twin):
    if name=='neutral':
        return other
    if name=='exchange':
        return x,[*y[:24],*twin[1][24:]]
    if name=='repeat':
        return x[:16]*2,y[:16]*2
    n=16 if name in ('frozen','early') else 24 if name=='suppress' else 32
    return x[:n],y[:n]


def prefit(values):
    z=np.array(values)*(-1 if values[0]<0 else 1)
    candidates=[]
    for scale in np.linspace(2.,3.,101):
        codes=np.clip(np.rint((z-z[0])/scale),0,6)
        codes[0]=0
        codes[1]=min(codes[1],1)
        diff=z-scale*codes
        candidates.append((float(np.mean((diff-diff.mean())**2)),codes))
    chosen=min(candidates,key=lambda z:z[0])[1]
    u,v=chosen-chosen.mean(),z-z.mean()
    b=(np.dot(u,v)+.25)/(np.dot(u,u)+.1)
    intercept=z.mean()-b*chosen.mean()
    return z,intercept,float(np.clip(b,2.,3.))


def evidence(x,y,repeat):
    if repeat:
        check(x==x[:16]*2 and y==y[:16]*2,'replay values')
        x,y=x[:16],y[:16]
    z,intercept,slope=prefit(y)
    ids=[]
    p=[]
    logmass=np.zeros(2)
    for pos,(col,row) in enumerate(buyer.columns(x,False)[1:],1):
        if pos==1:
            counts=np.array([PAT[:,0],PAT[:,0]])
        else:
            sizes=np.array([n for i,j,n in row])
            check(sizes.tolist()==[1,2,3],'placement')
            counts=np.array([PAT@sizes,(PAT.cumprod(1) if col else PAT)@sizes])
        patterns=[(255-u)+(v<<8) for u,v,_ in row]
        ids.append([*patterns,*([patterns[-1]]*(3-len(patterns)))])
        likelihood=np.exp(np.maximum(-48,-.5*((z[pos]-intercept-slope*counts.astype('i2'))/.28)**2))
        p.append(likelihood/likelihood.sum(1,keepdims=True))
        logmass+=np.log(likelihood.mean(1))
    record=dict(meter=[intercept,slope],entries=len(ids)*16,generic=0,
                mass=(logmass*(1+int(repeat))).tolist())
    seq=ids*(1+int(repeat))
    bits=np.array([[[1 if u>>b&1 else -1 for b in range(16)] for u in row] for row in seq],dtype='f4')
    prob=np.stack(p*(1+int(repeat)),axis=1).astype('f4')
    return bits,prob,record


def static(x,y):
    costs=scoring.score(y,buyer.static(x))
    winner=int(np.argmin(costs[1:]))+1
    limit=1.5 if len(x)<=16 else 2.5
    if costs[0]<=limit:
        return dict(kind='Aligned' if y[0]>=0 else 'Reverse',v=STATIC[0])
    if costs[winner]<=limit:
        return dict(kind='Binding',v=STATIC[winner])
    return None


def read_weights(cache):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    bundle=torch.load(cache/'ep/trained-10000-6.pt',map_location='cpu',weights_only=True)
    params=bundle['net']
    token=sha(b''.join(v.numpy().astype('<f4').tobytes() for v in params.values()))
    check(token==json.loads((ROOT/'ep-trained-10000.json').read_text())['final']==
          bundle['report']['steps'][-1],'fit checkpoint')
    check(np.array_equal(params['patterns'].numpy(),PAT),'binary order')
    return params,token


def posterior(x,tau,eta):
    design=x.transpose(1,2)
    precision=design@(x*tau.unsqueeze(2))+torch.eye(16,dtype=x.dtype)
    covariance=torch.linalg.inv(precision)
    return (covariance@(design@eta.unsqueeze(2))).squeeze(-1),covariance


@torch.no_grad()
def sweep(loaded,z,p,steps,initial):
    weights,key=loaded
    x=torch.tensor(z,dtype=torch.float64).reshape(1,-1,16)/4.
    probs=torch.tensor(p[None],dtype=torch.float64).clamp_min(1e-24).log()
    tau,eta=(torch.zeros(x.shape[:2],dtype=torch.float64) for _ in range(2))
    if initial is not None:
        for data,old in zip((tau,eta),initial,strict=True):
            check(old.shape==(1,45) and old.dtype==np.float64,'prefix shape')
            data[:,:45]=torch.from_numpy(old)
    paths=[]
    patterns=weights['patterns']
    avg,var=posterior(x,tau,eta)
    for step in range(steps):
        local=(x@avg.unsqueeze(-1)).squeeze(-1)
        proj=((x@var)*x).sum(2).clamp_min(1e-10)
        gap=(1-tau*proj).clamp_min(1e-8)
        sd=torch.sqrt(proj/gap)
        center=((local-proj*eta)/gap/sd).clamp(-14,14)
        yes=torch.special.log_ndtr(center)
        no=torch.special.log_ndtr(-center)
        ratio=(yes-no).reshape(1,-1,3)
        weights8=torch.softmax(probs+ratio@patterns.T,-1)
        q=(weights8@patterns).reshape_as(local)
        normal=-.5*center.square()-.5*log(2*pi)
        shift=q*torch.exp(normal-yes)-(1-q)*torch.exp(normal-no)
        reduce=(shift*(shift+center)).clamp(0,.97)
        factors=torch.stack((abs(center),sd,abs(shift),shift*center,reduce,
                            2*abs(q-.5),proj*tau,abs(local),torch.full_like(sd,step/steps)),-1)
        for j in ('0','2'):
            name='transform.'+j
            factors=torch.tanh(F.linear(factors,weights[name+'.weight'],weights[name+'.bias']))
        precision,linear=torch.exp(.7*factors).unbind(-1)
        tau=.5*(tau+(reduce/((1-reduce)*sd.square()))*precision)
        eta=.5*(eta+((shift+center*reduce)/((1-reduce)*sd))*linear)
        avg,var=posterior(x,tau,eta)
        paths.append(avg)
    arrays=tau.numpy(),eta.numpy()
    mean=avg[0].numpy()
    w=np.rint(60*mean/max(abs(mean).max(),1.e-8)).astype(int).reshape(2,8).tolist()
    record=dict(steps=steps,adjust=True,params=key,mean=mean.tolist(),
                cov=sha(var[0].numpy().tobytes()),trajectory=sha(torch.stack(paths).numpy().tobytes()),
                retained=sha(b''.join(v.tobytes() for v in arrays)))
    return w,record,arrays


def snapshot(arrays,row,cache):
    f=BytesIO()
    written={str(i)+str(j):v for i,q in enumerate(arrays) for j,v in enumerate(q)}
    np.savez(f,**written)
    data=f.getvalue()
    check(sha(data)==row['sha'] and len(data)==row['size'],'snapshot identity')
    path=cache/'snapshots'/row['sha']
    if path.is_file():
        check(path.read_bytes()==data,'snapshot bytes')
    with np.load(BytesIO(data),allow_pickle=False) as stored:
        return [[stored[f'{i}{j}'] for j in range(2)] for i in range(2)]


def verify_fit(name,row,inputs,loaded,saved):
    x,y=inputs
    early=name=='early'
    old=name not in ('early','fresh','long')
    given=row['branches'][name]
    check(given['evidence']==sha([x,y]) and given['parent']==(row['sha'] if old else None),'lineage')
    z,prob,meta=evidence(x,y,name=='repeat')
    choice=int(np.argmax(meta['mass']))
    check(meta==given['info'] and choice==given['choice'],'mass')
    vectors=[]
    arrays=[]
    for i in range(2):
        w,profile,site=sweep(loaded,z,prob[i],12 if name=='long' else 6,saved[i] if old else None)
        check(given['profiles'][i]==profile,f'path {name} rule {i}')
        vectors.append(w)
        arrays.append(site)
    if name in ('early','repeat','neutral','suppress'):
        check(choice==0 and given['profiles'][0]==given['profiles'][1],'indistinguishable rules')
    provisional=static(x,y)
    expected=provisional or dict(kind='induced',v=vectors[choice],edit='none',
                                rule=list(tuple(emitted.KNOWN)[choice]))
    actual=given['model']
    check(expected=={k:t for k,t in actual.items() if k not in ('bytes','ops','cells','sha')},
          f'decision {name} {expected} {actual}')
    return arrays


def same_fit(q,r):
    def body(z):
        return {k:v for k,v in z.items() if k!='cost'}
    check(body(q)==body(r),'paired branch equality')


def split_at(u,v):
    check(u[0]==v[0] and u[1][:24]==v[1][:24],'twins')
    return next((j for j,(p,q) in enumerate(zip(u[1],v[1],strict=True),1) if p!=q),None)


def charges(name,tape,neutral,twin,row):
    cost=[row['loading'],row['branches']['early' if name=='frozen' else name]['cost']]
    if name not in ('early','frozen','long','fresh'):
        cost.append(row['branches']['early']['cost'])
    fit=sum(d['cpu'] for d in cost)
    join=cost+[tape['cost']]
    if name=='neutral':
        join.append(neutral['cost'])
    passed=fit<=30 and all(a.allowed(c,30) for c in join)
    if name=='exchange' and tape['k']!=twin['k']:
        join.append(twin['cost'])
    cpu=sum(c['cpu'] for c in join)
    return passed,cpu,cpu<=30 and all(a.allowed(c,30) for c in join)


def behavior(model,words,cache):
    raw=emitted.compile_retained(model)
    if raw not in cache:
        values,size=a.execute(raw,words)
        law=model['kind']
        if law=='induced':
            law=emitted.KNOWN[tuple(model['rule'])]
            check(values==emitted.equations(model['rule'],model['v'],'none',words),'matrix')
        check(values==a.direct(law,model['v'],words)==a.count(law,model['v'],words),'execution')
        cache[raw]=(values,size)
    values,size=cache[raw]
    check((model['ops'],model['cells'])==(size['nodes'],size['cells']),'meter')
    return values


def run(cache):
    check(json.loads((ROOT/'discovery.json').read_bytes())['results']['10000']['trained']['rules']
          ==list(map(list,emitted.KNOWN)),'rule ordering')
    weights=read_weights(cache)
    rows,other,fits,grades=inputs=[
        a.archive(ROOT,key,label) for key,label in (('tapes','late'),('tapes','neutral'),
            ('revision','late'),('grade-revision','late'))]
    late=[paid(r,True) for r in rows]
    neutral=[paid(r,False) for r in other]
    checks=Counter(tapes=80,readings=80*32,purchase_actions=80*a.tariff(schedule(True))['actions'])
    totals={k:{arm:Counter() for arm in ARMS} for k in a.LAWS}
    individual={k:{arm:[] for arm in ARMS} for k in a.LAWS}
    splits=[]
    ceiling=[]
    margin=1.
    worst=cpu=0.
    for j,row in enumerate(fits):
        z=grades[j]
        a.allowed(z['cost'],float('inf'))
        k,g=row['k'],row['g']
        twin=j+(1 if k=='Queue' else -1 if k=='Flexible' else 0)
        x,y=late[j]
        ox,oy=neutral[j]
        check(x[:24]==ox[:24] and y[:24]==oy[:24] and neutral[twin]==neutral[j],'neutral evidence')
        split=split_at(late[j],late[twin])
        check(split==z['split'],'first change')
        entries=row['branches']
        check(set(entries)==set(ARMS)-{'frozen'} and set(z['scores'])==set(ARMS),'arms')
        same_fit(entries['advance'],entries['restore'])
        check(z['scores']['restore']==z['scores']['advance'],'restored grade')
        check(row['sha']==fits[twin]['sha'],'paired snapshots')
        peer=fits[twin]['branches']
        for h in ('early','neutral','repeat','suppress'):
            same_fit(entries[h],peer[h])
        same_fit(entries['exchange'],peer['advance'])
        if split is None:
            same_fit(entries['advance'],peer['advance'])
        saved=None
        views={}
        for name in ARMS:
            views[name]=branch(name,x,y,neutral[j],late[twin])
            if name=='frozen':
                continue
            arrays=verify_fit(name,row,views[name],weights,saved)
            checks.update(fits=1,profiles=2,sweeps=24 if name=='long' else 12,
                          continued=2*int(name not in ('early','fresh','long')))
            if name=='early':
                saved=snapshot(arrays,row,cache)
                checks.update(snapshots=1,snapshot_bytes=row['size'],
                              disk_copies=int((cache/'snapshots'/row['sha']).is_file()))
        goals=a.goals(g)
        site=a.site(g,k)
        truth=a.direct(k,site['v'],goals)
        target=a.clean(site,truth)
        if k=='Queue':
            splits.append(split)
            dual=a.clean(site,a.direct('Flexible',site['v'],goals))
            ceiling.append(256-sum(abs(u-v)>1.8 for u,v in zip(target,dual)))
        words=x+ox[24:]+goals
        programs={}
        for name in ARMS:
            q=entries['early' if name=='frozen' else name]
            m=q['model']
            r=z['scores'][name]
            ok,combined,strict=charges(name,rows[j],other[j],rows[twin],row)
            check(ok==r['eligible'],'eligibility')
            cpu=max(cpu,combined)
            checks.update(over=int(not ok),strict_over=int(not strict))
            values=behavior(m,words,programs)
            d=totals[k][name]
            d.update(exact=sum(u==v for u,v in zip(values[40:],truth,strict=True)),
                     induced=int(m['kind']=='induced'),queue_votes=int(q['choice']==1))
            for key in ('own','common'):
                u,v=views[name] if key=='own' or name=='early' else (x,y)
                lookup=dict(zip(map(canonical,words[:40]),values[:40]))
                sig=[lookup[canonical(word)] for word in u]
                p=r[key]
                diff,edge=a.grade(p,m['sha'],sig+[0]*(32-len(sig))+values[40:],v,target)
                check(p['credit']==(p['hits'] if ok else 0),'credit')
                d[key]+=p['credit']
                margin=min(margin,edge)
                worst=max(diff,worst)
                checks.update(grades=1,goals=128,refit=len(v))
            individual[k][name].append(r['common']['credit'])
        checks.update(executions=len(programs),terminals=len(words)*len(programs))
    for j,bound in enumerate(ceiling):
        for arm in ('early','suppress','neutral','repeat','frozen'):
            view='common' if arm=='early' else 'own'
            twin=[grades[5*j+t]['scores'][arm][view] for t in (3,4)]
            check(twin[0]['pred']==twin[1]['pred'] and sum(r['hits'] for r in twin)<=bound,
                  'no-separation ceiling')
    rival=locked.audit(ROOT,'challenge','late')
    rival['policy']=buyer.audit(ROOT,'challenge','late')
    rival['summary']={k:v['challenge'] for k,v in rival['summary'].items()}
    return dict(sources=list(map(sha,inputs)),trained=weights[1],checks=checks,
                costs={str(n):a.tariff(late[0][0][:n]) for n in (16,24,32)},
                combined_max_cpu=cpu,min_margin=margin,max_difference=worst,
                unique_snapshots=len({r['sha'] for r in fits}),first_difference=splits,
                common_prediction_bound=ceiling,totals=totals,
                dynamic_common_groups={k:individual[k] for k in a.LAWS[3:]},rival=rival)


if __name__=='__main__':
    print(canonical(run(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT.parent/'work/.cache/allot')).decode())
