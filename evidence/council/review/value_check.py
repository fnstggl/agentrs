"""Readback of paired 12-role acquisition practice from local checkpoints."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
from random import Random
import numpy as np
import torch
from council.review import council_numpy as numbers, practice_read as p
if __package__:
    from . import value_math as a
else:
    import value_math as a

check=p.check
ROOT=Path(p.__file__).resolve().parents[1]
CACHE=ROOT.parent/'work'/'.cache'/'council'/'value'
STARTS=range(0,10256,64)


def compare(errors,key,left,right,bound=1e-12):
    x,y=map(np.asarray,(left,right))
    check(x.shape==y.shape,key+' shape')
    err=float(np.max(abs(x-y)))
    check(err<bound,f'{key} difference {err}')
    errors[key]=max(errors[key],err)


def prefix(seed,n):
    rng=Random(seed+200000)
    x=list(p.START)
    while len(x)<n:
        kind=rng.randrange(5)
        if kind<2:
            width=(3,9)[kind]
            w=p.sample(rng,width)*(9//width)
        else:
            pool=range(13) if kind==2 else p.sample(rng,6)
            w=[pool[rng.randrange(len(pool))] for _ in range(9)]
        x.append(w)
    return x


def verify_unit(h,row,j,extra,counts):
    i=row['i']
    seed=7100000+h*20000+i
    trial=Random(seed+600000)
    n=(2,4,8,12,14)[trial.randrange(5)]
    menu=trial.getrandbits(64)
    first=trial.randrange(6)
    second=trial.randrange(5)
    ids=[first,5 if first==second else second]
    follow=p.sample(trial,9)
    tests=[]
    for t in range(12):
        pool=range(1,13) if t<6 else p.sample(trial,6)
        tests.append([pool[trial.randrange(len(pool))] for _ in range(9)])
    x=prefix(seed,n)
    check([row[z] for z in ('n','menu','pair','more','tests','x')]==
          [n,menu,ids,follow,tests,x],'experiment draws')
    instrument=a.physical(seed)
    # Identical noise is consumed by the prefix and both branches.
    rng=Random(seed+400000)
    y=a.replies(instrument,x,rng)
    check(row['y']==y,'prefix replies')
    noise=rng.getstate()
    parts=a.actions(menu)
    visits=Counter(z for word in x for z in word)
    blind_order=sorted(parts[0],key=lambda v:-visits[v])
    fixed=[parts[0],blind_order,sorted(parts[1],key=visits.__getitem__)[:9],*parts[2:]]
    active=[2*j,2*j+1]
    passive=active[:]
    check(row['active']==active,'primary branch order')
    branches={b['index']:b for b in row['branches']}
    for l,k in enumerate(ids):
        w=branches[active[l]]['x'][0]
        if k==1:
            check(sorted(w)==sorted(parts[0]),'ascending sample')
            if w!=blind_order:
                passive[l]=extra
                extra+=1
        else:
            check(w==fixed[k],'action')
        check(branches[passive[l]]['x'][0]==fixed[k],'geometry action')
    check(row['blind']==passive and [z['index'] for z in row['branches']]==sorted(set(active+passive)),
          'passive purchase coverage')
    for z in branches.values():
        w=z['x']
        check(len(w)==2 and sorted(w[1])==sorted(follow),'continuation sample')
        rng.setstate(noise)
        check(z['y']==a.replies(instrument,w,rng),'intervention replies')
    check(row['out']==a.replies(instrument,tests,rng),'shared assessment replies')
    check(row['prices']==p.prices((n+14)*len(branches)),'branch charges')
    counts.update(episodes=1,branches=len(branches),third=len(branches)-2,
        requests=row['prices']['requests'],orientation_errors=int(p.invert(y)!=(instrument[2][0]>50)),
        ascent=int(1 in ids),same_menu_words=int(branches[active[0]]['x'][0]==branches[active[1]]['x'][0]))
    counts['length_'+str(n)]+=1
    return extra


def observations(rows,branch,step):
    prefix=[(w['x'],w['y']) for w in rows]
    if not step:
        return prefix
    return [(rows[i]['x']+z['x'][:step],rows[i]['y']+z['y'][:step]) for i,z in branch]


def full_batch(rows,theta,weights,errors,counters,check_numpy):
    b=len(rows)
    selected=sorted([(i,z) for i,u in enumerate(rows) for z in u['branches']],key=lambda t:t[1]['index'])
    check([z['index'] for i,z in selected]==list(range(len(selected))),'indexed rollouts')
    owners=np.array([i for i,z in selected])
    sign=np.array([p.invert(q['y']) for q in rows])
    tests=np.array([q['tests'] for q in rows])
    out=np.array([q['out'] for q in rows])
    for step in range(3):
        seen=observations(rows,selected,step)
        prior,visits,features=a.estimates(seen,weights)
        if check_numpy:
            # Independent float64 comparison with an earlier implementation.
            raw,route=numbers.infer(theta,*seen[0],size=13)
            high=numbers.sigmoid(raw)
            np.fill_diagonal(high,0)
            compare(errors,'reference_pair',prior[0][0,1:,1:],high[1:,1:],2e-5)
            compare(errors,'reference_route',prior[1][0],numbers.sigmoid(route),2e-5)
            counters['numpy_checks']+=1
        if step==0:
            words,blind=[],[]
            for i,item in enumerate(rows):
                arms=[z['x'][0] for k,z in selected[2*i:2*i+2]]
                words.append(arms)
                blind.append([selected[k][1]['x'][0] for k in item['blind']])
                if 1 in item['pair']:
                    expected=sorted(a.actions(item['menu'])[0],key=prior[2][i].__getitem__)
                    check(arms[item['pair'].index(1)]==expected,'pre-reply order')
            n=[u['n'] for u in rows]
            feature,forecasts=a.encode(words,visits,n,prior)
            geometry,_=a.encode(blind,visits,n)
            for key,actual in [('feature',feature),('forecast',forecasts),('geometry',geometry)]:
                compare(errors,key,actual,[u[key] for u in rows])
            base=a.score(prior,tests,out,sign)
            compare(errors,'base',base,[u['base'] for u in rows])
        else:
            if step==1:
                for j,(i,z) in enumerate(selected):
                    expected=sorted(rows[i]['more'],key=prior[2][j].__getitem__)
                    check(z['x'][1]==expected,'branch continuation')
            quality=a.score(prior,tests[owners],out[owners],sign[owners])
            compare(errors,'after_'+str(step),quality,[z['q'][step-1] for i,z in selected])
    counters.update(rollout_episodes=b,rollout_branches=len(selected),
                    rollout_scores=b+2*len(selected))


def models(root):
    priors=json.loads(gzip.decompress((root/'smoothed.json.gz').read_bytes()))
    result=[]
    for h,t in enumerate(priors):
        row,=[r for r in t['models'] if r['variant']=='exceptions']
        check(row['h']==t['h']==h and row['sha']==p.digest(row['theta']),'frozen prior')
        result.append((row['sha'],row['theta'],{k:torch.tensor(v,dtype=torch.float32)
                                                for k,v in row['theta'].items()}))
    check(len(result)==8,'prior coverage')
    return result


def history(h,prior,cache):
    sha,theta,weights=prior
    counts={'train':Counter(),'validate':Counter()}
    obs,errors=Counter(),Counter()
    blocks=[]
    training=np.empty((10256,2,88))
    geometry=np.empty((10256,2,20))
    rewards=np.empty((2,10256,2,2))
    for start in STARTS:
        item=json.loads(gzip.decompress((cache/str(h)/f'{start}.json.gz').read_bytes()))
        p.meter(item['cost'])
        lines=item['rows']
        check((item['h'],item['start'],item['weights'])==(h,start,sha),'weights')
        check([v['i'] for v in lines]==list(range(start,min(start+64,10256))),'assigned episodes')
        extra=2*len(lines)
        payments=0
        for j,row in enumerate(lines):
            i=start+j
            numbers=counts['train' if i<10000 else 'validate']
            extra=verify_unit(h,row,j,extra,numbers)
            payments+=row['prices']['requests']
            training[i]=row['feature']
            geometry[i]=row['geometry']
            q={v['index']:v['q'] for v in row['branches']}
            check(all(0<=u<=1 for rr in q.values() for u in rr) and
                  all(0<=u<=1 for w in row['forecast'] for u in w) and 0<=row['base']<=1,
                  'prediction bounds')
            for ix,key in enumerate(('active','blind')):
                rewards[ix,i]=[q[k] for k in row[key]]
        # A predeclared systematic sample and the entire validation split,
        # including the chunk containing both the last train and first validation rows.
        if start%1024==0 or start+64>10000:
            full_batch(lines,theta,weights,errors,obs,start in (0,10240))
            obs['batches']+=1
        blocks.append(dict(h=h,start=start,theta=sha,episodes=len(lines),branches=extra,
                           prices=p.prices(payments),sha=p.digest(lines),cost=item['cost']))
    check(np.isfinite(training).all() and np.isfinite(geometry).all(),'exposures')
    check(np.max(np.abs(rewards))<=1,'rewards')
    for tag,idx in [('train',slice(10000)),('validate',slice(10000,None))]:
        for label,kind,features in [('live',0,training),('blind',1,geometry)]:
            eq=(features[idx,0]==features[idx,1]).all(-1)
            truth=(rewards[kind,idx,0,1]==rewards[kind,idx,1,1])
            counts[tag][label+'_same_features']=int(eq.sum())
            counts[tag][label+'_same_features_different_return']=int((eq&~truth).sum())
            counts[tag][label+'_outcome_ties']=int(truth.sum())
    return dict(h=h,source=blocks,counts=counts,observations=obs,errors=errors),(
                training,geometry,rewards)

DOSES = (100,1000,10000)
KINDS = ('two','one','shuffled','blind')


def solve_ridge(x,targets):
    """Independent augmented least squares. Zero contrast columns have zero optimum."""
    raw=x.reshape(-1,x.shape[-1])
    scale=np.maximum(1.e-8,np.sqrt(np.mean((raw-raw.mean(0))**2,axis=0)))
    design=np.diff(x,axis=1)[:,0]/scale
    keep=np.any(design!=0,axis=0)
    rr=int(keep.sum())
    matrix=np.vstack((design[:,keep],.1*np.identity(rr)))
    goal=np.r_[targets,np.zeros(rr)]
    w=np.zeros_like(scale)
    if rr:
        w[keep]=np.linalg.lstsq(matrix,goal,rcond=None)[0]
    return w/scale,design,scale


def replay_model(h,kind,n,data,row,errors,stats):
    x=data[int(kind=='blind')]
    y=data[2][int(kind=='blind')]
    index=0 if kind=='one' else 1
    target=y[:n,1,index]-y[:n,0,index]
    order=np.arange(n)
    if kind=='shuffled':
        np.random.Generator(np.random.PCG64(8100000+h)).shuffle(order)
    check((row['h'],row['kind'],row['n'],row['target'])==(h,kind,n,index+1),'fitting split')
    check(p.digest(order.tolist())==row['order'] and row['retained']==int(np.sum(order==np.arange(n))),
          'supervision displacement')
    goal=target[order]
    # This normal-equation replay checks the archived numerical choices exactly.
    scale=x[:n].std((0,1)).clip(min=1.e-8)
    d=(x[:n,1]-x[:n,0])/scale
    replay=np.linalg.solve(d.T@d+np.eye(d.shape[1])*.01,d.T@goal)/scale
    compare(errors,'normal_coefficients',row['coef'],replay,1.e-12)
    coeff,z,sc=solve_ridge(x[:n],goal)
    compare(errors,'augmented_coefficients',replay,coeff,2.e-7)
    compare(errors,'scaled_coefficients',replay*sc,coeff*sc,2.e-8)
    grad=z.T@(z@(sc*replay)-goal)+.01*sc*replay
    compare(errors,'stationarity',grad,np.zeros_like(grad),5.e-8)
    delta=x[10000:,1]-x[10000:,0]
    pred=delta@replay
    compare(errors,'prediction',pred,row['pred'],1.e-13)
    alt=delta@coeff
    compare(errors,'augmented_prediction',pred,alt,2.e-8)
    stats['alternate_sign']+=int(np.sum((alt>0)!=(pred>0)))
    truth=y[10000:,:,index]
    goal2=y[10000:,:,1]
    diff=np.diff(truth,axis=1)[:,0]
    check(diff.tolist()==row['gain'],'validation gain')
    selected=np.where(pred>0,truth[:,1],truth[:,0])
    pursued=np.where(pred>0,goal2[:,1],goal2[:,0])
    # Score strict and tied preferences separately.
    tie=(diff==0)
    right=(pred>0)==(diff>0)
    check(row['correct']==int((right|tie).sum()) and row['ties']==int(tie.sum()) and
          row['indifferent']==int((pred==0).sum()),'preference counts')
    def mean(v):
        return math.fsum(v.ravel())/v.size
    measure=dict(q=mean(selected),q2=mean(pursued),random=mean(truth),random2=mean(goal2),
                 regret=mean(np.maximum(truth[:,0],truth[:,1])-selected),
                 mse=mean(np.square(diff-pred)),null=mean(np.square(diff)))
    for tag,u in measure.items():
        compare(errors,'validation',u,row[tag],1.e-13)
    p.meter(row['cost'])
    stats.update(fits=1,validation=len(pred),coefficients=len(coeff),training_contrasts=n,
                 fixed_points=row['retained'] if kind=='shuffled' else 0)
    return dict(correct_excluding_ties=int((right&~tie).sum()),ties=int(tie.sum()),
                indifference=int((pred==0).sum()),q2_gain=measure['q2']-measure['random2'],
                q_gain=measure['q']-measure['random'],regret=measure['regret'],
                mse=measure['mse'],null=measure['null'])


def digest_reports(root,groups,strict_time=False):
    ledger=p.archive(root/'value_practice.json.gz')
    outputs=p.archive(root/'value_theta.json.gz')
    lock=p.digest(ledger)
    check([(u['h'],u['start']) for u in ledger]==[(h,j) for h in range(8) for j in STARTS],
          'ledger membership')
    check([u['h'] for u in outputs]==list(range(8)),'weight split')
    counts={k:Counter() for k in ('train','validate')}
    errors,work,summary=Counter(),Counter(),Counter()
    validation={(n,kind):[] for n in DOSES for kind in KINDS}
    prep,training=[],[]
    def deterministic(t):
        return {k:v for k,v in t.items() if k!='cost'}
    seen=0
    for h,(report,data) in enumerate(groups):
        check(report['h']==h,'coverage')
        claimed=ledger[h*len(STARTS):(h+1)*len(STARTS)]
        for before,observed in zip(claimed,report['source'],strict=True):
            p.meter(before['cost'])
            check(deterministic(before)==deterministic(observed),'practice commitment')
            if strict_time:
                check(before['cost']==observed['cost'],'local telemetry')
        errors|=Counter(report['errors'])
        for part in counts:
            counts[part].update(report['counts'][part])
        work.update(report['observations'])
        fits=outputs[h]
        check(fits['lock']==lock,'training data lock')
        p.meter(fits['prep'])
        prep.append(fits['prep'])
        for key,output in zip(validation,fits['models'],strict=True):
            n,kind=key
            metrics=replay_model(h,kind,n,data,output,errors,summary)
            validation[key].append(metrics)
            training.append(output['cost'])
        seen+=1
    check(seen==8,'complete groups')
    tables={}
    for (n,kind),rows in validation.items():
        obj={k:sum(r[k] for r in rows) for k in ('correct_excluding_ties','ties','indifference')}
        for tag in ('q2_gain','q_gain','regret','mse','null'):
            obj[tag]=math.fsum(row[tag] for row in rows)/len(rows)
        obj['groups_improved_two']=sum(t['q2_gain']>0 for t in rows)
        tables.setdefault(str(n),{})[kind]=obj
    def bill(seq):
        return dict(cpu=math.fsum(row['cpu'] for row in seq),wall=math.fsum(row['wall'] for row in seq),
                    peak_kib=max(row['kib'] for row in seq))
    return dict(lock=lock,weights=p.digest(outputs),partitions=counts,
                price=p.prices(sum(c['requests'] for c in counts.values())),
                rollout=work,fits=summary,errors=errors,validation=tables,
                timing=dict(generation=bill([v['cost'] for v in ledger]),prep=bill(prep),train=bill(training)))


def run(root=ROOT,cache=CACHE,strict_time=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    priors=models(root)
    return digest_reports(root,(history(h,v,cache) for h,v in enumerate(priors)),strict_time)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cache',nargs='?',type=Path,default=CACHE)
    parser.add_argument('--strict-time',action='store_true',
                        help='compare historical timing only on original generation checkpoints')
    args=parser.parse_args()
    print(p.canonical(run(ROOT,args.cache,args.strict_time)).decode())
