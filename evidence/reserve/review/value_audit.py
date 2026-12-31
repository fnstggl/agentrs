"""Readback of small-workshop paired purchase practice. No deployments."""
from collections import Counter
from pathlib import Path
from random import Random
import argparse
import math
import numpy as np
from reserve.review import practice_audit as paid
from reserve.review import path_audit as paths

ROOT,CACHE,check=paid.ROOT,paid.CACHE.parent,paid.check
MANDATORY=[1,1,2,2,3,3,4,4,5,6,7,8,9,10]
PAIR=tuple(np.array(z) for z in zip(*[(a-1,b-1) for a,b in paid.PAIRS]))


def setup(h,i):
    seed=9400000+10000*h+i
    roles,fill,flip,_=paid.installation(seed)
    n=3+Random(seed+2000000).randrange(13)
    sequence,_=paid.schedule(seed)
    sequence[2]=MANDATORY.copy()
    def replay(w,lift=False):
        return [v^flip for v in paid.simulate(roles,fill or lift,w)]
    prefix=sequence[:n]
    follow=sequence[min(n+1,15)]
    probe=sequence[16:]
    y=[replay(w) for w in prefix]
    check(fill==bool(y[2][1]^y[0][0]),'third order mode')
    return (prefix,y),follow,probe,replay


def question_bank(n):
    rng=Random(9613320+n)
    return [[paid.session(rng,j) for j in range(4)] for _ in range(33)]


def tally(x,y,flip):
    per=np.zeros((14,20),dtype=np.float32)
    joint=np.zeros((14,14,40),dtype=np.float32)
    for word,display in zip(x,y,strict=True):
        kept=Counter()
        for name,answer in zip(word,display,strict=True):
            if not name:
                continue
            a=name-1
            accepted=answer^flip
            j=5*accepted+10*(a in kept)+min(4,sum(kept.values())//2)
            per[a,j]+=1
            for b,v in kept.items():
                if b!=a:
                    joint[a,b,j+(20 if v>1 else 0)]+=1
            if accepted:
                kept[a]+=1
    return per,joint


def combine(*summaries):
    S,C=[np.log1p(sum(values)) for values in zip(*summaries,strict=True)]
    return np.dstack((C+C.swapaxes(0,1),S[None]+S[:,None]))


def forecast(values,state):
    def dense(x,name):
        return np.matmul(x,state[name+'.weight'].T)+state[name+'.bias']
    h=np.tanh(dense(values,'emb'))
    diagonal=np.arange(14)
    h[...,diagonal,diagonal,:]=0
    for _ in range(2):
        mean=h.mean(axis=-2)
        cross=np.moveaxis(h,-1,-3)
        path=np.moveaxis(cross@cross,-3,-1)/math.sqrt(12)
        context=np.concatenate((h,mean[...,None,:,:]+mean[...,:,None,:],path),axis=-1)
        h+=np.tanh(dense(context,'update'))
        h[...,diagonal,diagonal,:]=0
    z=dense(h,'pred')[...,0]
    z=z.astype(np.float64)
    return 1/(1+np.exp(-.5*(z+z.swapaxes(-1,-2))))


def variants(n):
    return np.array(question_bank(n),np.int64).reshape(132,14)-1


def options(x,y,p,items=None):
    size=len(p)
    exposure=np.zeros(size)
    support=np.zeros((size,size))
    frequency=np.zeros(size)
    weights=np.arange(14,0,-1,dtype=np.float64)/14
    for w in x[2:]:
        for j,e in zip(w,weights,strict=True):
            exposure[j-1]+=e
            frequency[j-1]+=1
        seen=np.unique(w)-1
        support[np.ix_(seen,seen)]+=1
    if items is None:
        check(size==14,'missing external menu')
        items=variants(len(x))
    left,right=items[:,PAIR[0]],items[:,PAIR[1]]
    feasible=left!=right
    def weighted(data):
        return (data*weights).sum(axis=1)/sum(weights)
    def average(data):
        return np.where(feasible,data,0).sum(axis=1)/feasible.sum(axis=1).clip(min=1)
    uncertainty=4*p*(1-p)
    first=weighted(1/(1+exposure[items]))
    scarce=average(1/(1+support[left,right]))
    doubt=average(uncertainty[left,right])
    gain=first+scarce+doubt
    winners=[max(range(j+4,len(items),4),key=lambda k:gain[k]) for j in range(4)]
    chosen=list(range(4))+winners
    fields=np.array((first,scarce,doubt,average(p[left,right]),weighted(1/(1+frequency[items])),
        weighted(uncertainty.mean(axis=1)[items]),weighted(p.mean(axis=1)[items]),
        weighted((frequency[items]==0)),average(uncertainty[left,right]/(1+support[left,right])),gain)).T
    active=np.asarray(y[2:])^y[0][0]
    signals=np.array([1.,min(len(x)/16.,1.),active[0,1],active.mean(),
        active[:,:7].mean(),active[:,7:].mean(),np.std(active.sum(1))/10.,uncertainty.mean(),
        p.mean(),p.std(),np.std(exposure)/len(active)])
    summary=np.column_stack((np.eye(8),fields[chosen]))
    return (items[chosen]+1).tolist(),np.outer(summary,signals).reshape(8,198)


def simulate(h,i,model,full=True):
    (x,y),follow,test,replay=setup(h,i)
    flip=y[0][0]
    snapshot=tally(x,y,flip)
    p=forecast(combine(snapshot),model)
    menu,features=options(x,y,p)
    answer=[replay(w) for w in menu]
    common=replay(follow)
    future=[replay(w,True) for w in test]
    table=[x,y,menu,answer,follow,common,test,future]
    returns=None
    if full:
        followup=tally([follow],[common],flip)
        hypothetical=[]
        for w,response in zip(menu,answer,strict=True):
            trial=tally([w],[response],flip)
            hypothetical.extend((combine(snapshot,trial),combine(snapshot,trial,followup)))
        z=forecast(np.stack(hypothetical),model)
        targets=[1^flip^w[3] for w in future]
        a,b=zip(*[(w[0]-1,w[2]-1) for w in test])
        stop=np.mean((p[a,b]-targets)**2)
        losses=np.array([np.mean((q[a,b]-targets)**2) for q in z])
        returns=(stop,stop-losses.reshape(8,2))
    return table,features,p,returns


def verify(h,i,row,model,cache=None):
    table,f,p,(zero,benefit)=simulate(h,i,model)
    x,y,menu,answers,next_word,common,test,future=table
    n=len(x)
    expected='train' if i<500 else 'validate'
    check((row['i'],row['part'],row['n'])==(i,expected,n),'split or prefix')
    paid.telemetry(row['cost'])
    check(row['receipt']==paid.digest([x,y,menu,next_word]),'actions before reply')
    trace=[x,y,menu,[[a,common] for a in answers],next_word,test,future]
    check(row['paid']==paid.digest(trace),'paired outcomes')
    check(row['features']==paid.digest(f.tobytes()) and row['forecast']==paid.digest(p.tobytes()),
          'design or prediction')
    check(row['shared']==paid.bill(n+32) and row['separate']==paid.bill(9*n+160),'cost')
    if cache is not None:
        raw=(cache/str(h)/f'{i}.json').read_bytes()
        meta={k:v for k,v in row.items() if k not in ('cost','part','i')}
        obj=dict(h=h,i=i,cost=row['cost'],summary=meta,design=f.tolist(),trace=trace)
        check(paid.canonical(obj)==raw,'practice checkpoint')
    delta=max(float(abs(zero-row['stop'])),float(np.max(np.abs(benefit-row['benefit']))))
    check(delta<2e-12,'terminal utility')
    return n,f,zero,benefit,menu,delta


def validation_rows(h,panel,fit,validation,features,returns,stops,n):
    train=features[:500]
    resp=returns[:500]
    one,two=resp.transpose(2,0,1)
    shuffled=np.random.default_rng(9236001+h).permuted(two,axis=1)
    check(np.array_equal(np.sort(two),np.sort(shuffled)),'shuffle membership')
    targets=np.stack([one,two,shuffled],axis=2)
    values=fit['weights']
    check((h,)*4==(fit['h'],panel['h'],validation['h'],values['h']),'history')
    check(fit['sha']==validation['sha']==paid.digest(values),'buyer commitment')
    paid.telemetry(validation['cost'])
    for phase in ('setup','cost'):
        paid.telemetry(fit[phase])
    # Freeze recorded binary64 data after checking each terminal value independently.
    exact=np.array([r['benefit'] for r in panel['data'][:500]])
    check(values['shuffle']==paid.digest(
        np.random.default_rng(9236001+h).permuted(exact[:,:,1],axis=1).tobytes()),'shuffle commitment')
    def center(v):
        return v-v.mean(axis=1,keepdims=True)
    a=center(train).reshape(4000,-1)
    b=center(targets).reshape(4000,-1)
    scale=a.std(axis=0)
    scale[scale<1e-8]=1.
    dim=a.shape[-1]
    # Solve the augmented system by least squares rather than inverting a Gram matrix.
    reg=np.vstack((a/scale,10*np.eye(dim)))
    rhs=np.vstack((b,np.zeros((dim,3))))
    beta,_,degree,_=np.linalg.lstsq(reg,rhs,rcond=None)
    check(degree==dim,'ridge dimension')
    beta/=scale[:,None]
    error=np.max(np.abs(beta-values['beta']))
    check(error<1e-8,'ridge projection')
    blind=np.array([two[ix,:4].mean(axis=0) for ix in (n[:500]<10,n[:500]>=10)])
    check(np.max(np.abs(blind-values['blind']))<2e-12,'blind training averages')
    largest=0.
    results=[]
    for i,row in zip(range(500,564),validation['rows'],strict=True):
        check((h,i,n[i])==(row['h'],row['i'],row['n']),'validation index')
        choices=(features[i]-features[i].mean(axis=0))@beta
        scores=dict(zip(('one','two','shuffle'),choices.T))
        scores['blind']=blind[int(n[i]>=10)]
        check(scores.keys()==row['choice'].keys()==row['earned'].keys()==row['score'].keys(),
              'policy coverage')
        check(abs(stops[i]-row['stop'])<2e-12 and
              np.max(abs(returns[i].max(0)-row['upper']))<2e-12 and
              np.max(abs(returns[i].mean(0)-row['average']))<2e-12,'stop and envelope')
        record={}
        for name,s in scores.items():
            discrepancy=float(np.max(abs(s-row['score'][name])))
            check(discrepancy<1e-10,'validation predictions')
            largest=max(largest,discrepancy)
            pick=int(np.argmax(s))
            check(pick==row['choice'][name],'first maximum')
            check(np.max(abs(returns[i,pick]-row['earned'][name]))<2e-12,'selected benefit')
            record[name]=pick
        results.append(record)
    return results,float(error),largest,int((two!=shuffled).sum())


def audit(frozen=CACHE/'frozen',cache=None):
    weights=paths.load(frozen)
    trained=paid.read(ROOT/'prices-learned.json.gz')
    validate=paid.read(ROOT/'prices-validation.json.gz')
    check(len(trained)==len(validate)==8,'histories')
    partitions={'train':Counter(),'validate':Counter()}
    fees={'shared':Counter(),'separate':Counter()}
    peak_reward=peak_beta=peak_score=0.
    payoff={k:[] for k in ('one','two','blind','shuffle','uniform','envelope')}
    actions={k:[0]*8 for k in ('one','two','blind','shuffle')}
    total_stop=[]
    receipts=[]
    for h in range(8):
        model,lock=weights[h,'real',12]
        panel=paid.read(ROOT/f'value-practice-{h}.json.gz')
        check(panel['h']==h and panel['prior']==lock and len(panel['data'])==564,'prior')
        paid.telemetry(panel['setup'])
        notes=[]
        dimensions=[]
        for i,row in enumerate(panel['data']):
            n,f,stop,gain,menu,error=verify(h,i,row,model,cache)
            peak_reward=max(error,peak_reward)
            stats=partitions[row['part']]
            stats.update(instances=1,branch_orders=16,targets=16,terminal_forecasts=16,
                         prefix=n,duplicates=len(menu)-len({tuple(v) for v in menu}),
                         followup_clamped=int(n==15),two_nonpositive=int(gain[:,1].max()<=0),
                         all_decline=int((gain<=0).all()))
            for k in fees:
                fees[k].update(row[k])
            notes.append((row['receipt'],row['paid'],row['features'],row['forecast']))
            dimensions.append((n,f,stop,gain,menu))
        steps,design,stops,rewards,menus=map(np.asarray,zip(*dimensions))
        picks,err,err2,changed=validation_rows(h,panel,trained[h],validate[h],design,rewards,stops,steps)
        peak_beta,peak_score=max(err,peak_beta),max(err2,peak_score)
        known={(int(steps[i]),j,tuple(w)) for i in range(500) for j,w in enumerate(menus[i])}
        partitions['train'].update(shuffle_changed=changed)
        for i,record in enumerate(picks,500):
            for k,j in record.items():
                payoff[k].append(rewards[i,j])
                actions[k][j]+=1
            payoff['uniform'].append(rewards[i].mean(0))
            payoff['envelope'].append(rewards[i].max(0))
            total_stop.append(stops[i])
            partitions['validate'].update(reused_fixed=sum((steps[i],j,tuple(menus[i,j])) in known
                                                            for j in range(4)),
                                          reused_selected=sum((steps[i],j,tuple(menus[i,j])) in known
                                                              for j in range(4,8)))
        receipts.append(dict(trace=paid.digest(notes),coefficients=trained[h]['sha'],
                             decisions=paid.digest(picks)))
    return dict(partition=partitions,prices=fees,receipts=receipts,
                validation=dict(actions=actions,stop=float(np.mean(total_stop)),
                                mean_gains={k:np.mean(v,axis=0).tolist() for k,v in payoff.items()}),
                max_abs_error=dict(utility=peak_reward,beta=peak_beta,policy_score=peak_score))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--frozen',type=Path,default=CACHE/'frozen')
    parser.add_argument('--cache',type=Path)
    opts=parser.parse_args()
    print(paid.canonical(audit(opts.frozen,opts.cache)).decode())
