"""Cumulative first-minimum diagnostics. No inference or production runner imports."""
from collections import Counter,defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys
import time
import numpy as np
if __package__:
    from . import read_world as w,read_machine as vm,read_search as search,read_tape as tape
else:
    import read_world as w,read_machine as vm,read_search as search,read_tape as tape

check,sha,pack=w.require,w.digest,w.pack
METHODS=('fresh','cache','increment','frozen')
DEADLINES=(16,20,24,32)


def total(*bills):
    return dict(cpu=sum(b['cpu']for b in bills),wall=sum(b['wall']for b in bills),
                kib=max(b['kib'] for b in bills))


def observations(spec,flip,x):
    return (w.trace(spec,x,2)[:,2]^int(flip*w.FULL)).tolist()


def record(spec,flip,x):
    y=observations(spec,flip,x)
    n=len(x)
    return dict(x=x,y=y,sha=sha([x,y]),moves=n*6,resets=n,replies=n,loads=n*2,pulses=n*2,fields=n*24)


def error(spec,x,y):
    # Python integers hold all trials of one site. Check the complement
    # calibrated by the blank opening, independent of fresh refit.
    z=w.trace(spec,x,2)[:,2]
    return int(w.ONES[z^y[0]^np.asarray(y)].sum())


def loss(items,x,y):
    # Recompute all endpoints using bit-parallel columns.
    source,obs=search.packed(x,y)
    out=np.zeros(len(items),int)
    for mode in range(4):
        subset=[j for j,c in enumerate(items) if c[0]==mode]
        if not subset:continue
        if mode==0:
            out[subset]=int(np.bitwise_count(source^obs).sum())
        else:
            rows=np.asarray([items[i][1] for i in subset])
            out[subset]=search.residual(mode,rows,source,obs)
    return out.tolist()


@lru_cache(256)
def starts(x,y):
    base=error([0,[]],x,y)
    pool=[[0,[]]]
    work=dict(offset=y[0],base=base)
    if base:
        banks,errs,_,logs=search.pool(*search.packed(x,y),48,28)
        for law,block in enumerate(banks,1):
            pool.extend([law,rows.tolist()] for rows in block)
        check([base]+errs.tolist()==loss(pool,x,y),'best visits')
        work['runs']=logs
    return pool,work


def decide(x,y,past,method):
    pending=past
    detail={}
    action='first'
    if pending is not None and method=='frozen':
        action='freeze'
    elif pending is not None:
        check(method in ('cache','increment'),'state kind')
        costs=loss(pending,x,y)
        retain=[row for i,row in enumerate(pending) if not costs[i]]
        detail.update(before=len(pending),errors=costs,eliminated=len(pending)-len(retain))
        pending=retain
        action='survive' if pending else 'rebuild'
    if not pending:
        pending,metadata=starts(tuple(x),tuple(y))
        detail.update(metadata)
    errors=loss(pending,x,y)
    index=errors.index(min(errors))
    chosen=pending[index]
    check(error(chosen,x,y)==errors[index],'selected loss')
    keep={'fresh':None,'increment':pending,'cache':[chosen],'frozen':[chosen]}[method]
    buf=b'' if keep is None else pack(keep)
    detail.update(action=action,index=index,bank=sha(pending),size=len(pending),minimum=errors[index],
                  retained=len(buf),memory=sha(buf))
    return chosen,keep,detail


class Auditor:
    """One independent goal draw and a deterministic VM execution cache."""
    def __init__(self,group,truth,flip):
        self.goals=w.goals(group)
        self.truth=np.concatenate([w.trace(truth,z,n)[:,-1]^int(w.FULL*flip)
                                   for n,z in self.goals])
        self.scores={}
        self.seals=[]
        self.candidates=0
        self.ties=0

    def score(self,body,x,y,report,fit,tape_ok=True,previous=None):
        # Exact graph-byte rebuild precedes the VM check.
        expected=vm.lower(body['s'])
        check(all(expected[k]==body[k] for k in expected),'graph bytes')
        key=(expected['sha'],tuple(x))
        if key not in self.scores:
            self.scores[key]=vm.outputs(vm.machine(expected),body['s'],x,self.goals)
        prefix,forecast=self.scores[key]
        sign,miss=w.head(prefix,y)
        self.ties+=int(miss[0]==miss[1])
        prediction=forecast^(w.FULL*sign)
        delta=(prediction^self.truth).reshape(2,128)
        correct=(1536-w.ONES[delta].sum(1)).tolist()
        boards=(delta==0).sum(1).tolist()
        fee=report['fee']
        w.eligible(report['execution'])
        charge=total(*(([previous] if previous else [])+[fit,fee]))
        allow=tape_ok and w.eligible(fit,fee) and charge['cpu']<=20 and charge['kib']<=524288
        result=dict(artifact=expected['sha'],prefix=sha([x,y]),fee=fee,execution=report['execution'],
                    head=sign,hits=miss[::-1],ok=allow,prediction=prediction.astype('<u2').tobytes().hex(),
                    feature=sha(forecast.astype('<u2').tobytes()),strata=correct,exact=boards,
                    q=sum(correct)/3072 if allow else 0.)
        check(result==report,'head, charge or grade')
        self.seals.append(sha(result))
        return charge

    def step(self,event,t,n,cache,method,previous=None):
        x,y=t['x'][:n],t['y'][:n]
        selected,keep,details=decide(x,y,cache,method)
        check(event['work']==details,'survival, visits or state')
        check(event['body']['s']==selected,'selection')
        cumulative=self.score(event['body'],x,y,event['score'],event['charge'],t['ok'],previous)
        check(event['cumulative']==cumulative,'cumulative')
        self.candidates+=sum(z['evaluations'] for z in details.get('runs',[]))
        return keep,cumulative


def hits(event):
    return int(round(event['score']['q']*3072))


def aggregate(rows):
    details={}
    group={}
    for method in METHODS:
        log=Counter()
        strata={}
        for n in DEADLINES:
            counts=Counter()
            for r in rows:
                event=r['steps'][method][str(n)]
                fresh=r['steps']['fresh'][str(n)]
                work=event['work']
                counts[r['k']]+=hits(event)
                log[work['action']]+=1
                log['eliminated']+=work.get('eliminated',0)
                log['deviations']+=int(fresh['body']['sha']!=event['body']['sha'])
                log['predictions_changed']+=int(fresh['score']['prediction']!=event['score']['prediction'])
                log['late']+=int(not event['score']['ok'])
                log['max_bytes']=max(log['max_bytes'],work['retained'])
                log['judge_cpu']+=event['score']['execution']['cpu']
                log['peak_cpu']=max(log['peak_cpu'],event['charge']['cpu']+event['score']['fee']['cpu'])
                log['peak_kib']=max(log['peak_kib'],event['cumulative']['kib'])
                log['row_evaluations']+=sum(z['evaluations'] for z in work.get('runs',[]))
            strata[n]=dict(counts)
        charges=[r['steps'][method]['32']['cumulative']['cpu'] for r in rows]
        grouped=[sum(charges[j:j+5])for j in range(0,len(charges),5)]
        group[method]=dict(cumulative_cpu=sum(charges),by_group=grouped,hits=strata,work=dict(log))
    fresh=group['fresh']
    for method,row in group.items():
        deltas=[row['hits'][n][k]-fresh['hits'][n][k] for n in DEADLINES for k in w.KINDS]
        row['saved_fraction']=1-row['cumulative_cpu']/fresh['cumulative_cpu']
        row['worst_quality_delta']=min(deltas)/(8*3072)
    return group


def check_service(root):
    bought=w.archive(root,'buy-balanced')
    base=w.archive(root,'base-balanced')
    service=w.archive(root,'service')
    traces=[]
    costs=Counter()
    for t,a,row in zip(bought,base,service,strict=True):
        spec,flip=tape.verify(t,'balanced')
        check(row['sha']==t['sha']==a['sha'] and set(row['steps'])==set(METHODS),'identity')
        trial=Auditor(t['g'],spec,flip)
        for method in METHODS:
            cache=previous=None
            records=row['steps'][method]
            check(set(records)==set(map(str,DEADLINES)),'deadlines')
            for n in DEADLINES:
                event=records[str(n)]
                cache,previous=trial.step(event,t,n,cache,method,previous)
                if n==16 or method=='frozen':
                    check(event['body']['raw']==a['arms']['minimum']['raw'],'frozen body')
        trial.step(row['final'],t,32,None,'fresh')
        last=row['steps']['fresh']['32']
        check(last['body']==row['final']['body'] and last['body']['raw']==a['arms']['minimum-cold']['raw'],'new decision')
        costs['grades']+=len(trial.seals)
        costs['vm_pairs']+=len(trial.scores)
        costs['ties']+=trial.ties
        costs['buyer_cpu']+=t['cost']['cpu']
        costs['final_cpu']+=row['final']['cumulative']['cpu']
        costs['final_late']+=int(not row['final']['score']['ok'])
        traces.append(trial.seals)
    return dict(bill=costs,methods=aggregate(service),seal=sha(traces))


def check_late(root):
    stats=Counter()
    groups=defaultdict(Counter)
    traces=[]
    for row in w.archive(root,'late'):
        g=row['g']+2000
        model,flip=w.world(g,row['k'])
        scheduled=tape.fixed('balanced',g)[0]
        head=scheduled[:16]
        plans={'true':head+[0]*8+scheduled[16:24],'repeat':head+head,'neutral':head+[0]*16}
        for key,terms in plans.items():
            r=row['tapes'][key]
            expected=record(model,flip,terms)
            check(r==dict(expected,cost=r['cost'],ok=w.eligible(r['cost'])),'late history')
        trial=Auditor(g,model,flip)
        t=row['tapes']['true']
        opening=row['opening']
        saved,previous=trial.step(opening,t,16,None,'increment')
        first=opening['body']['s']
        displays=observations(first,opening['score']['head'],t['x'])
        date=next((i+1 for i,(a,b) in enumerate(zip(displays,t['y'])) if a!=b),None)
        check(date==row['first'],'first contradiction')
        cohort='never' if date is None else 'early' if date<=16 else 'late'
        check(cohort!='late' or date>=25,'false neutral contradiction')
        stats[cohort]+=1
        stats['moves']+=sum(v['moves'] for v in row['tapes'].values())
        stats['initial_exact']+=int(opening['work']['minimum']==0)
        check(set(row['arms'])=={'true','fresh','repeat','neutral','suppress','frozen'},'arms')
        for method,v in row['arms'].items():
            key=method if method in plans else 'true'
            prior=[first] if method=='frozen' else None if method=='fresh' else saved
            policy=method if method in ('fresh','frozen')else 'increment'
            trial.step(v,row['tapes'][key],24 if method=='suppress' else 32,prior,policy,previous)
            if method=='frozen':
                check(v['body']==opening['body'],'frozen')
            out=groups['/'.join((cohort,row['k'],method))]
            out['cases']+=1
            out['hits']+=hits(v)
            out['revised']+=int(first!=v['body']['s'])
            out['changed_predictions']+=int(v['score']['prediction']!=opening['score']['prediction'])
            out['late']+=int(not v['score']['ok'])
            out['rebuilt']+=int(v['work']['action']=='rebuild')
        stats['grades']+=len(trial.seals)
        stats['vm_pairs']+=len(trial.scores)
        stats['row_evaluations']+=trial.candidates
        stats['ties']+=trial.ties
        traces.append([row['first'],trial.seals])
    return dict(measures=stats,summary=groups,seal=sha(traces))


def main(stage,root):
    start=time.process_time()
    value={'service':check_service,'late':check_late}[stage](Path(root))
    print(json.dumps(value,sort_keys=True,separators=(',',':')))
    print(stage,'CPU seconds',time.process_time()-start,starts.cache_info(),file=sys.stderr)


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'quorum')
