"""Independent reconstruction of the arbitration service prefixes and bills."""
from collections import Counter
from types import SimpleNamespace
from pathlib import Path
import json
import math
import numpy as np
import torch
from council.review import (pilot_source as s, pilot_orders as orders, pilot_forecast as p,
    pilot_vm as vm, pilot_check as grades, synth_grade as proof, synth_ballots as edit,
    late_check as late, projection_audit as risk)

ROOT=late.ROOT
METHODS=('retain','cache','reset','fresh','statistics','projection','score')
CLOCKS={'sequence':(4,8,16,32),'single':(32,)}
check=s.check


def price(cost,fees):
    # Charge prior loading once per complete service, separately from each fit cap.
    return math.fsum(t['cpu'] for t in [*cost,*fees])


def increment(new_x,new_y,flip,state):
    """Separate integer evidence products plus conditional count totals."""
    likelihood,features=state
    for w,raw in zip(new_x,new_y,strict=True):
        bits=tuple(y^flip for y in raw)
        for policy in (0,1):
            weight,slots=late.paths(tuple(w),bits,policy)
            likelihood[policy]*=weight
            for t,(old,c,obs) in enumerate(zip(w,w[1:],bits)):
                for j,v in enumerate(slots[t]):
                    if v:
                        features[policy,c,j,obs+2*(j!=old)] += v/weight
                        if j!=old:
                            features[policy,c,old,obs+4] += v/weight
    result=features[0]*(likelihood[0]/sum(likelihood))+features[1]*(likelihood[1]/sum(likelihood))
    check(abs(result[:,:,:4].sum()-features[0,:,:,:4].sum())<1e-9,'mass conservation')
    return result[None].astype(np.float32)


def payload(slots):
    # Each retained triple is an array of signed 32-bit integers.
    check(len(slots)<=4,'stored ballot count')
    for a in slots:
        check(len(a)==3,'voter count')
        s.ranks(a)
    return len(slots)*3*25*4


def score(x,y):
    sign=int(sum(v!=w for v,w in zip(s.flatten(y[:2]),[0]*8+[1]+[0]*7))>8)
    opportunities=Counter()
    hits=Counter()
    for word,bits in zip(x,y,strict=True):
        for proposal,bit in zip(word[1:],bits,strict=True):
            opportunities[proposal]+=1
            hits[proposal]+=(bit!=sign)
    return dict(flip=sign,plays=[opportunities[j] for j in s.ROLES],
                wins=[hits[j] for j in s.ROLES])


def check_utility(session,n,x,y,draw_cache,counts,errors):
    """Recover synthetic distances and actual likelihoods for each unique prefix."""
    endpoint=str(n)
    rival=session['projection'][endpoint]['work']['details']
    p.totals(rival,False)
    p.chooser(x,s.flatten(y),rival,errors)
    check(rival['queries']==n,'projection horizon')
    work=[session[k][endpoint]['work'] for k in ('retain','fresh')]
    codes=sorted(set().union(*(v['objective']['values'] for v in work)))
    items=[risk.parse(k) for k in codes]+rival['centers']+[rival['project'],rival['map']]
    draws,bill,seen=risk.latent.saved(x,y,draw_cache)
    model=risk.Reconstruction(x,y,draws,items)
    lookup=dict(zip(codes,model.index))
    risk.baseline(x,y,rival,bill,draws,model,len(codes),errors)
    counts.update(clouds=1,draws=384,entries=len(codes))
    for area in work:
        proposed=area['bank']['proposals']
        ids=[lookup[k] for k in proposed]
        obj=area['objective']
        check(set(proposed)==set(obj['values']) and len(ids)==len(set(ids)),'unique proposals')
        sliced=SimpleNamespace(index=ids,counts=model.counts)
        expected=risk.bill(n,bill,seen,list(map(risk.parse,proposed)),sliced,len(proposed))
        check(obj['bill']==expected,'ranking charge')
        for k,j in zip(proposed,ids,strict=True):
            v=obj['values'][k]
            risk.observe(errors,'proxy_loss',v[0],model.risk[j])
            risk.observe(errors,'log_mass',v[1],model.cells[j][1])
        low=min(model.risk[i] for i in ids)
        possible=[j for j in ids if model.risk[j]-low<1e-11]
        first=possible[0] if len(possible)==1 else min(possible,key=model.exact_rank)
        key=min(proposed,key=lambda k:obj['values'][k][0])
        check(key==area['key'],'recorded winner')
        if lookup[key]!=first:
            check(abs(model.risk[lookup[key]]-model.risk[first])<1e-11,'risk conflict')
            counts['tiny_rank_difference']+=1
        counts.update(close=int(len(possible)>1),numeric_winners=1,numeric_values=len(proposed))


def replay(method,clock,jobs,tape,model,turns,forecasts,counts):
    """Independent state, including a prefix-keyed cache and charged data sizes."""
    sha,weights=model
    memory={}
    last=0
    survivors=[]
    totals=([1,1],np.zeros((2,25,25,6)))
    check(set(jobs)==set(map(str,CLOCKS[clock])),'service interval')
    for n in CLOCKS[clock]:
        row=jobs[str(n)]
        x,y=tape['x'][:n],tape['y'][:n]
        target=row['work']
        start=0
        prior=[]
        if method=='retain':
            start,prior=last,survivors
        elif method=='cache' and memory:
            hits=[k for k in range(4,n,4) if s.canonical([x[:k],y[:k]]) in memory]
            start=max(hits,default=0)
            if start:
                prior=memory[s.canonical([x[:start],y[:start]])][0]
                counts['hits']+=1
        elif method in ('fresh','statistics'):
            start=n-4
            if method=='statistics':
                flip=score(x[:2],y[:2])['flip']
                v=increment(x[last:],y[last:],flip,totals)
                check(np.array_equal(v,late.occupied(x,y)),'incremental evidence')
                counts.update(pooled_tests=1,additional_rows=n-last)
        trace=[]
        for j in range(start+4,n+1,4):
            if j not in forecasts:
                forecasts[j]=late.forward(weights,x[:j],y[:j])
            key=(j,s.digest(prior),j==n)
            if key not in turns:
                turns[key]=edit.turn('live',j,*forecasts[j],prior,j==n)
            step,prior,final=turns[key]
            trace.append(step)
            counts['rounds']+=1
            counts['slots']+=13
            counts.update(dict(zip(('passes','positions','pivotal','moves'),step['charges'])))
            if method=='cache' and clock=='sequence':
                memory[s.canonical([x[:j],y[:j]])]=(prior,s.canonical(step))
        survivors=prior
        last=n
        bank=dict(trace=trace,theta=sha,proposals=final[0],utility=final[1])
        s.same(bank,target['bank'],'learned evidence or survivor state')
        size=0
        if method=='cache':
            size=sum(len(key)+payload(starts)+len(stat) for key,(starts,stat) in memory.items())
        if method=='retain':
            size=8+payload(survivors)
        if method=='statistics':
            size=8+2*8+totals[1].nbytes
        check(size==row['persistent'],'logical storage')
        bill=target['objective']['bill']
        counts.update(objective_paid_traces=bill[0],objective_synthetic_frames=bill[1],
                      likelihood_cells=bill[2])


def same_work(sessions):
    # The earlier mandatory results in a sequence only add a collapse count to
    # a step receipt. They cannot change the inherited ballots.
    for service,caps in CLOCKS.items():
        calls=sessions[service]
        for n in map(str,caps):
            r,c,z,f,a=[calls[t][n] for t in METHODS[:5]]
            for other in [c,z]:
                check(all(other[k]==r[k] for k in ('raw','head','sha','bytes')),
                      'generic cache or replay result')
                check(other['work']['objective']==r['work']['objective'],'ranking replay')
                check(other['work']['key']==r['work']['key'],'selected ballots')
            s.same(c['work'],r['work'],'cache trace and nomination')
            s.same(f['work'],a['work'],'statistics and pooled evidence')
            check(f['raw']==a['raw'] and f['head']==a['head'],'statistics deployment')
    for method in METHODS:
        pair=[v[method]['32'] for v in sessions.values()]
        for k in ('raw','bytes','head','sha'):
            s.same(pair[0][k],pair[1][k],'one final result')
        if method in METHODS[:5]:
            check(pair[0]['work']['objective']==pair[1]['work']['objective'],'single-call ranking')
        else:
            s.same(pair[0]['work'],pair[1]['work'],'single conventional')


def executable(model,tape,n,row,actual,target,ok,errors,maximum):
    mode,votes=model
    raw=row['raw']
    check(row['bytes']==len(raw.encode()),'serialized size')
    proof.topology(raw,mode,s.ranks(votes),'intact')
    x,y=tape['x'][:n],s.flatten(tape['y'][:n])
    z,traits=vm.vm(raw,tuple(map(tuple,x)))
    predicted,_=vm.vm(raw,tuple(map(tuple,target['x'])))
    check(z==s.signals(x,mode,votes) and predicted==s.signals(target['x'],mode,votes),'service VM')
    check(row['head']==actual['head'],'calibration binding')
    values,diff=grades.compare(actual,raw,z,y,predicted,bytes(s.flatten(target['p'])),ok)
    errors|=Counter(diff)
    maximum|=Counter(traits)
    return values['q']


def verify_tape(tape):
    orders.verify(tape)
    x,y=tape['x'],tape['y']
    check(len(tape['log'])==30,'acquisition length')
    for i,step in enumerate(tape['log'],2):
        info=step['work']
        check(info['words'][info['chosen']]==x[i] and
              info['chosen']==max(range(6),key=info['utility'].__getitem__),'actual purchase')
        check(step['before']==s.digest([x[:i],y[:i],x[i],info]),'purchase provenance')


def case(index,tape,record,models,scored,target,draw_cache,counts,book,errors,maximum,charges,unique):
    verify_tape(tape)
    check(record['sha']==tape['sha'],'paid prefix')
    if scored:
        check(scored['sha']==tape['sha'] and set(scored['runs'])==set(CLOCKS),'grades')
    sessions=record['runs']
    check(set(sessions)==set(CLOCKS),'two service demands')
    same_work(sessions)
    turns,forecasts={},{}
    rows={}
    for clock,caps in CLOCKS.items():
        head=(index+3*int(clock=='single'))%7
        jobs=sessions[clock]
        check(jobs['order']==list(METHODS[head:]+METHODS[:head]),'rotation')
        check(set(jobs)==set(METHODS)|{'order'},'service coverage')
        if scored:
            check(set(scored['runs'][clock])==set(METHODS),'judged services')
        for method in METHODS:
            if method in METHODS[:5]:
                replay(method,clock,jobs[method],tape,models,turns,forecasts,book[clock][method])
            check(set(jobs[method])==set(map(str,caps)),'decision deadlines')
            if scored:
                check(set(scored['runs'][clock][method])==set(map(str,caps)),'grade deadlines')
            spent=0.
            ok=orders.eligible(tape['cost'],10)
            for n in caps:
                obj=jobs[method][str(n)]
                x,y=tape['x'][:n],tape['y'][:n]
                check(obj['sha']==s.digest([x,y]),'deadline lock')
                if method=='score':
                    ref=score(x,y)
                    s.same(obj['work'],dict(details=ref),'conventional counts')
                    graph=False,orders.score(tape,n)
                elif method=='projection':
                    d=obj['work']['details']
                    graph=d['project']
                    book[clock][method].update(objective_paid_traces=d['trajectories'],
                         objective_synthetic_frames=d['goal_frames'],likelihood_cells=d['cells'])
                else:
                    graph=edit.graph(obj['work']['key'])
                if method in METHODS[5:]:
                    check(obj['persistent']==0,'no retained data')
                fee=obj['fee']
                orders.timing([fee])
                spent+=fee['cpu']
                ok=ok and spent<=5 and orders.eligible(fee,5)
                check(obj['ok'] is ok and obj['spent']==spent,'cumulative cap')
                q=None
                if scored:
                    actual=scored['runs'][clock][method][str(n)]
                    q=executable(graph,tape,n,obj,actual,target,ok,errors,maximum)
                    charges.append(actual['cost'])
                    unique.add(obj['raw'])
                    counts.update(executions=1,paid_bits=n*8,goal_bits=3072,ineligible=int(not ok))
                rows[clock,method,n]=(fee,obj['persistent'],q,s.digest(obj['raw'].encode()))
    for n in CLOCKS['sequence']:
        check_utility(sessions['sequence'],n,tape['x'][:n],tape['y'][:n],draw_cache,counts,errors)
    counts.update(turns=len(turns),forecasts=len(forecasts))
    return rows


def summary(rows,clock,method,setup):
    caps=CLOCKS[clock]
    tag=('learned' if method in METHODS[:5] else 'ordinary' if method=='projection' else None)
    def times(name):
        charges=[record[clock,name,n][0] for record in rows.values() for n in caps]
        loading=([x['learned'] for x in setup] if name in METHODS[:5] else
                 [x['ordinary'] for x in setup] if name=='projection' else [])
        by_group=[math.fsum(record[clock,name,n][0]['cpu'] for (h,_),record in rows.items()
                            if h==g for n in caps)+price(loading,[])/8 for g in s.GROUPS]
        return price(loading,charges),orders.timing(charges),by_group,price(loading,[])
    total,meter,group,load=times(method)
    retained,_,ref,_=times('retain')
    table={}
    for n in caps:
        alt=[record[clock,method,n] for record in rows.values()]
        kept=[record[clock,'retain',n] for record in rows.values()]
        delta=[b[2]-a[2] for a,b in zip(alt,kept)]
        by_law={}
        for law in s.CASES:
            by_law[law]=math.fsum(v[clock,method,n][2] for (_,k),v in rows.items() if k==law)/8
        table[str(n)]=dict(q=math.fsum(a[2] for a in alt)/40,by_law=by_law,
             min_delta=min(delta),max_delta=max(delta),retain_harm=sum(v<-.005 for v in delta),
             opposite_harm=sum(v>.005 for v in delta),mean_delta=math.fsum(delta)/40,
             programs_changed=sum(a[3]!=b[3] for a,b in zip(alt,kept)),
             ties=sum(v==0 for v in delta),cpu=math.fsum(a[0]['cpu'] for a in alt),
             min_payload=min(a[1] for a in alt),max_payload=max(a[1] for a in alt))
    return dict(loading=tag,setup_cpu=load,cost=meter,service_cpu=total,group_cpu=group,
                retain_saving_fraction=1-retained/total,
                retain_ten_pct_groups=sum(a<=.9*b for a,b in zip(ref,group)),
                retain_faster_groups=sum(a<b for a,b in zip(ref,group)),
                meets_each=min(a['min_delta'] for a in table.values())>=-.005,
                meets_deadline_means=min(a['mean_delta'] for a in table.values())>=-.005,
                by_deadline=table)


def run(root=ROOT,draw_cache=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tapes,records,graded=[s.read(root,name) for name in ('tapes-two','service','served')]
    setup=json.loads((root/'service-setup.json').read_bytes())
    check(len(setup)==1,'expected one service load')
    for key in ('ordinary','learned'):
        orders.timing(v[key] for v in setup)
    held,goals=orders.held(root)
    params=late.weights(root)
    book={clock:{m:Counter() for m in METHODS} for clock in CLOCKS}
    counts,errors,maximum=Counter(),Counter(),Counter()
    charges,programs=[],set()
    rows={}
    for j,k in enumerate(s.KEYS):
        rows[k]=case(j,tapes[k],records[k],params[k[0]],graded[k],held[k],draw_cache,
                     counts,book,errors,maximum,charges,programs)
    summary_all={c:{m:summary(rows,c,m,setup) for m in METHODS} for c in CLOCKS}
    counts.update(distinct_programs=len(programs),transitions=15650*len(programs))
    commitments={k:s.digest(list(values.values())) for k,values in [
                     ('acquired',tapes),('sessions',records),('graded',graded)]}
    commitments.update(goal=goals['archive'],setup=s.digest(setup))
    price_book=dict(actions=40*32*11,requests=40*32,tokens=40*32*9,replies=40*32*8)
    prior=json.loads((root/'tapes-two-setup.json').read_bytes())
    return dict(maximum=maximum,counts=counts,errors=errors,record=commitments,
                budget=price_book,acquire=orders.timing(v['cost'] for v in tapes.values()),
                acquire_setup=orders.timing(prior),grade=orders.timing(charges),
                time=summary_all,work=book)


if __name__=='__main__':
    print(s.canonical(run()).decode())
