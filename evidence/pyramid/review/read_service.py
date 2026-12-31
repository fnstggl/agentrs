"""Independent Stars service replay on charged acquisitions. No application launches."""
from collections import Counter
import math
from pathlib import Path
import sys
import numpy as np
from pyramid.review import read_terrain as t,read_programs as programs

check=t.check
CADENCE={'stream':(4,8,16,32),'once':(32,)}
METHOD=('fresh','cache','incremental','replay')


def deadline(x,y):
    """Identify membership questions from the physical pulses, padded slots included."""
    n=len(x)
    check(n in CADENCE['stream'] and len(y)==n,'deadline')
    ans=np.array(y,dtype=int)
    if ans[0,0]==7:
        ans=7-ans
    if ans[2,0]==3:
        choices=[dict(kind='tap',tap=i) for i in range(1,27)]
        fits=[spec for spec in choices if np.array_equal(t.forecast(spec,x[:4]),ans[:4])]
        check(len(fits)==1,'tap diagnostic')
        return fits[0],[],0
    check(ans[2,0]==2 and ans[2,1] in (3,4),'detector')
    carry=bool(ans[2,1]==4)
    pairs={}
    flags=[]
    for order,reply in zip(x[3:27],ans[3:27],strict=True):
        pulses=np.asarray(order)-3
        bits=reply-3
        if carry:
            pulses=pulses.cumsum(0)
            bits=bits.cumsum()
        for delta,bit in zip(pulses,bits,strict=True):
            check(bit in (-1,0),'comparison reply')
            flags.append(bool(bit==0))
            if not delta.any():
                check(bit==0,'padding')
                continue
            left,=np.flatnonzero(delta<0)
            right,=np.flatnonzero(delta>0)
            size=int(delta[right])
            check(size in (1,3) and delta[left]==-size,'pulse')
            key=(size,int(left),int(right))
            check(key not in pairs,'unique pulse')
            pairs[key]=bool(bit==0)
        if sum(v for (s,a,_),v in pairs.items() if s==3 and a==0)>8:
            check(not carry,'flat detection')
            return dict(kind='flat'),flags,len(pairs)
    def divide(pool,scale):
        size=len(pool)//3
        leftover=list(pool)
        for _ in range(2):
            first=leftover[0]
            visible={j:pairs[scale,first,j] for j in leftover[1:] if (scale,first,j) in pairs}
            group=[first]+[j for j in visible if visible[j]]
            unmeasured=[j for j in leftover[1:] if j not in visible]
            group.extend(unmeasured[:size-len(group)])
            check(len(group)==size,'completion size')
            leftover=[j for j in leftover if j not in group]
            yield group
        yield leftover
    order=[w for group in divide(t.WIRES,3) for triple in divide(group,1) for w in triple]
    return dict(kind='carry' if carry else 'drop',order=order),flags,len(pairs)


def incremental(spec,flags,n):
    if n==32 or spec['kind'] in ('tap','flat'):
        return dict(done=spec,n=n)
    return dict(n=n,carry=spec['kind']=='carry',flags=flags)


def refit(spec,x,y):
    z=t.forecast(spec,x)
    a=int((z!=y).sum())
    b=int((7-z!=y).sum())
    return int(b<a),min(a,b)


def validate(previous,x,y):
    if not previous:
        return False,0,'empty'
    if previous['miss']:
        return False,0,'dirty'
    start=previous['n']
    z=t.forecast(previous['spec'],x[start:],previous['head'])
    hit=np.array_equal(z,y[start:])
    return bool(hit),int(z.size),'match' if hit else 'conflict'


def expected(tape,method,steps,proposals):
    # No later observations are needed for a cache replay through n.
    prev={}
    saved={}
    output={}
    for n in steps:
        spec,flags,meaningful=proposals[n]
        x,y=tape['x'][:n],tape['y'][:n]
        effective='cache' if method=='replay' else method
        hit=False
        validation=0
        status='off'
        parse=len(flags)
        active=meaningful
        init=0
        if effective=='incremental':
            if 'flags' in saved:
                check(flags[:len(saved['flags'])]==saved['flags'] and
                      saved['carry']==(spec['kind']=='carry'),'comparison continuity')
            if 'done' in saved:
                check(spec==saved['done'],'settled incremental rules')
            saved=incremental(spec,flags,n)
            parse-=prev.get('flags',0)
            active-=prev.get('active',0)
            if not prev and spec['kind']!='tap':
                # Four physical comparisons are decoded once by the initial
                # solver and again by the incremental data pass.
                init=4
        elif effective=='cache':
            hit,validation,status=validate(prev,x,y)
            if hit:
                spec=prev['spec']
                parse=active=0
        head,miss=refit(spec,x,y)
        work=dict(checks=parse+validation,validation=validation,bootstrap=init,
                  comparisons=active,padding=parse-active,head_frames=4*n,
                  inner_requests=1,hits=int(hit),dirty=int(status=='dirty'),
                  conflicts=int(status=='conflict'))
        prev=dict(spec=spec,miss=miss,n=n,head=head,flags=len(flags),active=meaningful)
        output[n]=dict(prev,work=work,kept=saved if method=='incremental' else None)
    return output


def message(record,expected,method,n,j):
    graph=record['reply']['graph']
    spec,size=programs.recover(graph['raw'])
    lock=t.sha(graph['raw'].encode())
    wanted=dict(raw=graph['raw'],spec=expected['spec'],sha=lock,
                nodes=size[0],cells=size[1],units=size[2])
    check(graph==wanted and spec==expected['spec'],'program and charged graph')
    reply=dict(graph=graph,head=expected['head'])
    cache=dict(graph=graph,head=expected['head'],n=n,clean=not expected['miss'])
    save=expected['kept'] if method=='incremental' else cache if method=='cache' else None
    keep_size=len(t.raw(save)) if save else 0
    items=dict(reply=reply,sha=t.sig(reply),orders=n,hit=bool(expected['work']['hits']),
               miss=expected['miss'],checks=expected['work']['checks'],stored=keep_size,
               sent=len(t.raw(reply)))
    if method=='replay':
        items['reexecutions']=j+1
    check({k:v for k,v in record.items() if k not in ('ok','prices','prefix','cost','total')}==items,
          'service payload or work')
    return lock


def step_summary(case,accum,record,expected,n,j,grades,goal,ok,method,steps):
    s=expected[n]
    lock=message(record,s,method,n,j)
    spec=s['spec']
    paid=t.forecast(spec,case['x'][:n])
    held=t.forecast(spec,goal['x'])
    obs=np.asarray(case['y'][:n])
    value=programs.score(paid,obs,held,np.asarray(goal['y']),ok,lock)
    check(value=={k:v for k,v in grades.items() if k!='cost'},'deployed score')
    check((value['head'],value['paid_wrong'])==(s['head'],s['miss']),'head')
    t.legal(grades['cost'])
    values=accum['totals']
    work=accum['all_steps']
    values.update(requests=1,hits=record['hit'],dirty=s['work']['dirty'],conflicts=s['work']['conflicts'],
                  sent=record['sent'],state_sum=record['stored'],logged_checks=record['checks'],
                  missed_paid=s['miss'],goal_wrong=1536-value['hits'],over_limit=not ok,
                  cpu=record['cost']['cpu'],wall=record['cost']['wall'])
    if n==32:
        values['terminal_bytes']+=record['stored']
    values['peak_bytes']=max(values['peak_bytes'],record['stored'])
    values['peak_kib']=max(values['peak_kib'],record['cost']['kib'])
    for cap in (steps[:j+1] if method=='replay' else (n,)):
        work.update(expected[cap]['work'])
    hits=accum['by_deadline'].setdefault(str(n),Counter())
    hits.update(missed_paid=s['miss'],goal_hits=value['hits'],cache_hits=int(record['hit']),
                exact=int(value['hits']==1536),cost=record['cost']['cpu'])
    return lock


def compare(totals):
    out={}
    for left,right in (('incremental','fresh'),('incremental','cache'),('cache','replay'),('cache','fresh')):
        diffs=[a-b for a,b in zip(totals[left],totals[right],strict=True)]
        out[left+'_minus_'+right]=dict(cpu=math.fsum(diffs),
            groups_faster=sum(math.fsum(diffs[k:k+5])<0 for k in range(0,40,5)),
            cases_faster=sum(d<0 for d in diffs),
            changed_cpu=math.fsum(d for i,d in enumerate(diffs) if i%5>=3),
            changed_groups_faster=sum(math.fsum(diffs[k+3:k+5])<0 for k in range(0,40,5)))
    return out


def audit(root):
    locks={}
    def read(name):
        return t.get(root,name,locks)
    cases,repeat,goals,results=[read(s) for s in ('tapes-stars','audit-stars','goals','service-results')]
    summaries={c:{m:dict(totals=Counter(),all_steps=Counter(),by_deadline={}) for m in METHOD}
               for c in CADENCE}
    # Stream each measurement file by method to limit resident memory.
    known=[]
    execs=[set() for _ in t.INDEX]
    for key,case,a,goal,out in zip(t.INDEX,cases,repeat,goals,results,strict=True):
        t.exercise(case,a,'stars')
        truth,flip=t.truth(*key)
        check(goal['x']==t.fresh(key[0]) and t.forecast(truth,goal['x'],flip).tolist()==goal['y'],
              'held recording')
        check(out['sha']==case['sha'] and out['arms'].keys()==CADENCE.keys(),'result')
        known.append({n:deadline(case['x'][:n],case['y'][:n]) for n in CADENCE['stream']})
    hashes={}
    paired={}
    all_hits=Counter()
    for cadence,steps in CADENCE.items():
        bills={}
        for method in METHOD:
            bills[method]=[]
            archives=read('service-'+method+'-'+cadence)
            for i,row in enumerate(archives):
                case=cases[i]
                check(row['sha']==case['sha'] and row['method']==method and row['mode']==cadence,
                      'tape membership')
                grades=results[i]['arms'][cadence]
                check(set(grades)==set(METHOD) and set(row['records'])==set(grades[method])==
                      set(map(str,steps)),'records')
                elapsed=0.
                computed=expected(case,method,steps,known[i])
                for j,n in enumerate(steps):
                    u=row['records'][str(n)]
                    elapsed+=u['cost']['cpu']
                    ok=t.legal(u['cost']) and t.legal(case['cost'],10) and elapsed<=5*len(steps)
                    check(u['prefix']==t.sig([case['x'][:n],case['y'][:n]]) and
                          u['prices']==t.charge(n) and u['total']==elapsed and u['ok']==ok,'deadline')
                    lock=step_summary(case,summaries[cadence][method],u,computed,n,j,
                             grades[method][str(n)],goals[i],ok,method,steps)
                    hashes[i,cadence,method,n]=u['sha']
                    execs[i].add(lock)
                    if method=='cache' and cadence=='stream':
                        all_hits[case['k']]+=int(u['hit'])
                bills[method].append(elapsed)
            summaries[cadence][method]['cpu_by_law']={name:math.fsum(bills[method][k::5])
                                                        for k,name in enumerate(t.LAWS)}
            del archives
        paired[cadence]=compare(bills)
    drift=Counter()
    for i,result in enumerate(results):
        check(execs[i]==set(result['execution']),'unique graded programs')
        for duration in result['execution'].values():
            t.legal(duration)
        for m in METHOD:
            check(hashes[i,'stream',m,32]==hashes[i,'once',m,32],'last request differs')
        for cadence,steps in CADENCE.items():
            for n in steps:
                def stamp(m):
                    return hashes[i,cadence,m,n]
                check(stamp('fresh')==stamp('incremental') and stamp('cache')==stamp('replay'),
                      'required identities')
                if stamp('fresh')!=stamp('cache'):
                    drift[cadence+'-'+str(n)]+=1
    return dict(measurements=len(hashes),charges_per_policy=t.charge(40*32),
        acquisition_cpu=math.fsum(c['cost']['cpu'] for c in cases),
        unique_grader_programs=sum(map(len,execs)),cache_vs_fresh_reply_changes=drift,
        stream_cache_hits=all_hits,summary=summaries,paired=paired,inputs=locks)


if __name__=='__main__':
    print(t.raw(audit(Path(sys.argv[1]) if len(sys.argv)>1 else Path(t.__file__).resolve().parents[1])).decode())
