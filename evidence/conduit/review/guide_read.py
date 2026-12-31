"""Internal audit of learned junction guidance, interventions and final scores."""
from collections import Counter,defaultdict
from pathlib import Path
import ctypes as ct
import json,gzip
from functools import lru_cache
import numpy as np
from conduit.review import conduit_math as c,conduit_forecast as fc
from conduit.review import conduit_pilot_read as pilot
from conduit.review.conduit_routes import equivalence

ROOT=Path('conduit')
STORE=Path('work/.cache/conduit')
BUYERS=('uniform','design')
RELEASE=('guided','retrace','marginal','blank','unguided','rotated','rehearsal',
         'permute','product','broad')
FRESH=('guided','marginal','unguided','product','broad')
EDITS=('guide-cut','guide-sham','guide-restore')
ALL=set(RELEASE+EDITS+tuple(key+'-cold' for key in FRESH))
check=c.check


def priors():
    baseline=fc.load(ROOT,STORE/'practice')
    raw=gzip.decompress((ROOT/'deletion.json.gz').read_bytes())
    history=json.loads(raw)
    check(c.dump(history)==raw and [row['g'] for row in history]==list(baseline),'trained histories')
    out={}
    for row in history:
        g=row['g']
        snapshots=row['snapshots']
        data=json.loads((STORE/'deletion'/str(g)/'1000.json').read_bytes())
        check(data['g']==g and data['n']==1000,'training cap')
        z=dict(blank=baseline[g]['prior0'],marginal=baseline[g]['live'],unguided=None)
        check(fc.digest(*z['blank'])==snapshots['0']['true'],'start')
        for name,source in [('guided','true'),('rotated','shift'),('rehearsal','repeat')]:
            theta=[np.asarray(m,dtype=float) for m in data['src'][source][0]]
            check(fc.digest(*theta)==snapshots['1000'][source]==
                  row['log'][-1]['mode'][source]['weights'],'practice lock')
            z[name]=theta
        out[g]=z
    return out


def transform(x,y,params,arm):
    z,t,opening=fc.signs(x,y)
    mode=1+int(np.all(opening<0))
    matrix=np.zeros((60,60))
    zero=np.zeros(60)
    if params is None:
        return mode,zero,matrix
    features=fc.network_inputs(z,t,opening)
    def layer(i):
        w,b,v=params[3*i:3*i+3]
        return (np.tanh(features[i]@w+b)@v).ravel()
    main,pair=layer(1),layer(2)
    i,j=fc.I,fc.J
    if arm=='product':
        pair=main[i]*main[j]
    if arm=='permute':
        order=np.random.Generator(np.random.PCG64(80875)).permutation(30)
        both=np.concatenate([order,30+order])
        main=main[both]
        matrix[i,j]=pair
        matrix[j,i]=pair
        pair=matrix[both[i],both[j]]
    def standard(u):
        return np.clip((u-u.mean())/max(1.e-6,u.std()),-3,3)
    matrix[i,j]=standard(pair)
    matrix[j,i]=matrix[i,j]
    return mode,standard(main) if mode==2 else zero,matrix


@lru_cache(maxsize=None)
def cpp(lib):
    replay=ct.CDLL(str(lib.resolve())).guide_paths
    ints=ct.POINTER(ct.c_int)
    reals=ct.POINTER(ct.c_double)
    replay.argtypes=[ints,ints,reals,reals,ct.c_int,ct.c_int,ct.c_int,ints,reals,ints]
    replay.restype=None
    return replay


def reconstruct(lib,x,y,mode,s,a,broad):
    n=128 if broad else 64
    p=(ct.c_int*(34*n))()
    v=(ct.c_double*n)()
    ints=lambda z:(ct.c_int*np.size(z))(*np.ravel(z))
    reals=lambda z:(ct.c_double*np.size(z))(*np.ravel(z))
    first=(ct.c_int*30)()
    cpp(lib)(ints(x),ints(y),reals(s),reals(a),len(x),mode,broad,p,v,first)
    rows=[]
    rejected=0
    for i,line in enumerate(np.asarray(p).reshape(n,34).tolist()):
        rows.append(dict(p=line[:30],score=v[i],miss=line[30],improved=line[31],accept=line[32]))
        rejected+=line[33]
    return rows,rejected,list(first)


def history(lib):
    models=priors()
    stats=Counter()
    locks={}
    raw_first=defaultdict(Counter)
    for buyer in BUYERS:
        cases=[]
        for t,r in zip(c.read(ROOT,'buy-'+buyer),c.read(ROOT,'revise-'+buyer),strict=True):
            g=t['g']
            check(t['sha']==r['sha']==c.sha([t['x'],t['y']]),'source join')
            summary=[]
            for name in sorted(ALL-set(EDITS)):
                arm=r['arms'][name]
                label=name.removesuffix('-cold')
                par=models[g].get(label,models[g]['guided'])
                check((fc.digest(*par) if par is not None else None)==arm['prior'],'arm weight')
                cap=16 if name==label else 32
                x,y=t['x'][:cap],t['y'][:cap]
                check(c.sha([x,y])==arm['prefix'],'scoped')
                wire=fc.single(x,y)
                w=arm['work']
                if wire is not None:
                    check(arm['spec']==[0,[wire]] and w==dict(error=0,singles=30),'single')
                    stats['single']+=1
                else:
                    mode,s,a=transform(x,y,par,label)
                    check(fc.digest(s,a)==w['weights'],('standardized links',buyer,g,t['k'],name))
                    rows,j,first=reconstruct(lib,x,y,mode,s,a,label=='broad')
                    check(rows==w['bank'],('proposals',buyer,g,t['k'],name))
                    if label in ('guided','unguided'):
                        early=[mode,first]
                        before=c.feature(early,t['x'])
                        check(int(np.count_nonzero((before[:cap]^y[0][0])!=y))==w['error'],'raw minimum')
                        if label=='unguided':
                            check(early==arm['spec'],'unguided ordering')
                        else:
                            # Only now expose evaluation labels, never to the solver.
                            goal=c.goals(g)
                            prediction=c.feature(early,goal)
                            truth=c.actual(g,t['k'],goal)
                            for phase,n in ([('fresh',32)] if cap==32 else [('initial',16),('frozen',32)]):
                                value=raw_first['/'.join((buyer,t['k'],phase))]
                                head=c.fit(before[:n],t['y'][:n])
                                value['hits']+=int(np.count_nonzero((prediction^head)==truth))
                                value['changed_programs']+=int(early!=arm['spec'])
                                value['cases']+=1
                    stats['chains']+=len(rows)
                    stats['trials']+=len(rows)*(4096 if label=='broad' else 8192)
                    stats['rejected_records']+=j
                    stats['proposal_updates']+=sum(v['improved'] for v in rows)
                    stats['accepted_steps']+=sum(v['accept'] for v in rows)
                    stats['launches']+=1
                summary.append([name,arm['prefix'],arm['prior'],c.sha(w)])
            cases.append(summary)
        locks[buyer]=c.sha(cases)
    return dict(stats=stats,locks=locks,earliest_trial=dict(raw_first))


def reward(wiring,mode,s,a):
    timed=[t+(30 if i<12 and mode==2 else 0) for i,t in enumerate(wiring)]
    acc=0.
    for t in timed:
        acc+=float(s[t])
    departures=[]
    for h in range(4):
        for lane in range(3):
            first=6*h+2*lane
            prev=6*h+(2*lane-1)%6
            edge=first+6
            group=[]
            for u in (first,prev):
                for v in (edge,edge+1):
                    group.append(float(a[timed[u],timed[v]]))
            acc+=(group[0]+group[1]+group[2]+group[3])/2
            if h==1:
                departures.extend([group[0]+group[2],group[1]+group[3]])
    order=sorted(range(6),key=lambda t:-departures[t])
    second=next(i for i in order if i//2!=order[0]//2)
    return acc,[12+order[0],12+second]


def offers():
    stats=Counter()
    models=priors()
    for buyer in BUYERS:
        for t,r in zip(c.read(ROOT,'buy-'+buyer),c.read(ROOT,'revise-'+buyer),strict=True):
            for name in sorted(ALL-set(EDITS)):
                z=r['arms'][name]
                if not z['spec'][0]:
                    continue
                arm=name.removesuffix('-cold')
                n=16 if arm==name else 32
                par=models[t['g']]
                mode,s,a=transform(t['x'][:n],t['y'][:n],par.get(arm,par['guided']),arm)
                w=z['work']
                check(w['weights']==fc.digest(s,a) and z['spec'][0]==mode,'inputs')
                for i,b in enumerate(w['bank']):
                    val,pair=reward(b['p'],mode,s,a)
                    check(val==b['score'],'affinity')
                    stats['path_scores']+=1
                    if i==w['index']:
                        check(pair==w['target'],'swap target')
                        stats['targets']+=1
    return dict(stats)


def canonical(spec):
    # Reconstruct shared nodes, independent of the serialized operation list.
    ops=[]
    cells=[]
    slots={}
    def build(name,*args):
        key=(name,)+args
        if name=='write' or key not in slots:
            slots[key]=len(ops)
            ops.append(key)
        return slots[key]
    def cell():
        cells.append(0)
        return len(cells)-1
    def latch(test,v):
        j=cell()
        last=build('read',j)
        build('write',j,build('select',test,v,last))
        return last
    timer=build('read',cell())
    build('write',0,build('gather',timer,(1,2,0)))
    end=build('compare',timer,build('constant',2))
    pulse=build('input')
    off,on=[build('constant',j) for j in (0,1)]
    chunks=[latch(build('compare',timer,j),pulse) for j in (off,on)]+[pulse]
    def load(bit):
        mask=1<<(bit%10)
        return build('gather',chunks[bit//10],tuple(int((v&mask)!=0) for v in range(1024)))
    def mux(test,a,b):
        return build('select',build('compare',test,on),a,b)
    kind,p=spec
    if kind==0:
        out=load(p[0])
    else:
        check(kind in (1,2) and sorted(p)==list(range(30)),'mode')
        lanes=None
        for layer in range(5):
            opened=list(map(load,p[6*layer:6*(layer+1)]))
            if layer:
                opened=[mux(lanes[j//2],opened[j],off) for j in range(6)]
            lanes=[mux(opened[j],on,opened[j-1]) for j in (0,2,4)]
            if layer==1 and kind==2:
                lanes=[latch(end,u) for u in lanes]
        out=mux(lanes[0],on,mux(lanes[1],on,lanes[2]))
    return c.dump(dict(nodes=ops,out=out,initial=cells)).decode()


def bitplane(x):
    v=np.asarray(x)
    old=c.delayed(v)
    frames=np.column_stack((v.ravel(),old.ravel()))
    def pack(z):
        return int.from_bytes(np.packbits(z,bitorder='little').tobytes(),'little')
    return [pack((frames[:,t]>>i)&1) for t in range(2) for i in range(30)]


def play(p,mode,x):
    # Python integer bitsets over every order and tick.
    last=[-1]*3
    for k in range(5):
        active=[0,0,0]
        shift=30 if k<2 and mode==2 else 0
        for j,e in enumerate(p[k*6:k*6+6]):
            active[(j//2+j%2)%3]|=last[j//2]&x[e+shift]
        last=active
    return last[0]|last[1]|last[2]


def pack(t):
    return int.from_bytes(np.packbits(np.ravel(t),bitorder='little').tobytes(),'little')


def inspect_bank(w,mode,inputs,cap,stats):
    tape,y,goals,truth,initial=inputs
    results={}
    for age in ((16,32) if cap==16 else (32,)):
        endpoint='fresh' if cap==32 else 'initial' if age==16 else 'frozen'
        results[endpoint]=[]
    for row in w['bank']:
        p=row['p']
        check(sorted(p)==list(range(30)) and all(type(i) is int for i in p),'assignment')
        paid=play(p,mode,tape)^y
        wrong=play(p,mode,goals)^truth
        counts={n:(paid&((1<<(n*8))-1)).bit_count() for n in (16,32)}
        miss=counts[cap] if not initial else cap*8-counts[cap]
        check(row['miss']==miss,'observed disagreements')
        for endpoint,v in results.items():
            n=16 if endpoint=='initial' else 32
            head=int(counts[n]>4*n)
            v.append(wrong.bit_count() if head else 4096-wrong.bit_count())
        stats['finalists']+=1
    return results


def ranking(w,utilities):
    missed=[r['miss'] for r in w['bank']]
    best=min(missed)
    tie=[i for i,m in enumerate(missed) if m==best]
    i=max(tie,key=lambda j:w['bank'][j]['score'])
    check(w['index']==i and w['error']==best,'selected on prefix')
    all_best=max(utilities)
    cost=min(x for x,v in zip(missed,utilities) if v==all_best)
    return dict(chosen=utilities[i],first=utilities[tie[0]],
                mean=sum(utilities[t] for t in tie)/len(tie),
                tied_max=max(utilities[t] for t in tie),any_max=all_best,
                min_misses=best,extra_paid=cost-best,tie_count=len(tie),
                tied=int(len(tie)>1),reranked=int(i!=tie[0]),
                better=int(utilities[i]>utilities[tie[0]]),
                worse=int(utilities[i]<utilities[tie[0]]))


def audit_arm(arm,tags,loads,t,name,stats):
    label=name.removesuffix('-cold')
    n=16 if name==label else 32
    x,y=t['x'][:n],t['y'][:n]
    check(arm['prefix']==c.sha([x,y]),'prefix')
    primary=tags['guided']
    if name in EDITS:
        check(arm['work']==dict(parent=primary['sha']) and
              arm['cost']==c.total(primary['cost'],arm['reissue']),'intervention charge')
        mode,perm=primary['spec']
        q=perm.copy()
        if mode and name!='guide-restore':
            i,j=[0,5] if name=='guide-sham' else primary['work']['target']
            q[i],q[j]=q[j],q[i]
        check(arm['spec']==[mode,q],'exchange')
        check(all(arm[k]==primary[k] for k in ('nodes','cells','charge','bytes')),'footprint')
        check((arm['raw']==primary['raw'])==(not mode or name=='guide-restore'),'edit byte effect')
        return
    key='blank' if label=='blank' else 'marginal' if label=='marginal' else 'survival'
    if label=='unguided':
        check(arm['load'] is None and arm['prior'] is None and arm['build']==arm['cost'],'no weights')
    else:
        join=(t['g'],key)
        check(arm['load']==loads.setdefault(join,arm['load']) and
              arm['cost']==c.total(arm['build'],arm['load']),'charged prior')
    if name=='retrace':
        check(all(v==primary[k] for k,v in arm.items() if k not in ('build','cost')),'identity')
    w=arm['work']
    wire=fc.single(x,y)
    if wire is not None:
        check(w==dict(singles=30,error=0) and arm['spec']==[0,[wire]],'single')
        return
    mode=2 if all(v[0]==y[0][0] for v in y) else 1
    chains=128 if label=='broad' else 64
    check(mode==arm['spec'][0] and w['singles']==30 and w['chains']==len(w['bank'])==chains and
          w['trials']==w['chains']*w['period']==524288 and
          w['seed']==(681149 if label=='broad' else 71469) and w['reward']==.24,'schedule')
    check(w['bank'][w['index']]['p']==arm['spec'][1],'stored winner')
    i,j=w['target']
    check(i in range(12,18) and j in range(12,18) and i//2!=j//2,'middle')
    check(all(0<=v[k]<w['period'] for v in w['bank'] for k in ('accept','improved')),'counter range')
    stats['entries']+=1


def assess(t,build,grade,stats,loads):
    pilot.tape(t)
    check(t['sha']==build['sha']==grade['sha'] and not grade['extras'],'join')
    arms=build['arms']
    check(set(arms)==set(grade['arms'])==ALL,'arms')
    c.eligible(grade['cost'])
    goal=c.goals(t['g'])
    truth,flip=c.draw(t['g'],t['k'])
    actual=c.feature(truth,goal)^flip
    check(grade['goal']==c.sha(goal.astype('<i4').tobytes()) and
          grade['gold']==c.sha(actual.tobytes()),'goal')
    floor=c.instant_floor(goal,actual)
    inputs=(bitplane(t['x']),pack(t['y']),bitplane(goal),pack(actual),t['y'][0][0])
    stats['tapes']+=1
    stats['acquisition_failed']+=int(not t['ok'])
    actions={}
    cache={}
    grades={}
    summary={}
    aliases=Counter()
    versions=[]
    for name in sorted(ALL):
        arm=arms[name]
        code=arm['spec']
        label=name.removesuffix('-cold')
        cap=16 if label==name else 32
        audit_arm(arm,arms,loads,t,name,stats)
        check(arm['raw']==canonical(code),'canonical bytes')
        pilot.validate(arm)
        stats['programs']+=1
        for k in ('nodes','cells','bytes','charge'):
            stats['max_'+k]=max(stats['max_'+k],arm[k])
        key=(arm['sha'],c.sha(code))
        if key not in cache:
            cache[key]=pilot.execute(arm,t['x'],goal,stats)
        paid,feature=cache[key]
        actions[name]=feature
        if truth[0]:
            same,common=equivalence(code,truth)
            aliases[name+':exact']=int(same)
            aliases[name+':shared']=common
            aliases[name+':timing']=int(code[0]==truth[0])
            aliases[name+':paid']=int(np.array_equal(paid[:cap]^flip,t['y'][:cap]))
            aliases[name+':goal']=int(np.array_equal(feature^flip,actual))
            check(not same or aliases[name+':goal'] and aliases[name+':paid'],'identity effect')
        if name not in EDITS:
            versions.append([name,arm['prefix'],arm['prior'],c.sha(arm['work'])])
        reports=grade['arms'][name]
        check(set(reports)==({'32'} if cap==32 else {'16','32'}),'calibration')
        if 'bank' in arm['work']:
            values=inspect_bank(arm['work'],code[0],inputs,cap,stats)
        for k,row in reports.items():
            n=int(k)
            q=pilot.score(t,arm,n,row,paid,feature,actual,floor,stats)
            phase='fresh' if cap==32 else ('initial' if n==16 else 'frozen')
            grades[label,phase]=q
            if 'bank' in arm['work']:
                metric=ranking(arm['work'],values[phase])
                check(metric['chosen']==row['hits'],'big-integer head')
                summary[label,phase]=metric
    for other in ('guide-restore','guide-sham','retrace'):
        check(np.array_equal(actions[other],actions['guided']),'identity effect')
        for k,v in grade['arms']['guided'].items():
            check(all(v[q]==grade['arms'][other][k][q] for q in
                     ('head','feature','mask','prediction','hits','q')),'same grade')
    if truth[0]:
        guided=arms['guided']['spec']
        for name in EDITS:
            same,common=equivalence(arms[name]['spec'],guided)
            check(same==(name!='guide-cut'),'intervention identity')
            aliases[name+':retained']=common
        a,b=actions['guided'],actions['guide-cut']
        aliases['raw_change']=int(np.count_nonzero(a!=b))
        for n in ('16','32'):
            g,d=[grade['arms'][tag][n] for tag in ('guided','guide-cut')]
            aliases['flips'+n]=int(g['head']!=d['head'])
            aliases['score_change'+n]=g['hits']-d['hits']
    return grades,summary,aliases,versions


def add_banks(cases):
    out={}
    for name,phase in sorted(cases[0]):
        incoming=[table[name,phase] for table in cases]
        sums={key:sum(item[key] for item in incoming) for key in incoming[0]}
        out.setdefault(name,{})[phase]=sums
    return out


def run():
    stats=Counter()
    measured={}
    for buyer in BUYERS:
        sources=[c.read(ROOT,kind+'-'+buyer) for kind in ('buy','revise','grade-revise')]
        info=defaultdict(list)
        test_case=defaultdict(Counter)
        scores=defaultdict(list)
        fingerprints=[]
        loads={}
        for t,r,g in zip(*sources,strict=True):
            try:
                results,bank,gaps,sig=assess(t,r,g,stats,loads)
                k=t['k']
                scores[k].append(results)
                if bank:
                    info[k].append(bank)
                    test_case[k].update(gaps)
                fingerprints.append(sig)
            except Exception as exc:
                raise ValueError((buyer,t['g'],t['k'])) from exc
        measured[buyer]=dict(scores={k:pilot.grouped(s) for k,s in scores.items()},
                             comparisons={k:add_banks(v) for k,v in info.items()},
                             aliases=dict(test_case),lock=c.sha(fingerprints))
    return dict(receipts=measured,stats=stats)


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('phase',choices=('paths','scores','offers'))
    cli.add_argument('--lib',type=Path,default=STORE/'guide_audit.so')
    args=cli.parse_args()
    result=history(args.lib) if args.phase=='paths' else offers() if args.phase=='offers' else run()
    print(c.dump(result).decode())
