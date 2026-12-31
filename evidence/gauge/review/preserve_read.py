"""Read the dependency-preservation screen using independently replayed prefix decisions."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np
from gauge.review import gauge_source as src, gauge_vm as vm, induct_read as first, induct_state as state
if __package__:
    from . import preserve_bank as p
else:
    import preserve_bank as p

check = src.check
ARMS = p.RANKS+p.OTHERS+state.CHANGES
STAGES = {(16,16):'16',(16,32):'frozen',(32,32):'cold'}


def expected(weights,scale):
    check(weights.dtype.kind=='i' and weights.shape==(18,3) and np.abs(weights).max()<=32
          and scale in (-1,1),'coefficients')
    token = np.arange(36)
    sign = 2*(token&1)-1
    drive,carry,change = weights[token//2].astype(int).T
    drive,change = drive*sign,change*sign
    # Match three distinct node addresses even when two arrays coincide.
    skeleton = [['input']]+[['gather',0,v.tolist()] for v in (drive,carry,change)]
    skeleton.extend([['combine',2,3],['affine',4,65,4192],['read',0],['combine',5,6],
                     ['gather',7,'prod'],['affine',1,32,3072],['combine',9,8],
                     ['gather',10,'tanh'],['write',0,11],['affine',11,scale,0]])
    code = src.canonical(dict(initial=[0],out=13,nodes=skeleton)).decode()
    compact = code.replace('"prod"','@product@').replace('"tanh"','@curve@')
    prod,curve,ptext,ctext = first.functions()
    h = src.sha(compact.replace('@product@',ptext).replace('@curve@',ctext).encode())
    units = len(skeleton)+3*len(token)+len(prod)+len(curve)
    check((len(skeleton),units)==(14,14652),'size')
    body = dict(weights=weights.tolist(),output=scale,sha=h,raw=compact,nodes=14,cells=1,units=units)
    # Index by previous emitted integer, accounting for reversal of the hidden coordinate.
    old = np.arange(-32,33)[:,None]*scale
    addr = (carry+change)*65+4192+old
    check(addr.min()>=0 and addr.max()<len(prod),'product domain')
    key = drive*32+3072+prod[addr]
    check(key.min()>=0 and key.max()<len(curve),'activation domain')
    output = scale*curve[key]
    direct = scale*state.nearest(32*np.tanh((drive*32+(carry+change)*old)/512))
    check(np.array_equal(output,direct),'all-state recurrence')
    return body,output


def transition(entry,weights,scale):
    body,answer = expected(weights,scale)
    check(src.canonical(body)==src.canonical({k:entry[k] for k in body}),'release template or lock')
    return answer


def charged(v,source,common,rank,edit):
    parts = [source['cost'],common,rank,v['release']]
    if edit:
        parts.append(v['change'])
        check('ranking' not in v,'reselect')
    for part in parts:
        src.cost(part)
    total = dict(cpu=sum(k['cpu'] for k in parts),wall=sum(k['wall'] for k in parts),
                 kib=max(k['kib'] for k in parts))
    check(total==v['cost'],'charged work')
    return src.cost(v['cost'],5)


def prefix(t,old,f,n,models,counts):
    g = t['g']-478100
    suffix = '-cold' if n==32 else ''
    x,y = t['x'][:n],t['y'][:n]
    v = old['arms']['live'+suffix]
    log = f['logs'][str(n)]
    check(log['prefix']==old['logs'][str(n)]['prefix']==src.sha([x,y]),'initial decisions')
    src.cost(log['all'])
    w,ids,chosen,z = p.reconstruct(v,x,y,log,g,models)
    # Recover the original signed coordinate as an extra check against the raw
    # precursor. Its descriptor hash and learned parameters were checked separately.
    sign = -1 if v['weights'][16][0]<0 else 1
    prev = first.transition(np.array(v['weights']),1,v)
    check(np.array_equal(z[0],sign*vm.execute(prev,x)) and v['output']==1,'origin')
    cases = {name:f['arms'][name+suffix] for name in ARMS}
    trans,ok = {},{}
    for name,r in cases.items():
        change = name in state.CHANGES
        if change:
            a,s = state.controls(w[chosen['both']],name)
            rank = cases['both']['ranking']
        else:
            j = chosen[name]
            check(j in ids and (r['chosen'],r['edit'])==(j,p.decode(j)),'choice binding')
            a,s,rank = w[j],1,r['ranking']
        trans[name] = transition(r,a,s)
        if not change:
            check(np.array_equal(vm.execute(trans[name],x),z[j]),'prefix execution')
        ok[name] = charged(r,v,log['common'],rank,change) and src.cost(t['cost'],10)
    counts.update(prefixes=1,graphs=len(ARMS),eligible_graphs=sum(ok.values()),source_reversals=int(sign<0),
                  candidates=72,distinct_coefficients=len(ids),rank_scores=72*len(p.RANKS),
                  distinct_paid_runs=len({z[i].tobytes() for i in ids}),both_untouched=int(chosen['both']==0))
    return w,ids,chosen,cases,trans,ok


def examiner(w,ids,chosen,t,goal,n,saved,counts):
    observed = p.all_states(w,t['x'])
    held = p.all_states(w,goal['x'])
    digest = src.sha(held.tobytes())
    true = (32*goal['a']+goal['b']*np.asarray(goal['z']))/3200
    results = {}
    for d in ((16,32) if n==16 else (32,)):
        h,_ = p.calibrate(observed[:,:d],t['y'][:d])
        q = 1-np.abs(p.apply(held,h)-true).mean((1,2))
        j = int(ids[q[ids].argmax()])
        expected_bank = dict(peak=float(q[j]),best=j,q=q.tolist(),raw=digest,
                             regret=float(q[j]-q[chosen['both']]))
        check(src.canonical(expected_bank)==src.canonical(saved[f'{n}/{d}']),'examiner')
        results[d] = q
        counts.update(examined=72,peak_ties=int((q[ids]==q[j]).sum()>1),
                      selected_peak=int(q[j]==q[chosen['both']]))
    if n==16:
        a,b = (results[k][ids] for k in (16,32))
        counts.update(peak_id_changes=int(a.argmax()!=b.argmax()),
                      disjoint_peak_sets=int(not np.any((a==a.max())&(b==b.max()))))
    return results


def outcomes(t,goal,n,result,grade,counts,edits,scores):
    w,ids,chosen,cases,trans,ok = result
    observed = {m:vm.execute(u,t['x']) for m,u in trans.items()}
    future = {m:vm.execute(u,goal['x']) for m,u in trans.items()}
    rename = lambda d: {('live' if m=='both' else m):v for m,v in d.items()}
    first.effects(rename(trans),rename(cases),rename({m:v[:n] for m,v in observed.items()}),
                  rename(future),edits)
    bank = examiner(w,ids,chosen,t,goal,n,grade['bank'],counts)
    for d,q in bank.items():
        values = []
        suffix = '-cold' if n==32 else ''
        prediction = grade['arms']['both'+suffix][str(d)]['prediction']
        for m in ARMS:
            entry = grade['arms'][m+suffix]
            check(set(entry)==set(map(str,bank)),'released deadlines')
            v = entry[str(d)]
            check(v['artifact']==cases[m]['sha'],'locked graph')
            vm.grade(v,observed[m][:d],future[m],np.asarray(t['y'][:d]),goal,ok[m],counts)
            if m in chosen and ok[m]:
                check(abs(v['q']-q[chosen[m]])<1.e-12,'selected grade vs examiner')
            if m in state.CHANGES:
                same = v['prediction']==prediction
                edits[m].update(graded=1,identical_prediction=int(same))
                if m in ('restore','sham'):
                    check(same,'restore/sham')
            values.append(v['q'])
        peak = float(q[ids].max())
        shared = float(((bank[16]+bank[32])/2)[ids].max()) if n==16 else peak
        scores[t['k'],STAGES[n,d]].append([*values,peak,shared])


def summarize(scores):
    report = {}
    for (law,horizon),rows in scores.items():
        arr = np.asarray(rows)
        check(arr.shape==(8,len(ARMS)+2),'history count')
        delta = arr[:,0,None]-arr[:,:len(ARMS)]
        rec = dict(means=arr.mean(0).tolist(),wins=(delta>0).sum(0).tolist(),losses=(delta<0).sum(0).tolist())
        if law in ('Filter','Flux'):
            rec['effects'] = {name:delta[:,ARMS.index(name)].tolist() for name in state.CHANGES[:3]}
        report.setdefault(law,{})[horizon] = rec
    return report


def panel(buyer,goals,models):
    tapes,prior,fit,graded = [src.read(s+'-'+buyer) for s in ('tapes','learn','preserve','grade-preserve')]
    replay = src.read('preserve-again-info') if buyer=='info' else [None]*len(tapes)
    counts,edits,scores = Counter(),defaultdict(Counter),defaultdict(list)
    for t,o,f,grade,goal,r in zip(tapes,prior,fit,graded,goals,replay,strict=True):
        check(t['sha']==o['sha']==f['sha']==grade['sha']==src.sha([t['x'],t['y']]),'full tape')
        check(t['prices']=={str(n):src.bill(n) for n in (16,32)},'observations')
        check(set(f['arms'])==set(grade['arms'])=={m+s for m in ARMS for s in ('','-cold')} and
              set(f['logs'])=={'16','32'} and grade['reference'] is None,'coverage')
        # Neither the later horizon nor goal data enter the prefix decision.
        releases = {n:prefix(t,o,f,n,None if models is None else models[t['g']-478100],counts)
                    for n in (16,32)}
        check(set(grade['bank'])=={'16/16','16/32','32/32'},'examiner scope')
        for n,res in releases.items():
            outcomes(t,goal,n,res,grade,counts,edits,scores)
        src.cost(grade['diagnostic'])
        check(set(grade['execution'])=={r['sha'] for r in f['arms'].values()},'execution')
        for fee in grade['execution'].values():
            src.cost(fee)
        counts['distinct_executed'] += len(grade['execution'])
        if r is not None:
            seals = {name:v['sha'] for name,v in f['arms'].items()}
            facts = {k:{m:v for m,v in rec.items() if m not in ('common','all')} for k,rec in f['logs'].items()}
            seal = src.sha([t['sha'],seals,facts])
            check(r==dict(g=t['g'],k=t['k'],sha=t['sha'],seal=seal,cost=r['cost'],actions=0),'replay')
            src.cost(r['cost'])
            counts['replays'] += 1
    max_cost = {c:max(v['cost'][c] for f in fit for v in f['arms'].values()) for c in ('cpu','wall','kib')}
    return dict(counts=counts,edits=edits,summary=summarize(scores),max_arm=max_cost,
                fit=src.sha(fit),grades=src.sha(graded),replay=src.sha(replay) if buyer=='info' else None)


if __name__=='__main__':
    root = Path(sys.argv[1]) if len(sys.argv)>1 else p.ROOT
    p.torch.set_num_threads(1)
    p.torch.use_deterministic_algorithms(True)
    models = None if str(root)=='archive' else {g:p.load(root,g) for g in range(8)}
    goals = src.read('goals')
    result = {b:panel(b,goals,models) for b in src.BUYERS}
    print(src.canonical(dict(order=ARMS,extra_means=['peak','shared_peak'],panels=result)).decode())
