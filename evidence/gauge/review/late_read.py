"""Reconstruct the reopening diagnostic from archived prefixes and model snapshots."""
from collections import Counter,defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import product
import gzip
import json
import sys
import numpy as np
from gauge.review import gauge_source as a, gauge_vm as vm, induct_state as state
from gauge.review import preserve_read as deploy, preserve_bank as bank

check = a.check
MODES = ('frozen','fresh','revised')
SPECIAL = tuple(product((3,4),('Filter','Flux'),(False,True)))
ALT = 518100


def orders(extra):
    first = list(range(16))
    out = dict(actual=list(range(32)),neutral=first+[0,1]*8,replay=first+first)
    if extra:
        out['withhold'] = list(range(24))+first[:8]
    else:
        out['late'] = first+first[:8]+list(range(16,24))
    return out


def bills(extra):
    out = {}
    for name,ix in orders(extra).items():
        for n in (24,32):
            count = len(set(ix[:n]))
            check(set(ix[:n])==set(range(count)) and ix[:16]==list(range(16)),'paid rows')
            out[name+str(n)] = dict(nominal=a.bill(n),used=a.bill(count),replay=a.bill(n-count))
    return out


def generated(g,k,words,pair=None):
    if pair is None:
        env = a.hidden(g,k)
    else:
        r,change = pair
        env = ((-4 if change else 4,)*4+(4,)*5,r,k=='Flux',50,34)
        check(words==a.OPEN*12+[[0]*8,[1]*8]*4,'late-design words')
    check(len(words)==32 and words[:2]==a.OPEN,'orders')
    u = a.stream(g+100000).random((32,8))
    y = [a.reply(env,w,v) for w,v in zip(words,u,strict=True)]
    goals = a.stream(g+200000).integers(36,size=(128,24)).tolist()
    z = [a.states(w,*env[:3]) for w in goals]
    return y,dict(a=env[3],b=env[4],x=goals,z=z),np.array([a.states(w,*env[:3]) for w in words])


def parameters(h):
    return state.load(state.ROOT,h,'live'),bank.load(bank.ROOT,h)['both']


def emit(v,x,y,h,params):
    check(v['proposer']==state.fingerprint(h,'live') and
          v['prior']==bank.records()[h]['methods']['both']['net'],'source identities')
    check(0<=v['index']<72 and all(len(v[k])==64 for k in ('forecast','candidates','scores')),'logs')
    if params is None:
        return deploy.transition(v,np.array(v['weights']),1)
    prior,ranker = params
    f,_,_ = state.features(x,y)
    r,w,_ = state.infer(prior,f,x)
    candidates,ids = bank.bank(w)
    z = bank.all_states(candidates,x)
    s,_,_ = bank.columns(candidates,ids,np.asarray(x),np.asarray(y),z)
    logit = bank.scores(s,ranker)
    j = int(ids[logit[ids].argmax()])
    check(v['forecast']==r['forecast'] and a.sha(candidates.tobytes())==v['candidates']
          and a.sha(logit.tobytes())==v['scores'] and j==v['index'],'decision')
    transition = deploy.transition(v,candidates[j],1)
    check(np.array_equal(z[j],vm.execute(transition,x)),'selected states')
    return transition


def total(*parts):
    for part in parts:
        a.cost(part)
    return dict(cpu=sum(v['cpu'] for v in parts),wall=sum(v['wall'] for v in parts),
                kib=max(v['kib'] for v in parts))


def support(train,y):
    levels = np.asarray(vm.GRID)/100
    prob = levels[:,:1]+levels[:,1:]*train.ravel()[None]/32
    ll = np.log(np.where(y.reshape(1,-1)==0,1-prob,prob)).sum(axis=1)
    return float(np.logaddexp.reduce(ll)-np.log(6)),vm.head(train,y)[-1][-1]


def graded(mark,v,initial,z,future,bits,goals,fee,tape,grade_cost,counts):
    check(mark['artifact']==v['sha'] and mark['edit']==v['index'] and
          mark['changed']==(v['sha']!=initial['sha']),'executed branch')
    body = {k:w for k,w in mark.items() if k not in ('changed','edit')}
    check('cost' not in body,'standalone grade')
    # The diagnostic records one aggregate grading time for the whole case.
    ok = a.cost(fee,5) and a.cost(tape['cost'],10)
    vm.grade(dict(body,cost=grade_cost),z,future,bits,goals,ok,counts)


def matches(mark,r):
    left = {k:v for k,v in mark.items() if k not in ('changed','edit')}
    right = {k:v for k,v in r.items() if k!='cost'}
    check(a.canonical(left)==a.canonical(right),'original 32 grade')


def case(t,trial,marked,goal,h,params,counts,peaks,old=None):
    extra = old is None
    x,y = t['x'],t['y']
    check(a.sha([x,y])==t['sha']==trial['sha']==marked['sha'] and
          all((v['g'],v['k'])==(t['g'],t['k']) for v in (trial,marked)),'identity')
    check(t['prices']=={str(n):a.bill(n) for n in (16,32)},'quoted prices')
    counts.update(cases=1)
    initial = trial['source']
    source = emit(initial,x[:16],y[:16],h,params)
    src_fee = total(trial['early'],trial['load'])
    if extra:
        check(initial['cost']==src_fee,'early fee')
    else:
        orig,grade = old
        check(t['sha']==orig['sha']==grade['sha'],'original history')
        arm = orig['arms']['both']
        check((initial['sha'],initial['index'],initial['cost'])==
              (arm['sha'],arm['chosen'],arm['cost']),'initial preserve')
        m = grade['arms']['both']['16']
        check(m['artifact']==initial['sha'],'16 artifact')
        vm.grade(m,vm.execute(source,x[:16]),vm.execute(source,goal['x']),np.asarray(y[:16]),goal,
                 a.cost(initial['cost'],5) and a.cost(t['cost'],10),Counter())
    a.cost(marked['cost'])
    check(set(trial['branches'])==set(marked['rows'])==set(orders(extra)),'coverage')
    counts['graphs'] += 1
    for key,steps in orders(extra).items():
        log = trial['branches'][key]
        results = marked['rows'][key]
        check(set(log)==set(results)=={'24','32'},'deadlines')
        for n in (24,32):
            words = [x[i] for i in steps[:n]]
            labels = [y[i] for i in steps[:n]]
            bits = np.asarray(labels)
            rec,archive = log[str(n)],results[str(n)]
            check(rec['prefix']==a.sha([words,labels]) and set(archive)==set(MODES),'prefix')
            fresh = rec['fresh']
            candidate = emit(fresh,words,labels,h,params)
            z = [vm.execute(u,words) for u in (source,candidate)]
            tests = [vm.execute(u,goal['x']) for u in (source,candidate)]
            supp,mass = zip(*(support(arr,bits) for arr in z))
            replacement = supp[1]>supp[0]
            check(rec['choice']==dict(support=list(supp),replaced=replacement),'revision criterion')
            ff = rec['fresh_cost']
            check(total(ff,rec['compare'])==rec['revised_cost'] and
                  all(ff[q]>=trial['load'][q] for q in ('cpu','wall','kib')),'fee arithmetic')
            fees = (initial['cost'],ff,rec['revised_cost'])
            for name,i,fee in zip(MODES,(0,1,int(replacement)),fees,strict=True):
                row = archive[name]
                v = (initial,fresh)[i]
                graded(row,v,initial,z[i],tests[i],bits,goal,fee,t,marked['cost'],counts)
                for unit in ('cpu','wall','kib'):
                    peaks[name+'_'+unit] = max(peaks[name+'_'+unit],fee[unit])
            check(archive['revised']==archive['fresh' if replacement else 'frozen'],'outcome')
            counts.update(graphs=1,decisions=1,changed=int(archive['fresh']['changed']),
                exact_ties=int(mass[1]==mass[0]),binary64_ties=int(supp[1]==supp[0]),
                binary64_disagreements=int(replacement!=(mass[1]>mass[0])),replacements=int(replacement),
                unchanged_fits=int(not archive['fresh']['changed']),
                silent_changes=int(archive['fresh']['changed'] and np.array_equal(z[0],z[1])),
                silent_changes_goals=int(archive['fresh']['changed'] and np.array_equal(z[0],z[1])
                                        and not np.array_equal(tests[0],tests[1])))
            if not extra and key=='actual' and n==32:
                cold = orig['arms']['both-cold']
                check((cold['sha'],cold['chosen'])==(fresh['sha'],fresh['index']),'original cold')
                matches(archive['fresh'],grade['arms']['both-cold']['32'])
                matches(archive['frozen'],grade['arms']['both']['32'])
        if results['24']['revised']['changed'] and not results['32']['revised']['changed']:
            counts['changed_at_24_retained_source_at_32'] += 1
    alt = 'withhold' if extra else 'late'
    same = 'actual' if extra else 'replay'
    check(marked['rows'][same]['24']==marked['rows'][alt]['24'],'common 24')
    check(trial['branches'][same]['24']['fresh']==trial['branches'][alt]['24']['fresh'],'24 release')
    return marked['rows']


def summarize(results):
    out = {}
    for branch in results[0]:
        for n in ('24','32'):
            rows = [r[branch][n] for r in results]
            quality = np.array([[v[m]['q'] for m in MODES] for v in rows])
            delta = quality[:,2,None]-quality[:,:2]
            edits = [v['revised']['changed'] for v in rows]
            out[branch+n] = dict(mean=quality.mean(0).tolist(),wins=(delta>0).sum(0).tolist(),
                losses=(delta<0).sum(0).tolist(),replace=sum(edits),
                fresh_changes=sum(v['fresh']['changed'] for v in rows),
                equal_held=sum(v['fresh']['test']==v['frozen']['test'] for v in rows),
                moved_test=sum(v['revised']['test']!=v['frozen']['test'] for v in rows))
    return out


def paired_deltas(results,control,branch='actual'):
    # Compare at 32 after a common 24 history, conditional on matched case.
    rows = np.array([[r[branch]['32'][m]['q']-r[control]['32'][m]['q']
                      for m in MODES] for r in results])
    return dict(mean=rows.mean(0).tolist(),wins=(rows>0).sum(0).tolist(),losses=(rows<0).sum(0).tolist())


def histories(results,control):
    # Equal weight per latent installation group. The rows within a group
    # share random numbers, held inputs and matching learned priors.
    summary = []
    for block in zip(*results.values(),strict=True):
        revised = [[r['actual']['32'][m]['q'] for m in MODES] for r in block]
        base,fresh,change = map(float,np.mean(revised,axis=0))
        summary.append(dict(actual32=[base,fresh,change],versus_frozen=change-base,
                            versus_fresh=change-fresh,
                            evidence_delta=paired_deltas(block,control)['mean']))
    return summary


def common(params):
    names = ('tapes-horizon','late','late-grade','goals','preserve-horizon','grade-preserve-horizon')
    datasets = [a.read(s) for s in names]
    results = defaultdict(list)
    counts,peaks = Counter(),Counter()
    for t,v,d,goal,prior,past in zip(*datasets,strict=True):
        h = t['g']-478100
        y,target,_ = generated(t['g'],t['k'],t['x'])
        check(t['y']==y and goal==dict(target,g=t['g'],k=t['k'],cost=goal['cost']),'common source')
        results[t['k']].append(case(t,v,d,target,h,params[h],counts,peaks,(prior,past)))
    check(all(len(v)==8 for v in results.values()),'common histories')
    return dict(groups=histories(results,'replay'),late_vs_replay=paired_deltas(sum(results.values(),[]),'replay','late'),
                counts=counts,maxima=peaks,prices=bills(False),by_law={k:summarize(v) for k,v in results.items()},
                overall=summarize(sum(results.values(),[])),trials=a.sha(datasets[1]),grades=a.sha(datasets[2]))


@lru_cache(1)
def slopes():
    return sorted({Fraction(i,j) for j in range(1,65) for i in range(-j,j+1)})


def affine_minimum(first,second):
    """Exact sum of |second - c first - d|, allowing intercept and |c|<=1."""
    x,y = (np.asarray(v,np.int64).reshape(-1) for v in (first,second))
    check(len(x)==len(y)>0 and max(np.abs(x).max(),np.abs(y).max())<=32,'affine states')
    def loss(r):
        z = y*r.denominator-x*r.numerator
        median = np.partition(z,len(z)//2)[len(z)//2]
        return Fraction(int(np.abs(z-median).sum()),r.denominator)
    # Eliminating d by the sample median leaves a convex piecewise-linear
    # function. A knot needs a crossing of two residuals.
    grid = slopes()
    lb,ub = 0,len(grid)-1
    while lb<ub:
        mid = (lb+ub)//2
        if loss(grid[mid])<=loss(grid[mid+1]):
            ub = mid
        else:
            lb = mid+1
    return loss(grid[lb])


def floor(u,v,refit=False):
    if refit:
        residual = min(affine_minimum(u,v),affine_minimum(v,u))
    else:
        residual = int(np.abs(u-v).sum())
    return float(Fraction(17,3200*u.size)*residual)


def branch_agreement(u,v,all_cases=False):
    for name,records in u.items():
        for n,d in records.items():
            if all_cases or n=='24' or name!='actual':
                for key in MODES:
                    comp = v[name][n][key]
                    check(all(d[key][k]==comp[k] for k in ('head','artifact','prediction','train','test')),
                          'indistinguishable evidence')


def compare(block,counts):
    report,format_bounds = [],[]
    for r,k in product((3,4),('Filter','Flux')):
        u,v = (block[r,k,t] for t in (False,True))
        y0,y1 = np.array(u['bits']),np.array(v['bits'])
        check(np.array_equal(u['true'][:24],v['true'][:24]) and
              np.array_equal(u['true'][24:],-v['true'][24:]) and
              (u['true'][24,0],v['true'][24,0])==(-26,26),'gain split')
        check(np.array_equal(y0[:24],y1[:24]) and u['source']==v['source'],'coupled gain observations')
        d = (y0[24:]!=y1[24:]).ravel()
        check(len(d)==64,'late observations')
        first = int(d.argmax()) if d.any() else 64
        counts.update(pairs=1,different_late_bits=int(d.sum()),late_bits=len(d),first_same=int(not d[0]),
                      no_split=int(not d.any()))
        branch_agreement(u['rows'],v['rows'])
        A,B = u['goal'],v['goal']
        common,affine = floor(A,B),floor(A,B,True)
        for branch,entries in u['rows'].items():
            for n,row in entries.items():
                for m in MODES:
                    if branch=='actual' and n=='32' and m!='frozen':
                        continue
                    risk = 1-(row[m]['q']+v['rows'][branch][n][m]['q'])/2
                    bound = affine if branch=='actual' and n=='32' else common
                    check(risk+1.e-13>=bound,'paired lower bound')
        report.append(dict(kind=k,r=r,differences=int(d.sum()),first=first,shared=common,affine=affine))
    for r,c in product((3,4),(False,True)):
        u,v = (block[r,k,c] for k in ('Filter','Flux'))
        check(np.array_equal(u['true'],v['true']) and u['bits']==v['bits'] and
              u['source']==v['source'],'format observational equality')
        branch_agreement(u['rows'],v['rows'],True)
        observed_floor = floor(u['goal'],v['goal'])
        for m in MODES:
            check(1-(u['rows']['actual']['32'][m]['q']+v['rows']['actual']['32'][m]['q'])/2
                  +1.e-13>=observed_floor,'format floor')
        format_bounds.append(dict(r=r,change=c,shared=observed_floor))
    return dict(gains=report,formats=format_bounds)


def extra(name):
    raw = gzip.decompress((a.FOLDER/(name+'.json.gz')).read_bytes())
    series = json.loads(raw)
    check(a.canonical(series)==raw and [v['g'] for v in series]==list(range(ALT,ALT+8)) and
          all(len(v['rows'])==8 for v in series),'special cohort')
    return series


def twins(params):
    logs,graded = extra('twins'),extra('twins-grade')
    counts,peaks = Counter(),Counter()
    results = defaultdict(list)
    bounds = []
    for h,(trial,grade) in enumerate(zip(logs,graded,strict=True)):
        g = h+ALT
        block = {}
        for (r,k,c),v,d in zip(SPECIAL,trial['rows'],grade['rows'],strict=True):
            t = v['tape']
            check((t['g'],t['k'])==(g,k) and all((q['r'],q['change'])==(r,c) for q in (v,d)),
                  'special identity')
            y,goal,z = generated(g,k,t['x'],(r,c))
            check(t['y']==y and d['truth']==a.sha(goal),'special replies and target')
            rows = case(t,v['fit'],d,goal,h,params[h],counts,peaks)
            results[k+str(r)+'-'+str(int(c))].append(rows)
            block[r,k,c] = dict(rows=rows,bits=y,true=z,goal=np.array(goal['z']),source=v['fit']['source']['sha'])
        bounds.append(compare(block,counts))
    check(all(len(v)==8 for v in results.values()),'paired histories')
    all_rows = sum(results.values(),[])
    return dict(groups=histories(results,'withhold'),counts=counts,maxima=peaks,prices=bills(True),by_case={k:summarize(v) for k,v in results.items()},
                overall=summarize(all_rows),versus_withhold=paired_deltas(all_rows,'withhold'),
                bounds=bounds,trials=a.sha(logs),grades=a.sha(graded))


if __name__=='__main__':
    bank.torch.set_num_threads(1)
    bank.torch.use_deterministic_algorithms(True)
    check(sys.argv[1:] in ([],['archive']),'optional archive')
    theta = [None]*8 if len(sys.argv)>1 else [parameters(h) for h in range(8)]
    print(a.canonical(dict(order=MODES,common=common(theta),twins=twins(theta))).decode())
