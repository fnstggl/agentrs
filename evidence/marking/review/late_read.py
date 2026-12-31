"""Rebuild all late decisions from earlier purchases and calibrated predictions."""
from collections import Counter,defaultdict
import numpy as np
import sys
if __package__:
    from . import late_inputs as i
else:
    import late_inputs as i

a,s,d,m,check = i.a,i.s,i.d,i.m,i.check
DEADLINES = ('frozen','fresh','revised','conventional')


def unit(h,t,f,judge,goals,truth,stats,archive,locked=None):
    check(all((v['g'],v['k'],v['sha'])==(t['g'],t['k'],t['sha']) for v in (f,judge)) and
          set(judge['rows'])==set(f['rows'])==set(i.BRANCHES),'unit identity')
    a.fee(judge['cost'])
    paid = a.fee(t['cost'],10)
    base = f['base']
    old = i.induction(h,t['x'][:16],t['y'][:16],base,stats,archive)
    future = m.execute(old,goals)
    initial = a.total(f['initial'],f['load'])
    if locked is None:
        check(initial==base['cost'],'setup')
    else:
        check(locked['sha']==t['sha'] and all(locked['arms']['live'][k]==v for k,v in base.items()
              if k!='offers'),'original base')
    outcomes = {}
    for key,(x,y) in i.histories(t):
        row = f['rows'][key]
        check(row['prefix']==a.sha([x,y]),'branch history')
        b,c = row['candidate'],row['first']
        fresh = i.induction(h,x,y,b,stats,archive)
        fixed,n = i.conventional(x,y,c,goals,stats)
        if locked is not None and key=='actual':
            check(locked['arms']['live-cold']['sha']==b['sha'],'prior fresh')
        train = m.execute(old,x)
        fit = m.execute(fresh,x)
        change = i.decide(train,fit,y,row['choice'])
        newout = m.execute(fresh,goals)
        costs = [base['cost'],b['cost'],row['revision'],c['cost']]
        check(row['revision']==a.total(b['cost'],row['fee']),'revision components')
        check(all(b['cost'][u]>=f['load'][u] for u in f['load']),'setup included')
        frozen = a.total(base['cost'],row['fee'])
        both = a.total(base['cost'],row['revision'])
        inquiry = a.total(t['cost'],both)
        stats.update(guards=1,frozen_proxy_over=int(not a.fee(frozen,5)),
                     both_fits_over_5=int(not a.fee(both,5)),inquiry_over_10=int(not a.fee(inquiry,10)))
        for tag,fee in (('frozen_comparison',frozen),('both',both),('revision',row['revision']),
                        ('inquiry',inquiry)):
            stats['max_'+tag] = max(stats['max_'+tag],fee['cpu'])
            stats['peak_kib'] = max(stats['peak_kib'],fee['kib'])
        expected = {}
        variants = [(base,future),(b,newout),(b,newout) if change else (base,future),(c,fixed)]
        for name,(graph,bits),cost in zip(DEADLINES,variants,costs,strict=True):
            ok = a.fee(cost,5) and paid
            head = row['choice']['old'] if graph is base else graph['head']
            pred = bits^head['flip']
            score = d.measure(pred,truth)
            expected[name] = dict(score,q=score['equal']/3072 if ok else 0,ok=ok,head=head,artifact=graph['sha'])
            stats.update(grades=1,missed_deadlines=int(not ok))
        check(expected==judge['rows'][key],'judged results')
        # Compare original and candidate on the same paid tail, without using
        # it in a decision on any branch in which those replies were absent.
        def miss(vm,r,j,k):
            out = m.execute(vm,t['x'][j:k])^r['head']['flip']
            return int(np.count_nonzero(out!=t['y'][j:k]))
        late = [miss(old,expected['frozen'],24,32),miss(fresh,expected['fresh'],24,32)]
        outcomes[key] = dict(changed=int(change),same=int(base['sha']==b['sha']),
            head_changed=int(base['head']['flip']!=expected['frozen']['head']['flip']),
            training=[expected[v]['head']['errors'] for v in DEADLINES[:2]],classes=n,last8=late,
            result=[3072-expected[v]['equal'] for v in DEADLINES],
            uniform=expected['revised']['uniform'])
        if key=='actual':
            stats['same_fresh_artifact'] += int(expected['fresh']['artifact']==expected['revised']['artifact'])
            if expected['revised']['equal']<expected['frozen']['equal']:
                stats['harms'] += 1
        if key=='replay':
            check(n>=1 and not change and base['sha']==b['sha'],'duplicated prefix invariance')
    return outcomes


def relative(v,w):
    return [int((v<w).sum()),int((v==w).sum()),int((v>w).sum())]


def summarize(cases):
    out = {}
    for key in i.BRANCHES:
        branch = [row[key] for row in cases]
        def column(q):
            return np.array([v[q] for v in branch])
        errors = column('result')
        frozen,fresh,revised,classic = errors.T
        out[key] = dict(cases=len(branch),misses=errors.sum(0).tolist(),
            quality=(1-errors.mean(0)/3072).tolist(),changed=int(column('changed').sum()),
            same_candidate=int(column('same').sum()),signed_changes=int(column('head_changed').sum()),
            errors_old_new=column('training').sum(0).tolist(),tail_old_new=column('last8').sum(0).tolist(),
            revised_uniform_misses=int(column('uniform').sum()),
            remaining_singleton=int((column('classes')==1).sum()),
            vs_frozen=relative(revised,frozen),vs_fresh=relative(revised,fresh),
            vs_conventional=relative(revised,classic))
        if key!='actual':
            actual = np.array([v['actual']['result'][2] for v in cases])
            out[key]['actual_vs_this_revision'] = relative(actual,revised)
    return out


def common(archive):
    parts = [a.load(s.ROOT,n) for n in ('tapes-ent','search-ent','goals','late','late-grade',
                                        'grade-ent','judged-ent')]
    stats,groups = Counter(),defaultdict(list)
    rivals = defaultdict(Counter)
    saved = {}
    for t,reference,goal,f,grade,conventional,rebuild in zip(*parts,strict=True):
        d.purchases('ent',t,None)
        truth = a.goals(goal)
        result = unit(t['g']-527400,t,f,grade,goal['x'],truth,stats,archive,reference)
        tag = t['k'] if t['k'] in a.LAWS[-2:] else 'controls'
        groups[tag].append(result)
        for records,base in ((conventional,'first'),(rebuild,'live')):
            check(records['sha']==t['sha'],'earlier measurements')
            val = records['arms'][base+'-cold']['32']
            new = grade['rows']['actual']['conventional' if base=='first' else 'fresh']
            check(all(new[key]==val[key] for key in new),'earlier grades')
            for name,row in records['arms'].items():
                if name.endswith('-cold'):
                    rivals[tag][('scan/' if base=='first' else 'edit/')+name[:-5]] += (3072-row['32']['equal'] if row['32']['ok'] else 3072)
        saved[t['g'],t['k']] = result
    return dict(stats=stats,summary={k:summarize(v) for k,v in groups.items()},
                same_input_cold_misses=rivals,seal=a.sha(list(saved.values())))


def relations(x,n):
    columns = (np.asarray(x)[:n].ravel()[:,None]>>np.arange(12))&1
    repeats = int(sum(np.array_equal(u,v) for j,u in enumerate(columns.T)
                      for v in columns.T[:j]))
    check(repeats>=1,'suppressed guard')
    return repeats


def pairwise(records,judges,stats,archive):
    out = defaultdict(list)
    sealed = {}
    for bundle,labels in zip(records,judges,strict=True):
        g = bundle['g']
        for k,j in zip(a.LAWS[-2:],(0,2),strict=True):
            both = []
            for r in (0,1):
                item = bundle['items'][j+r]
                grade = labels['items'][j+r]
                t,f = item['tape'],item['fit']
                source,goals,z = i.experiment(g,k,bool(r))
                check(a.raw(dict(source,cost=t['cost']))==a.raw(t) and grade['reverse'] is bool(r) and
                      grade['goals']==a.sha([goals.tolist(),z.astype(int).tolist()]),'pair draw')
                result = unit(g-i.ALT,t,f,grade,goals,z,stats,archive)
                out[k].append(result)
                sealed[g,k,r] = result
                both.append((t,f,z,grade))
            (t,f,p,u),(v,h,q,w) = both
            check(t['x']==v['x'] and t['y'][:24]==v['y'][:24] and
                  np.flatnonzero((np.asarray(t['y'])!=v['y']).ravel())[0]==24*8+3,'first distinction')
            check(all(f['base'][b]==h['base'][b] for b in f['base'] if b!='cost'),'common model')
            floor = i.signed_floor(p,q)
            repeated = relations(t['x'],24)
            stats.update(twins=1,repeated_pair_unique=int(repeated==1),
                         repeated_pair_unique_16=int(relations(t['x'],16)==1))
            stats[k+'_floor'] += floor
            stats[k+'_uncalibrated_floor'] += int(np.count_nonzero(p!=q))
            for key in i.BRANCHES:
                for name in DEADLINES:
                    left = u['rows'][key][name]
                    right = w['rows'][key][name]
                    if key!='actual' or name=='frozen':
                        check(left['artifact']==right['artifact'] and
                              6144-left['equal']-right['equal']>=floor,'common decision lower bound')
                        if key!='actual':
                            check(left['head']==right['head'],'same paid support')
                    elif left['artifact']!=right['artifact']:
                        stats[k+'_'+name+'_split'] += 1
    return dict(stats=stats,summary={k:summarize(v) for k,v in out.items()},seal=a.sha(list(sealed.values())))


def run(archive=False):
    s.torch.set_num_threads(1)
    s.torch.use_deterministic_algorithms(True)
    return dict(methods=DEADLINES,comparisons=['wins','equal','losses'],
        common=common(archive),pairs=pairwise(i.read_twins('pairs'),i.read_twins('pairs-grade'),Counter(),archive))


if __name__=='__main__':
    check(sys.argv[1:] in ([],['archive']),'optional archive mode')
    print(a.raw(run(bool(sys.argv[1:]))).decode())
