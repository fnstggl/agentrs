"""Reconstruct bounded search and grade its releases from public span archives."""
from collections import Counter,defaultdict
import sys
import numpy as np
from marking.review import deploy_read as prior
if __package__:
    from . import search_sites as s,search_machine as machine
else:
    import search_sites as s,search_machine as machine

a,check = s.a,s.check
METHODS = s.NAMES+s.CUTS
STAMPS = {(16,16):'initial',(16,32):'frozen',(32,32):'cold'}


def stable(report):
    arms = {m:[v['sha'],v['head'],v['code']] for m,v in report['arms'].items()
            if m.split('-')[0] in ('live',*s.CUTS)}
    stages = {k:[v['prefix'],v['parents'],v['features'],v['notes']['live']] for k,v in report['logs'].items()}
    return a.sha([report['sha'],arms,stages])


def charges(record,name,common,loads):
    parts = (common,record['selection'],record['release'])
    minimum = a.total(*parts)
    observed = record['cost']
    a.fee(observed)
    if name in s.FIXED:
        check(minimum==observed,'fixed work')
    else:
        # The load charge is included but not itemized in the archive.
        key = 'live' if name in (*s.CUTS,'diverse') else name
        implied = np.array([observed[k]-minimum[k] for k in ('cpu','wall')])
        check((implied>=-1.e-12).all() and observed['kib']>=minimum['kib'],'missing charge')
        check(np.allclose(implied,loads.setdefault(key,implied),atol=1.e-10,rtol=0),'shared setup')


def assess(tape,rec,arm,name,base,notes,forms,train,future,true,deadline,stats):
    current = 32 if base==32 else 16
    head = a.readout(train[:deadline],tape['y'][:deadline])
    if current==deadline:
        check(head==arm['head'],'training predictions')
    else:
        stats['head_changes'] += int(head['flip']!=arm['head']['flip'])
    a.fee(rec['test'])
    a.fee(rec['readout'])
    charged = arm['cost'] if current==deadline else a.total(arm['cost'],rec['readout'])
    admissible = a.fee(charged,5) and a.fee(tape['cost'],10)
    score = prior.measure(future^head['flip'],true)
    body = dict(score,artifact=arm['sha'],head=head,test=rec['test'],readout=rec['readout'],
                charge=charged,ok=admissible,q=score['equal']/3072 if admissible else 0)
    if name not in s.CUTS:
        offers = notes[name]['offers']
        matched = [i for i,v in enumerate(offers) if any(v['code'][:3]==q[:3] for q in forms)]
        body.update(reference_selected=arm['code'] in forms,
                    reference_available=bool(matched or forms[0][1]==-1),
                    first_matching_site=min(matched,default=None),
                    exact_sites=sum(v['exact']>0 for v in offers))
    check(body==rec,'deadline score')
    stats.update(grades=1,failures=int(not admissible))
    stats['max_kib'] = max(stats['max_kib'],charged['kib'])
    stats['max_cpu'] = max(stats['max_cpu'],charged['cpu'])
    return score['equal']


def fit(data,log,priors,stats):
    codes,smaller = {},{}
    for name in s.NAMES:
        detail = log['notes'][name]
        code,alt = data.decide(name,priors,detail)
        codes[name],smaller[name] = code,alt
        stats.update(offered=len(alt),forecasts=int(detail['forecast'] is not None),
                     exact_offers=sum(v['exact']>0 for v in detail['offers']))
    stats.update(prefixes=1,parents=len(data.rows),stop=int(not data.floor),
                 unique_offered=len(data.cache),bank=len(data.bank))
    for name in s.CUTS:
        codes[name] = codes['live']
    return codes,smaller


def calibration(tape,log,smaller,result):
    # Measure on paid later observations after decisions. There is no head
    # refit at this step. The training target used opening-normalized bits.
    v = s.bits(tape['x'][16:])
    z = s.labels(tape['y'][16:],tape['y'][0][0])
    bank = s.pieces(v)
    for name in s.NETWORKS:
        note = log['notes'][name]
        if note['forecast'] is None:
            continue
        predicted = note['forecast']['estimated']
        for pred,offer,restricted in zip(predicted,note['offers'],smaller[name],strict=True):
            def count(code):
                return int(s.count(s.marks(v,bank,code)^z))
            result[tape['k'],name].append((pred,count(offer['code']),count(restricted)))


def case(t,f,again,grade,goal,truth,priors,stats,scores,acc,links):
    check(f['sha']==t['sha']==again['sha']==grade['sha'] and again['actions']==0 and
          again['seal']==stable(f),'prefix replay')
    a.fee(grade['cost'])
    a.fee(again['cost'])
    check(set(f['arms'])==set(grade['arms'])=={m+t for m in METHODS for t in ('','-cold')} and
          set(grade['tests'])=={m+t for m in ('live','cut','restore') for t in ('','-cold')},'all outputs')
    forms,flip = machine.references(t['g'],t['k'])
    check(forms==grade['spellings'],'reference syntax')
    reference = machine.direct(forms[0],False)
    check(np.array_equal(machine.execute(reference,goal['x'])^flip,truth),'reference semantics')
    loads = {}
    held_cost = {}
    for n,suffix in ((16,''),(32,'-cold')):
        x,y = t['x'][:n],t['y'][:n]
        data = s.Prefix(x,y)
        log = f['logs'][str(n)]
        check(set(log['notes'])==set(s.NAMES) and all(log[k]==v for k,v in data.note(x,y).items()),
              'parent and descriptor hashes')
        a.fee(log['all'])
        codes,less = fit(data,log,priors,stats)
        if n==16:
            calibration(t,log,less,acc)
        regular = f['arms']['live'+suffix]
        marks = {}
        for name in METHODS:
            key = name+suffix
            v = f['arms'][key]
            check(v['code']==codes[name],'binding')
            charges(v,name,log['prepare'],loads)
            changed = name in s.CUTS
            op = name if name in ('cut','sham') else 'track'
            vm = machine.program(v,codes[name],op)
            train = machine.execute(vm,t['x'])
            future = machine.execute(vm,goal['x'])
            if not changed:
                check(int(np.count_nonzero(train[:n]!=(np.asarray(y)^y[0][0])))==
                      log['notes'][name]['loss'],'fitted loss')
            if name in ('live','cut','restore'):
                exact = machine.separate(vm,v['head']['flip'],reference,flip)
                check(grade['tests'][key]==exact,'all-input witness')
                stats['all_input_tests'] += 1
                if name=='live':
                    links[t['k'],n].update(exact=int(exact['exact']),cases=1,
                        stateful=int(v['code'][3]>=s.LITERAL),read=int(v['code'][2]==0),
                        set=int(v['code'][2]==1),clear=int(v['code'][2]==2))
                if name=='cut':
                    links[t['k'],n].update(cut_exact=int(exact['exact']),
                        cut_bytes_changed=int(v['sha']!=regular['sha']))
            if changed:
                check(v['selection']==regular['selection'] and all(v[k]==regular[k]
                      for k in ('nodes','cells','units')),'matched intervention')
                if name=='restore' or v['code'][3]<s.LITERAL:
                    check(v['sha']==regular['sha'],'restored bytes')
                if name in ('sham','restore'):
                    check(np.array_equal(train,marks['live'][0]) and
                          np.array_equal(future,marks['live'][1]),'conjugate outputs')
            marks[name] = train,future
            stats['programs'] += 1
            deadlines = (32,) if n==32 else (16,32)
            check(set(grade['arms'][key])==set(map(str,deadlines)),'frozen coverage')
            for deadline in deadlines:
                rec = grade['arms'][key][str(deadline)]
                check(rec['test']==held_cost.setdefault(v['sha'],rec['test']),'shared judge')
                assess(t,rec,v,name,n,log['notes'],forms,train,future,truth,deadline,stats)
                bucket = t['k'] if t['k'] in a.LAWS[-2:] else 'controls'
                scores[bucket,STAMPS[n,deadline],name].append(
                    (rec['q'],int(rec.get('reference_available',False)),
                     int(rec.get('reference_selected',False)),int(bool(rec.get('exact_sites',0))),
                     int(v['code'][3]>=s.LITERAL)))


def report(scores,acc,links):
    outcomes,calibrated,dependency = {},{},{}
    for (k,stage,name),rows in scores.items():
        check(len(rows)==(24 if k=='controls' else 8),'group count')
        q,available,selected,exact,extra = np.asarray(rows).T
        outcomes.setdefault(k,{}).setdefault(stage,{})[name] = [float(q.mean())]+[
            int(v.sum()) for v in (available,selected,exact,extra)]
    for (k,m),rows in acc.items():
        pred,obs,small = np.asarray(rows).T
        calibrated.setdefault(k,{})[m] = [len(rows),float(pred.mean()),float(obs.mean()),float(small.mean()),
            float(((pred-obs)**2).mean()),int((pred<0).sum())]
    for (k,n),values in links.items():
        dependency.setdefault(k,{})[str(n)] = values
    return dict(grades=outcomes,paid_later=calibrated,primary=dependency)


def check_buyer(b,goals,theta):
    tapes,claims,replayed,grades = [a.load(s.ROOT,q+'-'+b) for q in ('tapes','search','search-again','judged')]
    stats,scores,acc,links = Counter(),defaultdict(list),defaultdict(list),defaultdict(Counter)
    for t,f,r,g,goal in zip(tapes,claims,replayed,grades,goals,strict=True):
        prior.purchases(b,t,None)
        truth = a.goals(goal)
        try:
            case(t,f,r,g,goal,truth,theta[t['g']-527400],stats,scores,acc,links)
        except Exception as e:
            raise ValueError((b,t['g'],t['k'])) from e
    stats['nontrivial_fragments'] = 12168*stats['offered']
    return dict(counts=stats,fit=a.sha(claims),replay=a.sha(replayed),held=a.sha(grades),
                **report(scores,acc,links))


if __name__=='__main__':
    check(sys.argv[1:] in ([],['archive']),'optional archive')
    s.torch.set_num_threads(1)
    s.torch.use_deterministic_algorithms(True)
    priors = [s.weights(i,len(sys.argv)>1) for i in range(8)]
    goals = a.load(s.ROOT,'goals')
    result = {b:check_buyer(b,goals,priors) for b in ('uniform','ent')}
    desc = dict(grades=['mean','reference_available','reference_selected','site_perfect','added_memory'],
        paid_later=['proposals','estimated_mean','actual_mean','stateless_bank_mean','mse','negative'])
    print(a.raw(dict(columns=desc,panels=result)).decode())
