"""Count coverage, admission and deployment separately for all frozen choices."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys
import numpy as np
from work.route import canonical,digest
from lab.rollup import check
from lab.compose_log import schedule,COUNT
from .writer import ARMS,BUYERS,KINDS
from .source import systems
from .structure import parts,key,support


def actions(proposal):
    _,_,stages = schedule()
    slots = [[] for i in range(COUNT)]
    ev = iter(proposal['choices'])
    for j in range(7):
        rows = np.flatnonzero((stages==j).any(axis=1)).tolist()
        for selected,win in ((rows,True),(range(COUNT) if j<6 else [],False)):
            if not selected:
                continue
            e = next(ev)
            check(e['size']==7-j and e['window']==win and e['rows']==len(selected))
            for i,a in zip(selected,e['chosen'],strict=True):
                slots[i].append(a)
    check(next(ev,None) is None and all(len(row)==8 for row in slots))
    return np.array(slots)


def common(a,b):
    first = np.argmax(np.column_stack((a!=b,np.ones(len(a),bool))),axis=1)
    return {str(j+1) if j<8 else 'same':int(sum(first==j)) for j in range(9)}


def add_grade(total,r):
    for q in ('last','hits','complete','loss'):
        total[q] += r[q]
    total['fit_miss'] += int(min(r['fit'])!=0)
    total['perfect'] += int(r['loss']==0)
    total['fit_only'] += int(min(r['fit'])==0 and r['loss']>0)


def update(s,r,forecast,before,paid,baseline,ref,reference_slots):
    p = r['proposal']
    v = r['bank']['provenance']
    s['cases'] += 1
    s['offered'] += len(r['seeds'])
    s['unique'] += p['unique']
    s['fit_total'] += p['costs'].count(0)
    s['fit_cases'] += int(0 in p['costs'])
    if 0 in p['costs']:
        s['first_fit_sum'] += p['costs'].index(0)+1
    s['terminal_cases'] += int(max(forecast['last'])==128)
    s['perfect_cases'] += int(min(forecast['loss'])==0)
    s['perfect_total'] += forecast['loss'].count(0)
    s['best_last'] += max(forecast['last'])
    s['best_paid'] += min(p['costs'])
    s['hybrid_paid'] += min(r['bank']['costs'])
    for field in ('attempts','new_scored','pruned','admitted','admitted_unique'):
        s[field] += v[field]
    for field in ('restarts','attempts','evaluations','duplicates','rejected','node_rows'):
        s['solver_'+field] += r['bank'][field]
    s['literal'] += int(v['final_is_seed'])
    s['survived'] += sum(i is not None for i in v['survivor_indices'])
    s['exact_admitted'] += len(v['exact_admitted'])
    s['bypassed'] += int(not r['bank']['restarts'])
    s['different_tree'] += int(r['hybrid']['tree']!=before)
    s['corrected_fit'] += int(paid>0 and min(r['bank']['costs'])==0)
    s['lost_fit'] += int(paid==0 and min(r['bank']['costs'])>0)
    s['last_delta'] += forecast['hybrid']['16']['last']-baseline['last']
    s['gained'] += int(forecast['hybrid']['16']['last']>baseline['last'])
    s['lost'] += int(forecast['hybrid']['16']['last']<baseline['last'])
    s['actions'] += sum(e['rows'] for e in p['choices'])
    s['offered_actions'] += sum(e['total'] for e in p['choices'])
    s['admissible_actions'] += sum(e['eligible'] for e in p['choices'])
    if ref is not None:
        wanted = parts(ref)
        pool = [parts(t) for t in r['seeds']]
        accepted = set(i for batch in v['admitted_by_restart'] for i in batch)
        match = [i for i,t in enumerate(r['seeds']) if key(t)==key(ref)]
        check(set(match)<=set(reference_slots))
        s['reference_slots'] += len(reference_slots)
        s['exact_syntax'] += len(match)
        s['fragments'] += len(wanted)
        s['overlap'] += len(wanted & set().union(*pool))
        s['best_overlap'] += max(len(wanted & fragments) for fragments in pool)
        s['direct_overlap'] += len(wanted & pool[p['winner']])
        s['admitted_overlap'] += len(wanted & set().union(*(pool[i] for i in accepted)))
        s['hybrid_overlap'] += len(wanted & parts(r['hybrid']['tree']))
        s['native_overlap'] += len(wanted & parts(before))


def load(p):
    return json.loads(p.read_bytes())


def measure(root):
    totals = defaultdict(Counter)
    grades = defaultdict(Counter)
    changes = defaultdict(Counter)
    cpu,wall = defaultdict(Counter),defaultdict(Counter)
    failures,hashes = [],[]
    memory = 0
    for buyer in BUYERS:
        for g in range(16):
            for kind in KINDS:
                name,after = f'{g}-{kind}.json',f'{g}-{kind}-grade.json'
                d = root/'writer'/buyer
                tape = load(root/buyer/name)[0]
                old = load(root/buyer/after)[0]['scores']['search-16']['16']
                before = tape['bank']['16']['survivors'][0]
                paid = min(old['fit'])
                frozen,bills = load(d/name)
                out,runtime = load(d/after)
                check(frozen['prefix']==tape['locks']['16']['prefix'])
                check(digest(canonical(frozen))==out['lock'])
                hashes.append([out['lock'],digest(canonical(out))])
                check(set(ARMS)==set(frozen['arms'])==set(out['arms']))
                memory = max(memory,runtime['peak_kib'])
                records = frozen['arms']
                ref = systems(g)[kind][0] if kind in KINDS[3:] else None
                slots = support(ref)['slots'] if ref is not None else []
                chosen = actions(records['live']['proposal'])
                for arm in ARMS:
                    r = records[arm]
                    v = out['arms'][arm]
                    c = '/'.join((buyer,kind,arm))
                    s = totals[c]
                    update(s,r,v,before,paid,old,ref,slots)
                    changes[c].update(common(chosen,actions(r['proposal'])))
                    for how in ('direct','hybrid'):
                        for n in ('16','32'):
                            add_grade(grades[c+'/'+how+'/'+n],v[how][n])
                        s[how+'_sign_changes'] += int(v[how]['16']['sign']!=v[how]['32']['sign'])
                    if old['last']!=128 or v['hybrid']['16']['last']!=128:
                        failures.append([buyer,kind,g,arm,paid,old['last'],min(r['proposal']['costs']),
                            max(v['last']),v['direct']['16']['last'],min(v['hybrid']['16']['fit']),
                            v['hybrid']['16']['last'],r['bank']['provenance']['winner_index']])
                    timing = dict(bills[arm],coverage=runtime[arm]['coverage'])
                    for how in ('direct','hybrid'):
                        timing.update({how+'_'+q:t for q,t in runtime[arm][how].items()})
                    for k,(u,w) in timing.items():
                        cpu[arm][k] += u
                        wall[arm][k] += w
                cpu['common']['verify'] += runtime['verify'][0]
                wall['common']['verify'] += runtime['verify'][1]
    def seconds(costs):
        return {a:{q:round(v,6) for q,v in r.items()} for a,r in costs.items()}
    check(len(hashes)==240 and len(totals)==120 and all(z['cases']==16 for z in totals.values()))
    return dict(commitments=digest(canonical(hashes)),cpu=seconds(cpu),wall=seconds(wall),peak_kib=memory,
                first_change=changes,coverage=totals,grades=grades,
                miss_fields=['buyer','kind','g','method','native_paid','native_last','direct_paid',
                    'any_last','direct_last','hybrid_paid','hybrid_last','literal_winner_index'],
                misses=failures)


if __name__=='__main__':
    print(canonical(measure(Path(sys.argv[1]))).decode())
