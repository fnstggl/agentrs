"""Paired pilot outcomes and costs. All classes retained including controls."""
from collections import Counter
import json
from .archive import read, INDEX, DESIGNS, KINDS, check, digest


def assess(data):
    counts, work, scores, supports = {}, {}, {}, {}
    for d in DESIGNS:
        t = Counter()
        first = {}
        for k in KINDS:
            coverage, sums = {}, {}
            for g in range(12):
                rec, cost = data[f'{d}/{g}-{k}.json']
                grade, bill = data[f'{d}/{g}-{k}-grades.json']
                if d == 'instrument':
                    first[f'{g}-{k}'] = min(int(n) for n, (_, e) in rec['identified'].items() if e['identified'])
                for key, val in cost.items():
                    section = key.rstrip('0123456789')
                    t[section+'_cpu'] += val[0]
                    t[section+'_wall'] += val[1]
                for key, val in zip(('grade_cpu','grade_wall'), bill['grade']):
                    t[key] += val
                t['max_peak_kib'] = max(t['max_peak_kib'], bill['peak'])
                t['lots'] += len(rec['x'])
                t['judged_jobs'] += 128*8
                def track(entry):
                    for key in ('evaluations','jobs','lots','proposals','orders','partition_checks',
                                'pressure_checks','dfs_states','synthetic_lots','closed_draws'):
                        t['search_'+key] += entry[key]
                    t['searches'] += 1
                    t['censored'] += int(not entry['complete'])
                def tally(name, r):
                    total = sums.setdefault(name,[0]*4)
                    for j, inc in enumerate([r['last'], r['jobs'], r['error'], int(r['error']==0)]):
                        total[j] += inc
                tally('reference',grade['reference'])
                tally('sentinel',grade['sentinel'])
                for event in rec['plans'].values():
                    track(event['fit'])
                    t['options'] += len(event['candidates'])
                for n in ('16','32'):
                    versions = grade['locks'][n]
                    info = rec['locks'][n]['search']
                    track(info)
                    coverage.setdefault(n,[]).append(info['compatible'])
                    for sig,r in versions.items():
                        tally(n+'-'+sig,r)
                    if n == '16':
                        for a in rec['locks'][n]['graphs']:
                            check(versions[a+'-16']['answers'] == versions[a+'-32']['answers'])
                    for graph in rec['locks'][n]['graphs'].values():
                        for key in ['size','nodes','cells','entries']:
                            t['max_'+key] = max(t['max_'+key], graph[key])
                if 'frontier' in grade:
                    extra = grade['frontier']
                    track(extra['search'])
                    t['frontier'] += 1
                    t['changed'] += int(extra['grade']['key'] != grade['locks']['16']['pool-16']['key'])
                    tally('expanded-subset',extra['grade'])
            scores[d+'/'+k] = sums
            supports[d+'/'+k] = coverage
        if first:
            counts = first
        work[d] = dict(t)
    return dict(index=digest(INDEX.read_bytes()), scores=scores, work=work, first=counts, compatible=supports)


if __name__ == '__main__':
    print(json.dumps(assess(read()), indent=1, sort_keys=True))
