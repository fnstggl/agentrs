"""Recompute every paired charge, conditional error floor and conventional decision."""
from collections import Counter
from statistics import mean
import json
from work.route import digest,canonical
from .archive import read,HOME,paths
from .host import answers,KINDS
from .pair_data import dataset,BUYERS,MODES
from .screen import check
from .limit import bound


def practice(rows):
    report = {}
    counts = Counter()
    for j,tag in enumerate(rows['practice/index']):
        data,bill = rows[f'practice/{j}.json']
        check(digest(canonical(data))==tag)
        counts['cpu'] += bill['time'][0]
        counts['wall'] += bill['time'][1]
        counts['peak'] = max(counts['peak'],bill['peak'])
        for r in data:
            counts.update(r['bill'])
            a,z = [x+y for x,y in zip(r['observed'],r['future'])]
            first = next((i+1 for i,(u,v) in enumerate(zip(a,z)) if u!=v),33)
            counts['first_prefix'] += first<=16
            counts['first_late'] += 16<first<=32
            counts['same'] += first==33
            counts['pair_bits'] += sum(u!=v for u,v in zip(a,z))
    for m in MODES:
        steps = rows[f'paired-{m}/steps.json']
        check(len(steps)==500)
        windows = {}
        for i,j in ((0,5),(5,50),(50,450),(450,500)):
            windows[str(j*20)] = {k:mean(s[k] for s in steps[i:j]) for k in ('forecast','paired','loss','grad')}
        report[m] = dict(windows=windows,final=steps[-1]['key'],peak=max(s['peak'] for s in steps),
                cpu=sum(s['update'][0]+s['read'][0] for s in steps),
                wall=sum(s['update'][1]+s['read'][1] for s in steps))
    check(report['live']['final']==report['parity']['final'])
    return dict(practice=counts,training=report)


def assess(rows,b):
    limits = bound(rows,b)
    cost = Counter()
    results = {}
    for k in KINDS:
        stats = Counter()
        for g in range(16):
            f = f'{b}/{g}-{k}.json'
            a,bill = rows['buy/'+f]
            tape = a['tape']
            cost.update(tape['bill'])
            cost.update(cpu=bill['total'][0],wall=bill['total'][1],acquire=bill['acquire'][0])
            cost['peak'] = max(cost['peak'],bill['peak'])
            for n in (16,32):
                scores,timing = rows[f'{n}/'+f]
                cost.update(grade_cpu=timing['total'][0],grade_wall=timing['total'][1])
                cost['peak'] = max(cost['peak'],timing['peak'])
                for key,value in scores['scores'].items():
                    for metric in ('hits','focus','full','approve','mode','renew'):
                        stats[f'{n}-{key}-{metric}'] += value[metric]
                for name in ('prior','extended'):
                    cost[name] += bill[str(n)][name]['time'][0]
                    check(a['locks'][str(n)]['stats'][name]['complete'])
            if k in KINDS[3:]:
                # Evaluator only. Replay the other law on exactly these same 14 chosen words.
                other = KINDS[3] if k==KINDS[4] else KINDS[4]
                mirror = answers(g,other,tape['x'][2:16])
                sign = 1-tape['y'][0]
                for row,y,z,x in zip(tape['events'][2:16],tape['y'][2:16],mirror,tape['x'][2:16],strict=True):
                    v = row['stats']
                    stats.update(probes=1,forks=int(len(x)==4),opportunities=y^z)
                    if v:
                        stats['posterior_squared'] += (v['one_units']/v['prior_units']-y)**2
                        stats['eligible'] += int(not v.get('fallback',True))
                        if 'paired' in v or 'toggle_units' in v:
                            h = v['paired'] if 'paired' in v else v['toggle_units']/v['prior_units']
                            stats['delta_squared'] += (h-(y^z))**2
                            stats['predicted'] += h
                        if 'learned_unsigned' in v:
                            stats['learned_squared'] += (v['learned_unsigned']-(y^sign))**2
        results[k] = stats
    return dict(bound=limits,work=cost,results=results)


if __name__=='__main__':
    rows = {**read(HOME,paths),**dataset('adaptive')}
    print(json.dumps(dict(training=practice(dataset('experience')),
                          buyers={b:assess(rows,b) for b in BUYERS}),separators=(',',':'),sort_keys=True))
