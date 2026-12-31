"""Reconstruct first and second-order accuracy, miscalibration and all crossings."""
import math
import numpy as np
from .collect import read,ROOT,measure
from .host import LAWS,site,project
from work.route import require,commit_once,canonical
from changeover.result import timing

PLAN = {'blind':('search','writer'),'blocks':('search','paired','writer'),
        'challenge':('search','challenge','writer')}
CAPS = ('16','frozen','cold')


def plane(w):
    a,b = [np.array([project(t,j) for j in range(256)]) for t in w]
    return a[:,None]<=b[None,:]


def metric(records):
    good = np.array([[v['credit'] for v in row] for row in records])
    errors = np.array([[v['absolute'] for v in row] for row in records])
    info = dict(hits=good.sum(0).tolist(),by_group=good.tolist(),
                absolute=(errors.sum(0)/1024).tolist(),solved=(good>=104).sum(0).tolist(),
                failed=sum(not v['eligible'] for row in records for v in row))
    for j,mode in [(1,'freeze'),(2,'reopen')]:
        when = [16 if r[0]>=104 else 32 if r[j]>=104 else None for r in good]
        info[mode] = dict(first=when,censored=when.count(None),
                          capped=sum(n or 32 for n in when)/8)
    return info


def summary(plan=PLAN):
    clocks,table,diagnostics = {},{},{}
    for b,arms in plan.items():
        tapes = read('tapes',b)
        clocks[b] = dict(**timing(t['cost'] for t in tapes.values()),
                         acquisitions=sum(t['purchases']['32']['actions'] for t in tapes.values()))
        reference = read('grade-oracle',b)
        for a in arms:
            grades,fits = read('grade-'+a,b),read(a,b)
            clocks[a+'-'+b] = dict(grade=timing(t['cost'] for t in grades.values()),
                    fit=timing(cap['cost'] for t in fits.values() for cap in t['caps'].values()))
            for name in next(iter(grades.values()))['caps']['16']:
                tag = b+'-'+name
                require(tag not in table,'model')
                table[tag],diagnostics[tag] = {},{}
                for law in LAWS:
                    cases = [(g,k) for g,k in grades if k==law]
                    outputs = [[grades[key]['caps'][n][name] for n in CAPS] for key in cases]
                    table[tag][law] = metric(outputs)
                    if law not in LAWS[3:]:
                        continue
                    records = []
                    for key,stages in zip(cases,outputs):
                        s = site(*key)
                        target = np.asarray(reference[key]['caps']['32']['counts'])
                        early,cold = [fits[key]['caps'][n]['models'][name] for n in ('16','32')]
                        trial = [int((plane(m['v'])==plane(s['v'])).sum()) for m in (early,cold)]
                        tags = [m.get('rule',m['kind']) for m in (early,cold)]
                        totals = []
                        for r,n in zip(stages,(16,32,32)):
                            seen = np.asarray(r['counts'])
                            totals.append([int(sum(seen[:16]==target[:16])),
                                      int(sum(seen[16:32]==target[16:32])) if n==32 else None,
                                      int(sum(seen[n:]==target[32:])),r['head'][1]*s['sign']])
                        records.append(dict(plane=trial,rule=tags,alignment=totals))
                    diagnostics[tag][law] = records
    m = len(table)
    M = len(LAWS)*(math.comb(m,2)+math.comb(2*m,2))
    scores = {tag:{k:[(v-u)/10.24 for v,u in zip(table[tag][k]['hits'],
              table['challenge-live'][k]['hits'])] for k in LAWS} for tag in table}
    return dict(summary=table,metrology=diagnostics,points_minus_active_live=scores,methods=m,
                clocks=clocks,M=M,radius=math.sqrt(2*math.log(40*M)/8))


if __name__=='__main__':
    r,c = measure(summary)
    commit_once(ROOT/'report.json',canonical(r)+b'\n')
    print(c,r['M'],r['radius'])
    for name,info in r['summary'].items():
        if name.split('-')[1] in ('live','once','middle','initial','scramble','vote','cut',
                                  'wrong_rules','challenge','paired','protected'):
            print(name,*(info[k]['hits'] for k in LAWS[3:]),sum(q['failed'] for q in info.values()))
