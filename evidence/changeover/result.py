"""Whole-group summary for feasibility only. Same actions within each buyer."""
import json
import math
from statistics import mean
from .collect import ROOT,read
from .host import LAWS,world
from work.route import canonical,require,commit_once

BUYERS = dict(balanced=['search'],variance=['search'],
              active=['search','tree'],hub=['search','tree','hub'])
CAPS = ('16','frozen','cold')


def timing(charges):
    costs = list(charges)
    return dict(cpu=sum(a['cpu'] for a in costs),wall=sum(a['wall'] for a in costs),
                peak_kib=max(a['kib'] for a in costs),max_cpu=max(a['cpu'] for a in costs))


def summarize(rows):
    return dict(hits=[sum(r['credit'] for r in col) for col in zip(*rows)],
                absolute=[sum(r['absolute'] for r in col)/1024 for col in zip(*rows)],
                rejected=sum(not r['eligible'] for u in rows for r in u),
                by_group=[[r['credit'] for r in u] for u in rows],
                **{path:cross(rows,j) for path,j in [('freeze',1),('reopen',2)]})


def cross(rows,j):
    first = [16 if r[0]['credit']>=116 else 32 if r[j]['credit']>=116 else None for r in rows]
    return dict(first=first,solved=8-first.count(None),censored=first.count(None),
                capped=sum(v or 32 for v in first)/8)


def service():
    trials = read('service','active')
    info = {}
    for method in ['fresh','retain','final']:
        series = [r['records'][method] for r in trials.values()]
        info[method] = dict(**timing(v['cost'] for v in series),updates=sum(v['updates'] for v in series),
                            mismatches=sum(not v['same'] for v in series),
                            overruns=sum(not v['eligible'] for v in series),
                            copied=sum(v['copied'] for v in series))
    info['index'] = next(iter(trials.values()))['setup']
    def group(g,m):
        return sum(trials[g,k]['records'][m]['cost']['cpu'] for k in LAWS)
    info['groups'] = [1-group(g,'retain')/group(g,'fresh') for g in range(102300,102308)]
    info['saving'] = 1-info['retain']['cpu']/info['fresh']['cpu']
    info['avg'] = mean(info['groups'])
    return info


def summarize_all():
    table,effort,exact = {},{},{}
    for b,solvers in BUYERS.items():
        trials = read('tapes',b)
        effort[b] = dict(buy=timing(t['cost'] for t in trials.values()),
                         readings=sum(t['prices']['32']['readings'] for t in trials.values()),
                         jobs=sum(t['prices']['32']['jobs'] for t in trials.values()),
                         tokens=sum(t['prices']['32']['tokens'] for t in trials.values()))
        if b in ('balanced','variance'):
            effort[b]['design'] = json.loads((ROOT/f'{b}.json').read_bytes())['cost']
        if b=='active':
            effort[b]['replay'] = timing(t['cost'] for t in read('replay-purchase',b).values())
        for s in solvers:
            grades = read('grade-'+s,b)
            fits = read(s,b)
            tag = b+'-'+s
            effort[tag] = dict(grade=timing(t['cost'] for t in grades.values()),
                               fits=timing(u['cost'] for t in fits.values() for u in t['caps'].values()))
            if (ROOT/f'replay-{s}-{b}.json.gz').exists():
                effort[tag]['replay'] = timing(t['cost'] for t in read('replay-'+s,b).values())
            models = list(next(iter(grades.values()))['caps']['16'])
            for name in models:
                tag = b+'-'+name
                table[tag],exact[tag] = {},{}
                for law in LAWS:
                    rows = [[r['caps'][n][name] for n in CAPS] for (g,k),r in grades.items() if k==law]
                    require(len(rows)==8,'groups')
                    table[tag][law] = summarize(rows)
                    if law in LAWS[3:]:
                        recovered = []
                        for n in ('16','32'):
                            pairs = [(g,r['caps'][n]['models'][name])
                                     for (g,k),r in fits.items() if k==law]
                            recovered.append(sum(u['kind']==law and
                                sorted(u['recipe'])==sorted(world(g,law)['recipe']) for g,u in pairs))
                        exact[tag][law] = recovered
    # Including cross-buyer differences controls the larger descriptive family.
    total = len(table)
    tests = len(LAWS)*(math.comb(total,2)+math.comb(2*total,2))
    radius = math.sqrt(2*math.log(40*tests)/8)
    vs_tree = {a:{k:[(h-l)/10.24 for h,l in zip(r[k]['hits'],table['active-tree'][k]['hits'])]
                  for k in LAWS} for a,r in table.items()}
    return dict(summary=table,points_vs_active_tree=vs_tree,exact=exact,effort=effort,
                service=service(),M=tests,radius=radius)


if __name__=='__main__':
    output = summarize_all()
    commit_once(ROOT/'result.json',canonical(output)+b'\n')
    for name,block in output['summary'].items():
        print(name,' '.join('/'.join(map(str,r['hits'])) for r in block.values()))
    print(output['M'],output['radius'],output['service'])
