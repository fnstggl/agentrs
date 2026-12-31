"""Reconstruct exploratory contrasts. All inference units are complete groups."""
import json
from math import comb,log,sqrt
from .collect import read,ROOT,measure
from .host import LAWS
from .report import timing
from work.route import require,canonical,digest,commit_once


def group(rows,k):
    return [rows[g,k] for g in range(197100,197108)]


def compare(series,ref):
    require(set(series[ref]) in (set(LAWS),set(LAWS[3:])),'laws')
    require(all(d.keys()==series[ref].keys() and all(len(v)==8 for v in d.values())
                for d in series.values()),'denominator')
    totals = {a:{k:sum(v) for k,v in d.items()} for a,d in series.items()}
    effects = {a:{k:(totals[ref][k]-u)/10.24 for k,u in d.items()} for a,d in totals.items()}
    m = comb(len(series),2)*len(series[ref])
    radius = sqrt(2*log(40*m)/8)
    bounds = {a:{k:[max(-100,u-100*radius),min(100,u+100*radius)] for k,u in d.items()}
              for a,d in effects.items() if a!=ref}
    return dict(credit=series,hits=totals,reference=ref,points_over=effects,
                intervals_points=bounds,M=m,radius=radius)


def late():
    fits,grades = read('revision','late'),read('grade-revision','late')
    ref,models = read('grade-challenge','late'),read('challenge','late')
    raw = read('tapes','late')
    controls = read('tapes','neutral')
    split = [r['split'] for r in group(grades,'Queue')]
    require(split==[r['split'] for r in group(grades,'Flexible')],'pairing')
    scores,clocks = {},{}
    for name in next(iter(grades.values()))['scores']:
        for head in ('common','own'):
            scores[name+'-'+head] = {
                k:[r['scores'][name][head]['credit'] for r in group(grades,k)] for k in LAWS}
        if name!='frozen':
            clocks[name] = timing(t['branches'][name]['cost'] for t in fits.values())
    for cap in ('16','frozen','cold'):
        scores['conventional-'+cap] = {
            k:[r['caps'][cap]['challenge']['credit'] for r in group(ref,k)] for k in LAWS}
    clocks['conventional'] = timing(v['cost'] for a in models.values() for v in a['caps'].values())
    clocks['loading'] = timing(a['loading'] for a in fits.values())
    for label,r in [('late',raw),('neutral_tape',controls),('judge',grades),('rival_judge',ref)]:
        clocks[label] = timing(u['cost'] for u in r.values())
    return dict(**compare(scores,'advance-common'),split=split,clocks=clocks,
                snapshot_bytes=sum(t['size'] for t in fits.values()),
                forfeits=sum(not z['eligible'] for t in grades.values() for z in t['scores'].values()))


def recipients():
    def load(name):
        records = json.loads((ROOT/f'recipient-{name}.json').read_bytes())
        require([(u['g'],u['k']) for u in records]==[(g,k) for g in range(197100,197108)
                    for k in LAWS[3:]],'recipients')
        return {(u['g'],u['k']):u for u in records}
    fits,grades = load('bind'),load('grade')
    tapes = read('tapes','challenge')
    choices,accept,clocks,wire = {},{},{},{}
    for name in next(iter(fits.values()))['models']:
        choices[name] = {k:[r['scores'][name]['credit'] for r in group(grades,k)] for k in LAWS[3:]}
        accept[name] = {k:[r['models'][name]['accept'] for r in group(fits,k)] for k in LAWS[3:]}
        clocks[name] = timing(t['models'][name]['cost'] for t in fits.values())
        wire[name] = sum(t['models'][name]['wire'] for t in fits.values())
    clocks['judge'] = timing(t['cost'] for t in grades.values())
    clocks['collect'] = timing(t['cost'] for t in fits.values())
    clocks['donor_fit'] = timing(t['donor_fit'] for t in fits.values())
    clocks['donor_buy_full'] = timing(tapes[key]['cost'] for key in fits)
    return dict(**compare(choices,'intact'),accept=accept,wire=wire,clocks=clocks,
                actions=sum(t['price']['actions'] for t in fits.values()),
                forfeits=sum(not z['eligible'] for t in grades.values() for z in t['scores'].values()))


def services():
    raw,judge = read('service','challenge'),read('grade-service','challenge')
    clocks,quality = {},{}
    for name,svc in next(iter(raw.values()))['services'].items():
        labels = sorted(svc['decisions'],key=int)
        schedules = [r['services'][name] for r in raw.values()]
        history = [q for d in schedules for q in d['decisions'].values()]
        clocks[name] = dict(**timing(d['cost'] for d in schedules),
                        calls=len(history),reused=sum(u['reuse'] for u in history),
                        changed=sum(u['changed'] for u in history),
                        max_bytes=max(u['stored'] for u in history),
                        cumulative_bytes=sum(u['stored'] for u in history),
                        forfeits=sum(not d['eligible'] for d in schedules))
        quality[name] = {k:[[r['decisions'][name][n]['credit'] for r in group(judge,k)]
                           for n in labels] for k in LAWS}
    totals = {a:{k:list(map(sum,steps)) for k,steps in d.items()} for a,d in quality.items()}
    require(quality['final']==quality['final_empty'],'final control')
    delta,eligible = {},[]
    for name,table in totals.items():
        if name.startswith('final'):
            continue
        delta[name] = {k:[(u-v)/10.24 for u,v in zip(table[k],totals['full'][k],strict=True)]
                       for k in LAWS}
        if min(min(a) for a in delta[name].values())>-2 and not clocks[name]['forfeits']:
            eligible.append(name)
    saving = {a:1-clocks['retain']['cpu']/clocks[a]['cpu'] for a in delta if a!='retain'}
    verdict = 'INCONCLUSIVE'
    if 'retain' not in eligible or any(saving[a]<.20 for a in ['ablate',*set(eligible)-{'retain'}]):
        verdict = 'RETENTION_UNSUPPORTED'
    return dict(credit=quality,hits=totals,clocks=clocks,points_vs_full=delta,qualify=eligible,
                joint_M=4*len(LAWS)*comb(len(delta),2)+len(LAWS),
                active_saving_fraction=saving,verdict=verdict,
                startup=[t['setup'] for t in raw.values() if t['setup']],
                judge=timing(t['cost'] for t in judge.values()))


def run():
    names = ['revision-late','grade-revision-late','challenge-late','grade-challenge-late',
             'tapes-late','tapes-neutral','service-challenge','grade-service-challenge',
             'sites-challenge','tapes-challenge']
    paths = [ROOT/(n+'.json.gz') for n in names]+[ROOT/f'recipient-{q}.json' for q in ('grade','bind')]
    return dict(late=late(),recipients=recipients(),service=services(),
                sources={p.name:digest(p.read_bytes()) for p in paths})


if __name__=='__main__':
    data,c = measure(run)
    commit_once(ROOT/'aux.json',canonical(data)+b'\n')
    print(c)
    for k,d in data.items():
        if 'hits' in d:
            print(k,d.get('verdict'),d.get('radius'))
            for name,row in d['hits'].items():
                print(name,*(row[a] for a in LAWS[3:]))
