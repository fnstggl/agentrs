"""Count shared calls once. Keep cap pricing separate from elapsed work."""
import json
import gzip
from statistics import mean
from .records import read,ROOT,path,NAMES,BUYERS,canonical,commit_once,require

LEARNED = ('two','one','few','medium','zero','exposure','variance','scramble')
PANEL = (*BUYERS,*LEARNED)


def sum_cpu(items):
    return sum(x['cpu'] for x in items)


def prior():
    result = {}
    for tag in ['practice','exceptions','value_practice','theta','smoothed','value_theta']:
        data = json.loads(gzip.decompress(path(tag).read_bytes()))
        if tag in ['practice','exceptions','value_practice']:
            direct = tag!='value_practice'
            result[tag] = dict(actions=sum(r['prices']['actions'] for r in data),
                               words=sum(r['prices']['resets'] for r in data),
                               cpu=sum_cpu(data if direct else [r['cost'] for r in data]))
        else:
            rows = [v for r in data for v in r['models']]
            result[tag] = dict(cpu=sum_cpu(r['cost'] for r in rows),
                               init=sum_cpu(r['init'] for r in rows if 'init' in r),
                               grade=sum_cpu(r['judge'] for r in rows if 'judge' in r)
                                   +sum_cpu(r['othercost'] for r in rows if 'othercost' in r)
                                   +sum_cpu(r['cross']['cost'] for r in data if 'cross' in r),
                               prep=sum_cpu(t for r in data for t in
                                             ([r['prep']] if tag=='value_theta' else r['prep'])))
    return result


def schedule(b):
    t = read('tapes-'+b)
    out = dict(actions=sum(r['prices']['32']['actions'] for r in t.values()),
               buy=sum_cpu(r['cost'] for r in t.values()))
    levels = {}
    for tag in ('base','fit','strong','ballots','smoothfit'):
        if not path(tag+'-'+b).exists():
            continue
        records = read(tag+'-'+b)
        require(all(v['sha']==t[k]['sha'] for k,v in records.items()),'meter link')
        arms = [v for d in records.values() for v in d['arms'].values()]
        out[tag+'_priced'] = sum_cpu(a['cost'] for a in arms)
        if tag in ('ballots','smoothfit'):
            blocks = [v for d in records.values() for v in d['blocks'].values()]
            out[tag] = (sum_cpu(a['emission'] for a in arms)
                        +sum_cpu(r['charge'] for r in blocks)
                        +sum_cpu(q['cost'] for r in blocks for q in r['banks'].values()))
        elif tag=='fit':
            out[tag] = (sum_cpu(a['emission'] for a in arms)
                        +sum_cpu(d['arms'][v]['shared'] for d in records.values()
                                 for v in ('projected','projected-cold')))
        else:
            out[tag] = out[tag+'_priced']
    for tag in ('grade','evaluated','competition','smoothgrade','checks'):
        if not path(tag+'-'+b).exists():
            continue
        grades = read(tag+'-'+b)
        units = [w for d in grades.values() for v in d['arms'].values() for w in v.values()]
        out[tag] = sum_cpu(v['cost'] for v in units)
        require(all(v['ok'] for v in units),'eligibility')
        if tag=='smoothgrade':
            for k in NAMES:
                records = [r['arms'] for r in grades.values() if r['k']==k]
                levels[k] = [mean(r[name][i]['q'] for r in records)
                             for name,i in [('live','16'),('live','32'),('fresh-cold','32')]]
    for tag in ('smoothaudit','smoothrepeat','audit','identity'):
        if path(tag+'-'+b).exists():
            out[tag] = sum_cpu(v['cost'] for v in read(tag+'-'+b).values())
    return dict(charges=out,quality=levels)


def details():
    schedules = {b:schedule(b) for b in PANEL}
    keys = sorted({k for r in schedules.values() for k in r['charges']})
    totals = {key:sum(r['charges'].get(key,0) for r in schedules.values()) for key in keys}
    # A setup log can be referenced by multiple schedules of one invocation.
    setup = {}
    for p in sorted(ROOT.glob('*-setup.json')):
        data = json.loads(p.read_bytes())
        if not p.name.startswith(('late-','service-')):
            for item in data:
                setup.setdefault(canonical(item),[]).append(p.name)
    replay = read('actioncheck')
    return dict(schedules=schedules,prior=prior(),totals=totals,
                distinct_setup=sum_cpu(json.loads(s) for s in setup),
                setup_groups=list(setup.values()),reset=sum_cpu(v['fee'] for v in replay.values()),
                masks=sum_cpu(v['cost'] for v in replay.values()))


if __name__=='__main__':
    commit_once(ROOT/'report.json',canonical(details())+b'\n')
