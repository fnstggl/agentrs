"""Join first and second deployment grades without modifying the first record."""
import json
import math
from .report import PLAN,CAPS,ROOT,LAWS,metric,timing,plane,site
import numpy as np
from .collect import measure,read
from work.route import digest,canonical,commit_once,require

NEW = {b:('sites',) for b in PLAN} | {'invest':('sites','writer','search','challenge')}


def label(b,a,model):
    return '-'.join([b,'sites',model] if a=='sites' else [b,model])


def reconstruct():
    original = json.loads((ROOT/'report.json').read_bytes())
    out = {s:original[s] for s in ('summary','metrology','clocks')}
    require(len(out['summary'])==62,'original')
    sources = {'report.json':digest((ROOT/'report.json').read_bytes())}
    for b,arms in NEW.items():
        for stage in ['tapes','grade-oracle']+[s for a in arms for s in (a,'grade-'+a)]:
            name = f'{stage}-{b}.json.gz'
            sources[name] = digest((ROOT/name).read_bytes())
        for a in arms:
            r = summary_one(b,a)
            for t in ('summary','metrology'):
                for tag,info in r[t].items():
                    key = label(b,a,tag.removeprefix(b+'-'))
                    require(key not in out[t],'duplicate')
                    out[t][key] = info
            for key,value in r['clocks'].items():
                require(out['clocks'].setdefault(key,value)==value,'timing')
    table = out['summary']
    m = len(table)
    require(m==179,'methods')
    M = len(LAWS)*(math.comb(m,2)+math.comb(2*m,2))
    radius = math.sqrt(2*math.log(40*M)/8)
    require(radius>=2,'explicit clipping')
    def compare(a,b):
        return {k:[(u-v)/10.24 for u,v in zip(table[a][k]['hits'],table[b][k]['hits'],strict=True)]
                for k in LAWS}
    ref = 'challenge-sites-live'
    return dict(**out,methods=m,M=M,radius=radius,clipped_fraction=[-1,1],sources=sources,
            live_minus_arm_points={tag:compare(ref,tag) for tag in table})


def summary_one(b,a):
    grades,fits = read('grade-'+a,b),read(a,b)
    ref,tapes = read('grade-oracle',b),read('tapes',b)
    clocks = {b:dict(**timing(t['cost'] for t in tapes.values()),
                    acquisitions=sum(t['purchases']['32']['actions'] for t in tapes.values())),
              a+'-'+b:dict(fit=timing(c['cost'] for f in fits.values() for c in f['caps'].values()),
                            grade=timing(t['cost'] for t in grades.values()))}
    table,checks = {},{}
    for model in next(iter(grades.values()))['caps']['16']:
        tag = b+'-'+model
        table[tag],checks[tag] = {},{}
        for k in LAWS:
            keys = [q for q in grades if q[1]==k]
            rows = [[grades[q]['caps'][cap][model] for cap in CAPS] for q in keys]
            table[tag][k] = metric(rows)
            if k in LAWS[:3]:
                continue
            data = []
            for q,scores in zip(keys,rows,strict=True):
                truth = site(*q)
                tgt = np.array(ref[q]['caps']['32']['counts'])
                models = [fits[q]['caps'][m]['models'][model] for m in ('16','32')]
                agree = [int((plane(m['v'])==plane(truth['v'])).sum()) for m in models]
                modes = [m.get('rule',m['kind']) for m in models]
                aligned = []
                for record,n in zip(scores,(16,32,32),strict=True):
                    obs = np.array(record['counts'])
                    aligned.append([int(sum(obs[:16]==tgt[:16])),
                            int(sum(obs[16:32]==tgt[16:32])) if n==32 else None,
                            int(sum(obs[n:]==tgt[32:])),record['head'][1]*truth['sign']])
                data.append(dict(plane=agree,rule=modes,alignment=aligned))
            checks[tag][k] = data
    return dict(summary=table,metrology=checks,clocks=clocks)


if __name__=='__main__':
    r,c = measure(reconstruct)
    commit_once(ROOT/'second_results.json',canonical(r)+b'\n')
    print(c,r['methods'],r['M'],r['radius'])
    for key,data in r['summary'].items():
        if '-sites-' in key and key.rsplit('-',1)[1] in ('live','analytic','extended','early','middle','cut','scramble'):
            print(key,*(data[k]['hits'] for k in LAWS[3:]))
