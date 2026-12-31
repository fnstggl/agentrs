"""Read all stored deployment endpoints and bound exploratory group contrasts."""
import json
from math import log,sqrt,ceil
from statistics import mean
from itertools import permutations
from .seek import POLICIES
from .records import ROOT,BUYERS,NAMES,path,read,digest,canonical,commit_once,require
from .summary import work


def aggregate(b):
    tiers = ('fit','learned','forecast')
    tests = ('grade','grade-learned','grade-forecast')
    tags = ['tapes','replay','identity',*tiers,*tests]
    files = {tag:read(tag+'-'+b) for tag in tags}
    setup = [r['cost'] for tag in ('tapes','replay','identity',*tiers)
             for r in json.loads((ROOT/f'{tag}-{b}-setup.json').read_bytes())]
    costs = dict(setup=work(setup))
    for tag in ('tapes','replay'):
        costs[tag] = work([v['cost'] for v in files[tag].values()])
    costs['identity'] = work([a['cost'] for t in files['identity'].values()
                               for a in t['checks'].values()])
    for tier in tiers+tests:
        costs[tier] = work([v['cost'] for r in files[tier].values()
                          for arm in r['arms'].values() for v in arm.values()])
    q = {k:{} for k in NAMES}
    counts = 0
    for key,t in files['tapes'].items():
        g,k = key
        require(all(recs[key]['sha']==t['sha'] for recs in files.values()),'source')
        for tier,grade in zip(tiers,tests):
            fits = files[tier][key]['arms']
            graded = files[grade][key]['arms']
            require(set(graded)==set(fits),'method')
            for m,stages in graded.items():
                for stage,v in stages.items():
                    counts += not v['within']
                    require(v['within'] or v['q']==0,'cap')
                    lock = fits[m]['16' if stage=='frozen' else stage]
                    require(v['hash']==lock['hash']==digest(lock['raw'].encode()),'deployment')
                    entry = q[k].setdefault(m+'-'+stage,[])
                    require(g==340200+len(entry),'pairing')
                    entry.append(v['q'])
        for stage in ('16','frozen'):
            s = files['grade-forecast'][key]['arms']
            for e in ('plan_sham','plan_restore'):
                require(all(s['plan'][stage][a]==s[e][stage][a] for a in ('q','z','head')),
                        'sham or restore')
    return dict(outcomes=q,costs=costs,violations=int(counts),
                actions=sum(v['bill']['32']['actions'] for v in files['tapes'].values()),
                archives={a:digest(path(a+'-'+b).read_bytes()) for a in tags})


def contrasts(study):
    for k in NAMES:
        for cap in (16,32):
            def current(label):
                return (label.endswith('-16'))==(cap==16)
            for b,data in study.items():
                q = data['outcomes'][k]
                for i,j in permutations(sorted(s for s in q if current(s)),2):
                    yield k,b,i,b,j
            for b,c in permutations(study,2):
                x,y = study[b]['outcomes'][k],study[c]['outcomes'][k]
                for i in sorted(x):
                    if not current(i):
                        continue
                    for j in sorted(y):
                        if current(j) and i.rsplit('-',1)[0]==j.rsplit('-',1)[0]:
                            yield k,b,i,c,j


def combine():
    study = {b:aggregate(b) for b in BUYERS+POLICIES}
    total = 5*(8*(28*27+47*46)+8*7*(28+19*4+9))
    radius = sqrt(2*log(2*total/.05)/8)
    deltas = []
    for k,b,i,c,j in contrasts(study):
        l = study[b]['outcomes'][k][i]
        r = study[c]['outcomes'][k][j]
        require(len(l)==len(r)==8,'groups')
        deltas.append(mean(x-y for x,y in zip(l,r)))
    require(len(deltas)==total,'family')
    largest = max(map(abs,deltas))
    require(radius-largest>=1,'all full intervals')
    return dict(study=study,paired=dict(ordered=total,clusters=8,radius=radius,
                max_abs=largest,interval=[-1,1],means=digest(canonical(deltas)),
                sufficient_groups_for_two_points=ceil(2*log(2*total/.05)/.02**2)))


if __name__=='__main__':
    d = combine()
    commit_once(ROOT/'results.json',canonical(d)+b'\n')
    print(d['paired'])
    print('actions',sum(t['actions'] for t in d['study'].values()),
          'failures',sum(t['violations'] for t in d['study'].values()))
    for k in ('Mesh','Stop'):
        for a in ('live-16','plan-16','challenge-16','live-frozen','plan-frozen','challenge-32'):
            print(k,a,' '.join('%.3f'%(100*mean(t['outcomes'][k][a])) for t in d['study'].values()))
