"""Count equal-cap comparisons from the released method archives."""
from itertools import combinations
from pathlib import Path
from math import sqrt,log
import sys
if __package__:
    from . import check_sites as s
else:
    import check_sites as s

v=s.v
PLAN={'blind':['search','writer','sites'],'blocks':['search','writer','paired','sites'],
      'challenge':['search','writer','challenge','sites'],'invest':['search','writer','challenge','sites']}


def collect(folder):
    endpoints={}
    for buyer,arms in PLAN.items():
        for arm in arms:
            raw=v.archive(folder,'grade-'+arm,buyer)
            names=sorted(raw[0]['caps']['16'])
            for z in raw:
                for col in s.d.STAGES:
                    v.check(sorted(z['caps'][col])==names,'coverage')
            for model in names:
                tags=(buyer,arm,model)
                endpoints[tags]={}
                for law in v.LAWS:
                    blocks=[[q['caps'][stage][model] for stage in s.d.STAGES] for q in raw if q['k']==law]
                    rows=[[(a['credit'],a['absolute'],0) for a in group] for group in blocks]
                    results=s.d.collect(rows)
                    del results['exact_counts']
                    results['failed']=sum(not z['eligible'] for r in blocks for z in r)
                    endpoints[tags][law]=results
    return endpoints


def bound(keys):
    scores=len(keys)
    each=0
    for budget in (16,32):
        population=[(key,read) for key in keys for read in (['16'] if budget==16 else ['frozen','cold'])]
        each+=sum(1 for _ in combinations(population,2))
    m=len(v.LAWS)*each
    return dict(methods=scores,comparisons=m,radius=sqrt(log(40*m)/4))


def run(folder):
    values=collect(folder)
    previous=[q for q in values if q[0]!='invest' and q[1]!='sites']
    original=[q for q in values if q[0]!='invest']
    v.check([len(previous),len(original),len(values)]==[62,134,179],'method counts')
    intervals=[bound(subset) for subset in (previous,original,values)]
    v.check(intervals[-1]['radius']>=2,'nontrivial bounds')
    result={a:{k:values[(a,'sites','live')][k]['hits'] for k in v.LAWS} for a in PLAN}
    margins={}
    for k in v.LAWS[3:]:
        top=values['challenge','sites','live'][k]['hits']
        margins[k]={t:[a-b for a,b in zip(top,values[('challenge',arm,name)][k]['hits'])]
                    for t,arm,name in [('analytic','sites','analytic'),('extended','sites','extended'),
                                       ('prior_writer','writer','live'),('integer','challenge','challenge')]}
    return dict(unions=intervals,endpoint_sha=v.sha(sorted(values.items())),live=result,active_differences=margins)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('allot')
    print(v.canonical(run(folder)).decode())
