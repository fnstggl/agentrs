"""Post hoc upper bounds for any affine rate applied to the actual frozen counts."""
from collections import Counter,defaultdict
from itertools import combinations,product
from math import lcm
from .collect import read,ROOT,measure
from .host import LAWS
from work.route import require,canonical,digest,commit_once


def maximum(xs,ys,d=0):
    require(len(xs)==len(ys)>0,'length')
    den = lcm(*(y.as_integer_ratio()[1] for y in ys),10**10)
    tab = Counter((x,int(y.as_integer_ratio()[0])*(den//y.as_integer_ratio()[1]))
                  for x,y in zip(xs,ys))
    tol = 9*(den//10)+d*(den//10**10)
    buckets = defaultdict(list)
    for (x,y),n in tab.items():
        buckets[x].append((y,n))
    # A constant solution covers the parallel-slab case.
    best = max(sum(n for (_,v),n in tab.items() if abs(Y-v)<=tol)
               for (_,y) in tab for Y in (y-tol,y+tol))
    for ((x,y),(u,v)) in combinations(sorted(tab),2):
        delta = u-x
        if not delta:
            continue
        for i,j in product((-tol,tol),repeat=2):
            dy = v+j-y-i
            hits = sum(n for (a,b),n in tab.items()
                       if abs((y+i-b)*delta+(a-x)*dy)<=tol*delta)
            best = max(best,hits)
    require(all(abs(y-u)>2*tol for values in buckets.values()
                for (y,_),(u,_) in combinations(values,2)),'targets overlap')
    unrestricted = sum(max(n for y,n in items) for items in buckets.values())
    require(best<=unrestricted,'upper bound')
    return [best,unrestricted]


def run():
    out = {}
    for buyer in ('challenge','invest'):
        ref = read('grade-oracle',buyer)
        for arm,tag in [('sites','live'),('challenge','challenge')]:
            results = read('grade-'+arm,buyer)
            entry = out[buyer+'-'+arm] = {}
            for k in LAWS[3:]:
                rows = []
                for key,t in results.items():
                    if key[1]!=k:
                        continue
                    a,b,c = [t['caps'][cap][tag] for cap in ('16','frozen','cold')]
                    target = ref[key]['target']
                    x = b['counts'][32:]
                    require(x==a['counts'][16:] and a['sha']==b['sha'],'frozen')
                    low,high = [maximum(x,target,d) for d in (-1,1)]
                    require(low==high and low[0]>=max(a['hits'],b['hits']),'tolerance')
                    rows.append([a['hits'],b['hits'],*low,c['hits']])
                require(len(rows)==8,'groups')
                entry[k] = dict(rows=rows,total=list(map(sum,zip(*rows))),
                                solved=[sum(t>=104 for t in u) for u in zip(*rows)])
    return dict(columns=['16','frozen','affine_max','any_max','cold'],table=out,
                sources={p.name:digest(p.read_bytes()) for p in ROOT.glob('grade-*.json.gz')
                         if any(p.name==f'grade-{a}-{b}.json.gz'
                         for a in ('sites','challenge','oracle') for b in ('challenge','invest'))})


if __name__=='__main__':
    out,cost = measure(run)
    commit_once(ROOT/'refit_bound.json',canonical(out)+b'\n')
    for name,d in out['table'].items():
        print(name,[(k,r['total'],r['solved']) for k,r in d.items()])
    print(cost)
