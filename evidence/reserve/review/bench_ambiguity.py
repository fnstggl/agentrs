"""One-replacement and two-label perturbations of the privileged shared graph."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

if __package__:
    from . import bench_records as r
else:
    import bench_records as r

h = r.h


def neighbors(m):
    law,jobs = m
    free = tuple(e for e in h.PAIRS if e not in jobs)
    h.check(len(free)==21,'injected pairs')
    for i,e in enumerate(jobs):
        for spare in free:
            yield ('move',i+1,*spare),(law,jobs[:i]+(spare,)+jobs[i+1:])
        for j in range(i+1,len(jobs)):
            item = list(jobs)
            item[i],item[j] = item[j],item[i]
            yield ('swap',i+1,j+1),(law,tuple(item))


def first(m,words,expected):
    for i,w in enumerate(words):
        actual = h.play(w,m)
        if actual!=expected[i]:
            return i+1
    return len(words)+1


def differences(m,words,truth):
    observed = h.evaluate(words,m)
    idx = [j for j,(u,v) in enumerate(zip(observed,b''.join(truth),strict=True)) if u!=v]
    return (idx[0] if idx else len(observed)),len(idx)


def evaluate(key,tape,held,local):
    original,sign = h.world(*key)
    x,y = tape['x'],held['x']
    paid = [h.display(row,sign) for row in tape['y']]
    future = [h.display(row,sign) for row in held['y']]
    counts = {n:{kind:Counter(tested=0,consistent=0,distinct=0,observed=0)
                 for kind in ('move','swap')} for n in ('16','32')}
    example,locks = {},[]
    order = sorted(neighbors(original))
    reconstructed = []
    for index,(edit,modified) in enumerate(order):
        k = edit[0]
        for row in counts.values():
            row[k]['tested'] += 1
        miss = first(modified,x,paid)
        if miss<=16:
            continue
        difference = h.witness(original,modified)
        train = differences(modified,x,paid)
        h.check(train[0]//14+1==miss,'paid discrepancy')
        offset,amount = differences(modified,y,future)
        error = offset//24+1
        observed = amount>0
        reconstructed.append(dict(index=index,edit=edit,paid=train,
            first=divmod(offset,24) if amount else None,miss=amount))
        h.check(not observed or difference is not None,'contradiction')
        locks.append([edit,miss,difference,error])
        for n,row in counts.items():
            if miss<=int(n):
                continue
            row[k].update(consistent=1,distinct=int(difference is not None),observed=int(observed))
            if difference:
                case = 'visible' if observed else 'unseen'
                detail = dict(edit=edit,word=difference,truth=h.play(difference,original).hex(),
                              other=h.play(difference,modified).hex(),first_goal=error if observed else None)
                example.setdefault(n,{}).setdefault(case,detail)
    r.same(reconstructed,local['matches'],'countermodel records')
    for n,row in counts.items():
        fits = [v for v in reconstructed if v['paid'][0]>=int(n)*14]
        conflict = [v for v in fits if v['miss']]
        worst = max(conflict,key=lambda t:t['miss'])['index'] if conflict else None
        r.same(local['by_prefix'][n],dict(count=len(fits),conflict=len(conflict),worst=worst),
               'neighborhood summary')
        h.check(row['swap']['tested']==276 and row['move']['tested']==504,'neighborhood size')
    return dict(counts=counts,examples=example,sha=r.digest(locks))


def buyer(root,name,held):
    tapes,meta = r.tapes(root,name)
    local = r.read(root,'local-'+name)
    rows = []
    totals = {k:{n:Counter() for n in ('16','32')} for k in ('Reserve','Fill')}
    for key in h.KEYS:
        g,k = key
        h.check(local[key]['sha']==tapes[key]['sha'],'local history')
        if k not in totals:
            continue
        unit = evaluate(key,tapes[key],held[key],local[key])
        for n,arms in unit['counts'].items():
            c = totals[k][n]
            for row in arms.values():
                c.update(row)
            for tag in ('consistent','distinct','observed'):
                c['units_'+tag] += int(any(row[tag] for row in arms.values()))
        rows.append(dict(g=g,k=k,**unit))
    return dict(sha=meta['sha'],counts=totals,rows=rows,
                local=r.digest(list(local.values())),meter=r.timing(q['cost'] for q in local.values()))


def report(root,names):
    held,meta = r.cases(root)
    return dict(goals=meta['sha'],buyers={n:buyer(root,n,held) for n in names})


if __name__=='__main__':
    print(r.canonical(report(Path('reserve'),sys.argv[1:] or (*r.FIXED,'rival','mix'))).decode())
