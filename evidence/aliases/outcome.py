"""Paired follow-up summary. Each contrast is recoverable by subtraction in group order."""
import json
import gzip
from math import comb,sqrt,log
from .acquire import ROOT,read,ids
from .host import KINDS
from .judge import DEADLINES
from work.route import require,canonical,commit_once

BUYERS = ('delayed','short','blind','rotated','split')


def report(b):
    tapes,ordinary,learned,induce,emit = [read(tag,b) for tag in
                                         ('tapes','scores','written','fits','emitted')]
    for rows in (tapes,ordinary,learned,induce,emit):
        require([(q['g'],q['k']) for q in rows]==list(ids()) and all(q['buyer']==b for q in rows),'pairs')
    costs = {}
    for stage,rows in (('acquire',tapes),('ordinary',ordinary),('neural',learned),
                       ('search',induce),('emit',emit)):
        c = [q['cost'] for q in rows] if 'cost' in rows[0] else [
            m['cost'] for q in rows for m in q['caps'].values()]
        costs[stage] = dict(cpu=sum(v['cpu'] for v in c),wall=sum(v['wall'] for v in c),
                            slowest=max(v['cpu'] for v in c),peak=max(v['kib'] for v in c))
    costs['settings'] = {a:{h:sum(t['data']['prices'][a][h] for t in tapes)
                            for h in tapes[0]['data']['prices'][a]} for a in ('16','32')}
    costs['init'] = json.loads((ROOT/f'init-{b}.json').read_bytes())
    costs['lines'] = sum(v['work']['program_lines'] for r in induce for v in r['caps'].values())
    scores = {}
    for law in KINDS:
        arms = {}
        for kind in (ordinary,learned):
            for name in kind[0]['arms']:
                require(name not in arms,'name collision')
                outcomes = [[v['arms'][name][h]['hits'] for h,_,_ in DEADLINES]
                            for v in kind if v['k']==law]
                first = [16 if u>=116 else 32 if v>=116 else 33 for u,v,w in outcomes]
                arms[name] = dict(hits=outcomes,sums=list(map(sum,zip(*outcomes))),first=first,
                                  capped=sum(min(32,v) for v in first),
                                  solved=[sum(v>=116 for v in u) for u in zip(*outcomes)])
        require(len(arms)==22,'competitors')
        scores[law] = arms
    return dict(cost=costs,report=scores)


def archived(name):
    return json.loads(gzip.decompress((ROOT/f'{name}.json.gz').read_bytes()))


def main():
    n = 8*22
    total = 5*(comb(n,2)+comb(2*n,2))
    data = {b:report(b) for b in BUYERS}
    late = archived('late-grades')
    rr = archived('reopen')
    table = {k:{a:sum(row['arms'][a]['hits'] for row in late if row['k']==k)
                for a in late[0]['arms']} for k in KINDS[3:]}
    lp = 2*comb(len(late[0]['arms']),2)
    prices = dict(late_arms=sum(r['bill']['cpu'] for g in rr for r in g['rows']),
                  cold=sum(r['cost']['cpu'] for g in rr for r in g['rows']),
                  buy=sum(g['price']['cpu'] for g in rr),judge=sum(r['cost']['cpu'] for r in late))
    late_out = dict(total=table,costs=prices,contrasts=lp,radius=sqrt(2*log(40*lp)/8))
    out = dict(data=data,m=total,radius=sqrt(2*log(40*total)/8),late=late_out)
    for k in KINDS[3:]:
        for b in BUYERS:
            print(k,b,{a:v['sums'] for a,v in data[b]['report'][k].items() if a in
                        ('live','expansion','posterior','cut','profile')})
    for m in ('acquire','search','emit','ordinary','neural','init'):
        print(m,sum(row['cost'][m]['cpu'] for row in data.values()))
    print('radii',total,out['radius'],lp,late_out['radius'],prices)
    commit_once(ROOT/'outcome.json',canonical(out)+b'\n')


if __name__=='__main__':
    main()
