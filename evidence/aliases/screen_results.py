"""Recompute trajectories and work from all deployment records."""
from math import comb,log,sqrt,ceil
from .acquire import ROOT, BUYERS, read, ids
from .host import KINDS, source, trigger
from .judge import DEADLINES
from work.route import canonical, commit_once,require


def collect():
    data = {}
    for buyer in BUYERS:
        tapes,chosen,scores = [read(h,buyer) for h in ('tapes','repaired','scores')]
        for rows in (tapes,chosen,scores):
            require([(u['g'],u['k']) for u in rows]==list(ids()) and
                    all(u['buyer']==buyer for u in rows),'group membership')
        costs = {}
        for name,items in [('acquire',[t['cost'] for t in tapes]),
                           ('induce',[c['cost'] for row in chosen for c in row['caps'].values()]),
                           ('deploy',[t['cost'] for t in scores])]:
            costs[name] = dict(cpu=sum(t['cpu'] for t in items),wall=sum(t['wall'] for t in items),
                               peak=max(t['kib'] for t in items),slowest=max(t['cpu'] for t in items))
        costs['prices'] = {a:{h:sum(t['data']['prices'][a][h] for t in tapes)
                              for h in tapes[0]['data']['prices'][a]} for a in ('16','32')}
        costs['proposals'] = {h:sum(v['work'][h] for row in chosen for v in row['caps'].values())
                              for h in ('program_lines','cond_rules','partial','proposed','unique')}
        costs['encoded'] = sum(len(raw) for row in chosen for c in row['caps'].values()
                               for raw in c['raw'].values())
        report = {}
        for law in KINDS:
            rr = [r for r in scores if r['k']==law]
            result = {}
            for arm in rr[0]['arms']:
                hits = [[z['arms'][arm][d]['hits'] for d,a,n in DEADLINES] for z in rr]
                require(all(not z['arms'][arm][d]['fail'] for z in rr for d,a,n in DEADLINES),'cap')
                first = [16 if h>=116 else 32 if f>=116 else 33 for h,f,c in hits]
                result[arm] = dict(hits=hits,sums=list(map(sum,zip(*hits))),
                                   solved=[sum(v>=116 for v in x) for x in zip(*hits)],
                                   first=first,capped=sum(min(32,v) for v in first))
            report[law] = result
        diagnostics = []
        for z in chosen:
            s = source(z['g'],z['k'])
            if s[0] not in KINDS[3:]:
                continue
            for a,c in z['caps'].items():
                for name in ('posterior','profile','full'):
                    law,rule = c['models'][name]
                    flags = sum(trigger(rule,x)!=trigger(s[1],x) for x in range(4096))
                    correct = sum(t in {tuple(sorted(z[:2])+z[2:]) for z in s[1]}
                                  for t in [tuple(sorted(p[:2])+p[2:]) for p in rule])
                    diagnostics.append([z['g'],s[0],int(a),name,law,len(rule),correct,flags])
        data[buyer] = dict(costs=costs,report=report,rules=diagnostics)
    arms = len(report['Keep'])*len(BUYERS)
    pairs = len(KINDS)*(comb(arms,2)+comb(2*arms,2))
    return dict(data=data,arms=arms,contrasts=pairs,radius=sqrt(2*log(40*pairs)/8),
                groups_for_half_margin=ceil(2*log(40*pairs)/(2/128)**2))


if __name__=='__main__':
    r = collect()
    print({k:v for k,v in r.items() if k!='data'})
    for b,v in r['data'].items():
        print(b,v['costs'])
        for k in KINDS:
            print(k,{a:z['sums'] for a,z in v['report'][k].items()
                     if k in KINDS[3:] or a in ('profile','posterior')})
    commit_once(ROOT/'screen.json',canonical(r)+b'\n')
