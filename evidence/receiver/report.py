"""Aggregate all paid observations, graph identities, head fits and cold diagnostics."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
from work.route import canonical,digest
from .screen import BUYERS,KINDS,code,check,charges
from .review.diversity import counts
from .archive import read,HOME,paths


def support(data):
    out = {}
    for b in BUYERS:
        for g in range(16):
            for k in KINDS:
                f = f'{b}/{g}-{k}.json'
                a = data['buy/'+f][0]
                tape = a['tape']
                for v,t in a['locks'].items():
                    n = int(v)
                    s = counts(tape['x'][:n],tape['y'][:n])
                    check(all(s['count']==m['count'] for m in t['stats'].values()))
                    out[v+'/'+f] = s
    return out


def summarize(data,d):
    out,bills,cases = {},{},{}
    for b in BUYERS:
        cost = Counter()
        for phase in ('buy','16','32'):
            check(data[f'{phase}/{b}/key']==code())
        for k in KINDS:
            for n in (16,32):
                rows = []
                awards,work,quals = {},{},Counter()
                for g in range(16):
                    f = f'{b}/{g}-{k}.json'
                    a,c = data['buy/'+f]
                    t,u = data[f'{n}/'+f]
                    check(a['tape']['bill']==charges(a['tape']['x']))
                    check(t['lock']==digest(canonical(a['locks'])))
                    if n==32:
                        cost.update(a['tape']['bill'])
                        cost.update(dict(buy=c['total'][0],wall=c['total'][1],acquire=c['acquire'][0]))
                    cost['grade'+str(n)] += u['total'][0]
                    cost['grade_wall'+str(n)] += u['total'][1]
                    cost['peak'] = max(cost['peak'],c['peak'],u['peak'])
                    for name in ('prior','extended'):
                        cost[name] += c[str(n)][name]['time'][0]
                        stats = a['locks'][str(n)]['stats'][name]
                        work.setdefault(name,Counter()).update({j:v for j,v in stats.items() if type(v)==int})
                    s = d[f'{n}/'+f]
                    rows.append(s)
                    quals.update(charges(a['tape']['x'][:n]))
                    quals['focus'] += t['split']
                    for name,q in t['scores'].items():
                        acc = awards.setdefault(name, Counter())
                        check(len(q['answers'])==256 and sum(q['parts'])==q['hits'])
                        acc.update({key:int(q[key]) for key in ('hits','focus','short','full','mode','approve','renew')})
                        acc['paid_errors'] += min(q['paid'])
                        acc['perfect'] += int(q['hits']==256)
                        acc.update({'goal'+str(j+1):v for j,v in enumerate(q['parts'])})
                        if n==32 and name.endswith('16'):
                            early = data['16/'+f][0]['scores'][name]
                            check(early['sha']==q['sha'])
                            acc['changed'] += int(early['answers']!=q['answers'])
                ranges = {}
                for key in ('count','direct','probes','full','split','split_mass','largest'):
                    values = [r[key] for r in rows if r[key] is not None]
                    if values:
                        ranges[key] = [len(values),min(values),median(values),max(values),values.count(1)]
                out[f'{b}-{n}-{k}'] = dict(support=ranges,acquisition=quals,scores=awards,work=work)
        bills[b] = cost
        for g in range(16):
            a,z = [data[f'buy/{b}/{g}-{k}.json'][0]['tape'] for k in KINDS[3:]]
            first = next((j for j,(u,v) in enumerate(zip(a['y'],z['y']),1) if u!=v),33)
            check(a['x'][:first]==z['x'][:first])
            cases[f'{b}-{g}'] = first if first<33 else None
    return dict(results=out,bill=bills,first=cases)


if __name__=='__main__':
    rows = read(HOME,paths)
    d = support(rows)
    print(json.dumps(dict(groups=summarize(rows,d),diversity=d),separators=(',',':'),sort_keys=True))
