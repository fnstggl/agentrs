"""Roll up the complete donor/recipient records without treating goals as groups."""
from collections import defaultdict
from math import log, sqrt, ceil
from statistics import mean
from .records import read, require, canonical, commit_once, ROOT, BUYERS,NAMES


def price(terms):
    data = list(terms)
    return dict(cpu=sum(t['cpu'] for t in data),wall=sum(t['wall'] for t in data),
                count=len(data),kib=max(t['kib'] for t in data))


def panel(b):
    tapes = read('tapes-'+b)
    grades = [read(tag+'-'+b) for tag in ('checks','grade','checked')]
    fits = [read(tag+'-'+b) for tag in ('base','fit','refine')]
    summary = defaultdict(dict)
    for records in grades:
        for law in NAMES:
            rows = [v['arms'] for (g,k),v in records.items() if law==k]
            for name,trial in rows[0].items():
                result = {}
                for cap in trial:
                    units = [r[name][cap] for r in rows]
                    require(len(units)==8,'cases')
                    result[cap] = dict(q=mean(u['q'] for u in units),
                        walk=mean(u['walk'] for u in units),sparse=mean(u['sparse'] for u in units),
                        inverse=mean(u['inverse'] for u in units),pass97=sum(u['q']>=.97 for u in units),
                        invalid=sum(not u['ok'] for u in units))
                summary[law][name] = result
    common = [a['shared'] for r in fits[2].values() for name,a in r['arms'].items()
              if name.startswith('stable')]
    bills = dict(collect=price(r['cost'] for r in tapes.values()),
                 base=price(u['cost'] for r in fits[0].values() for u in r['arms'].values()),
                 ordinary=price(u['cost'] for r in fits[1].values() for u in r['arms'].values()),
                 refine=price(common+[u['emission'] for r in fits[2].values() for u in r['arms'].values()]),
                 grades=price(t['cost'] for q in grades for r in q.values()
                              for a in r['arms'].values() for t in a.values()))
    return dict(results=summary,cost=bills,actions=sum(t['prices']['32']['actions'] for t in tapes.values()))


def transfer(stage):
    tapes,fits,grades = [read(b+'-'+stage,361500) for b in ('receive','recvfit','recvgrade')]
    table = defaultdict(dict)
    for law in NAMES:
        block = [(g,v['arms']) for (g,k),v in grades.items() if k==law]
        for name in block[0][1]:
            units = [r[name] for g,r in block]
            diff = [r[name]['q']-r['cold']['q'] for g,r in block]
            table[law][name] = dict(q=mean(u['q'] for u in units),
                invalid=sum(not u['ok'] for u in units),delta=mean(diff),worst=min(diff),
                losses=sum(t<0 for t in diff),wins=sum(t>0 for t in diff))
    bill = dict(collect=price(t['cost'] for t in tapes.values()),
                detach=price(t['tx'] for t in tapes.values()),
                search=price(t['common'] for t in fits.values()),
                individual=price(a['extra'] for t in fits.values() for a in t['arms'].values()),
                grades=price(a['cost'] for t in grades.values() for a in t['arms'].values()))
    return dict(results=table,cost=bill,wire_bytes=sum(len(bytes.fromhex(t['packet'])) for t in tapes.values()),
                actions=sum(t['prices']['actions'] for t in tapes.values()))


def report():
    trials = {b:panel(b) for b in BUYERS}
    receivers = {b:transfer(b) for b in ('active','offer')}
    costs = dict(goals=price(r['cost'] for stage,start in [('goals',360500),('receiver-goals',361500)]
                             for r in read(stage,start).values()),
                 ident=price(r[n]['cost'] for b in BUYERS for r in read('ident-'+b).values()
                             if '16' in r for n in ('16','32')))
    radius = 2*log(2*100000/.05)
    return dict(donor=trials,receiver=receivers,other=costs,groups=8,paired_radius=sqrt(radius/8),
                sufficient_groups_at_02=ceil(radius/.02**2))


if __name__=='__main__':
    obj = report()
    commit_once(ROOT/'results.json',canonical(obj)+b'\n')
    print('95% radius, sufficient groups',obj['paired_radius'],obj['sufficient_groups_at_02'])
    for key in ('donor','receiver'):
        items = list(obj[key].values())
        print(key,sum(t['actions'] for t in items),'actions')
        for cost in items[0]['cost']:
            print(cost,round(sum(t['cost'][cost]['cpu'] for t in items),3))
    print(obj['other'])
