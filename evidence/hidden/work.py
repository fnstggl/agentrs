from pathlib import Path
import json
from collections import Counter
HERE=Path(__file__).resolve().parent
def seconds(cost):
    return (cost['user']+cost['system'])/1e6
for kind in ('binary','ternary','keep','relabel'):
    totals=Counter()
    for i in range(401,405):
        r=json.loads((HERE/f'pilot{i}{kind}.json').read_text())
        a=r['active']
        for n in [16,32]:
            totals[f'active{n}']+=seconds(a[f'cpu{n}'])
            totals[f'passive{n}']+=seconds(r['passive'][f'cpu{n}'])
            for arm,res in r[f'at{n}'].items():
                totals[arm+str(n)]+=seconds(res['cpu'])
        for q in a['log']:
            totals['offers']+=len(q['predictions'])
            totals['rejections']+=len(q['predictions'])-q['survive']
            totals['disagreement']+=int(len(set(q['predictions']))>=2)
            totals['fallback']+=int(q['plan'] is None)
            totals['all_wrong']+=int(bool(q['predictions']) and q['survive']==0)
        totals['plans']+=a['planner']['steps']
        totals['refuted']+=a['more']['bill']['refuted']
        totals['capped']+=a['more']['bill']['capped']
        totals['skipped']+=a['more']['bill']['skipped']
        totals['arcs']+=a['more']['bill']['arcs']
    print(kind,json.dumps(dict(totals),sort_keys=True))
