"""Paired deadline quality and observed service costs."""
from collections import Counter
import json
from pathlib import Path
from lab.graph import check
from rheology.report import inference
from .host import KINDS


def report():
    root=Path(__file__).parent
    data=[json.loads((root/f'service-{i}.json').read_bytes()) for i in range(8)]
    table={}
    pairs={}
    for order in [[4,8,16,32],[32]]:
        name='multi' if len(order)>1 else 'final'
        cases=[r for i in data for r in i['rows'] if r['order']==order]
        check([(r['g'],r['k']) for r in cases]==[(h,k) for h in range(100,132) for k in KINDS])
        curves={}
        cpu={}
        stats=table[name]={}
        for arm in ('retain','memo','erase','fresh','accumulate','solve','counter'):
            records=[r['records'][arm] for r in cases]
            total=Counter()
            for r in records:
                total.update(r['cost'])
            attempts=[t for r in records for t in r['record'].values()]
            y={str(n):[r['record'][str(n)]['correct'] for r in records] for n in order}
            cpu[arm]=[sum(x['cpu'] for x in records[i:i+16]) for i in range(0,128,16)]
            curves[arm]={k:[sum(v[i:i+16])/256 for i in range(0,128,16)] for k,v in y.items()}
            stats[arm]=dict(cpu=sum(cpu[arm]),wall=sum(x['wall'] for x in records),
                histories=cpu[arm],max_bytes=max(t['bytes'] for t in attempts),work=total,
                correct={k:sum(v) for k,v in y.items()},missed=sum(t['miss'] for t in attempts),
                changed=sum(t['hash']!=cases[j]['records']['retain']['record'][k]['hash']
                   for j,r in enumerate(records) for k,t in r['record'].items()))
        for arm in list(stats)[1:]:
            # Symmetric and bounded scaling by larger total. At a positive
            # saving this is the ordinary fraction of alternative cost.
            pairs[name+'/saving/'+arm]=[(b-a)/max(a,b) for a,b in zip(cpu['retain'],cpu[arm])]
            for n in order:
                v=str(n)
                pairs[name+'/'+arm+'/'+v]=[a-b for a,b in zip(curves['retain'][v],curves[arm][v])]
    return dict(cases=128,peak=max(x['peak'] for x in data),weights=data[0]['model'],tables=table,
                paired=inference(pairs))


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,separators=(',',':')))
