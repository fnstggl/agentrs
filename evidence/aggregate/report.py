"""Use every completed device for every declared arm at both budgets."""
import json,sys
from pathlib import Path
from collections import Counter
from work.route import digest,canonical
from lab.graph import check

BUYERS=('integrated','uniform','fixed','variance','paired')
TYPES=('store','select','plain','keep','invert')


def result(folder,buyer,label):
    cost=Counter()
    table=Counter()
    for i in range(16):
        stem=f'{i}-{label}-{buyer}.json'
        tape,c=json.loads((folder/'obs'/stem).read_bytes())
        record,paid=json.loads((folder/'pilot'/stem).read_bytes())
        check(record['paid']==digest(canonical(tape['rows'])))
        cost.update(acquire=c[0],fit16=paid['fit16'],fit32=paid['fit32'],judge=paid['judge'])
        for k,m in [('16','16'),('16','32'),('32','32')]:
            phase=k+'-'+m
            rec=record[k]
            hard=rec['cost']['hard']
            table[phase+'-physical']+=int(hard['fit'])
            for arm,body in rec['graphs'].items():
                s=body['score'][m]
                check(s['hits']<=256 and len(s['predictions'])==256)
                for metric in ('hits','absolute','measured'):
                    table[phase+'-'+arm+'-'+metric]+=s[metric]
            if k==m:
                for metric in ('hits','absolute'):
                    table[phase+'-unrestricted-'+metric]+=rec['unconstrained'][metric]
    return dict(scores=table,cpu={k:round(v,4) for k,v in cost.items()})


def run(folder,methods):
    return {f'{b}-{k}':result(folder,b,k) for b in methods for k in TYPES}


if __name__=='__main__':
    print(canonical(run(Path(sys.argv[1]),sys.argv[2:] or BUYERS)).decode())
