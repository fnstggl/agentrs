"""Recompute the fixed report's turn and paid-resource sections."""
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
import sys

if __package__:
    from . import check_buyers as b
else:
    import check_buyers as b

c=b.c


def run(folder):
    prior=b.read(Path(__file__).with_name('check_buyers.json'))
    stated=b.read(b.BASE/'buyer_results.json')
    billing=defaultdict(Counter)
    totals=defaultdict(Counter)
    key_order={}
    refs=[]
    for i,(buyer,g,k) in enumerate(product(b.BUYERS,range(83100,83116),c.KINDS)):
        r=b.read(folder/f'{i:03}.paid')
        row=r['data']
        c.check(r['ix']==[g,k,buyer] and c.sha(row)==r['sha'],'record')
        refs.append(r['sha'])
        bill=billing[buyer+'/paid']
        bill.update(c.bill(row['x']))
        bill.update(cases=1,cpu=r['cpu'],wall=r['wall'])
        bill['peak']=max(bill['peak'],r['peak'])
        bill['maximum']=max(bill['maximum'],r['cpu'])
        total=totals[buyer+'/'+k]
        order=[]
        pairs=c.draw(g,k)[0][2] if k in c.KINDS[3:] else []
        edges=[frozenset(z) for z in pairs]
        for j,e in enumerate(row['events'],10):
            selected=e['index']
            order.append(selected)
            a=row['x'][j][:2]
            edge=frozenset(t//18 for t in a)
            total.update(choices=1,contacts=int(edge in edges),selected=e['values'][selected],
                         squared=(e['expected'][selected]-row['y'][j])**2)
        total.update(noncoverage=int(order!=list(range(6))),different_set=int(set(order)!=set(range(6))))
        if buyer=='delayed':
            key_order[g,k]=order
        else:
            ref=key_order[g,k]
            total.update(different_sequence=int(order!=ref),different_first=int(order[0]!=ref[0]))
    c.check(c.sha(refs)==prior['archive'],'prior check')
    c.check(c.canonical(totals)==c.canonical(stated['turns']),'turn statistics')
    paid={k:v for k,v in stated['bills'].items() if k.endswith('/paid')}
    c.check(c.canonical(billing)==c.canonical(paid),'paid resources')
    return dict(archive=c.sha(refs),paid_resources=c.sha(paid),turns=c.sha(totals),
                contacts={k:v['contacts'] for k,v in totals.items() if k.split('/')[1] in c.KINDS[3:]})


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('work/.cache/runoff/buyers')
    print(c.canonical(run(folder)).decode())
