"""Reconstruct public commitments, instrument outputs, acquisition rates and billing."""
import argparse
from pathlib import Path
import numpy as np
if __package__:
    from . import read_math as m
else:
    import read_math as m
check=m.check


def blind(g,policy):
    if policy=='plain':
        return m.OPEN+m.rng(558202+g-m.START).integers(28,size=(30,12)).tolist()
    if policy=='repeat':
        return m.OPEN+[[2*(j%13)+3]*12 for j in range(30)]
    check(policy=='cover','buyer')
    r=m.rng(130002)
    return m.OPEN+[(2*(r.permutation(13)[:12]+1)+r.integers(2,size=12)).tolist()
                   for _ in range(30)]


def verify(t):
    g,k,x,y=(t[w] for w in ('g','k','x','y'))
    check(x[:2]==m.OPEN and len(x)==32 and len(y)==32,'length')
    check(all(type(j) is int and len(row)==12 for rows in (x,y) for row in rows for j in row),
          'tokens')
    check(t['sha']==m.sig([x,y]) and t['ok']==m.eligible(t['cost']),'tape')
    check([t[w] for w in ('orders','moves','fields','keys','replies')]==
          [32,448,768,384,384],'tariff')
    spec,h=m.source(g,k)
    f,z=m.device(g,k,x,m.rng(g+100000).random((32,12)))
    check(f.tolist()==y and all(np.array_equal(z[i],np.array(m.scalar(spec,a,b))*h)
          for i,(a,b) in enumerate(zip(x,y))),'causal responses')
    return spec,h


def order(t,again,b):
    verify(t)
    x,y=t['x'],t['y']
    stamps=[m.sig([x[:i],y[:i],x[i]]) for i in range(32)]
    check(t['seals']==stamps and len(t['events'])==32,'pre-reply commitments')
    if b in ('plain','cover','repeat'):
        check(x==blind(t['g'],b) and t['events']==[dict(before=s) for s in stamps]
              and t['work']==dict(draws=32),'blind replay')
    attrs={w:t[w] for w in ('x','y','events','work')}
    check(again['trace']==m.sig(attrs) and again['sha']==t['sha']
          and again['additional_moves']==0,'replay record')
    m.eligible(again['cost'])


def run(root,buyers):
    report={}
    for b in buyers:
        orders=m.read(root,'buy-'+b)
        again=m.read(root,'check-'+b)
        for t,z in zip(orders,again,strict=True):
            order(t,z,b)
        for i in range(3,40,5):
            check(orders[i]['y'][:2]==orders[i+1]['y'][:2],'structural twins')
        report[b]=dict(cases=len(orders),seals=32*len(orders),rows=sum(o['orders'] for o in orders),
               tariff_per_tape={str(j):[14*j,24*j,12*j,12*j] for j in (16,32)},
               cpu_max=max(t['cost']['cpu'] for t in orders),
               kib_max=max(t['cost']['kib'] for t in orders),
               missed=sum(not t['ok'] for t in orders),
               provenance=m.sig([o['sha'] for o in orders]))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--buyers',nargs='+',default=m.BUYERS)
    args=p.parse_args()
    print(m.pack(run(args.root,args.buyers)).decode())
