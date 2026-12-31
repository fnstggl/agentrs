"""Separate actual solver calls from named releases with overlapping work."""
import argparse
from collections import Counter
import json
from pathlib import Path
if __package__:
    from .read_world import HERE,archive,require
else:
    from read_world import HERE,archive,require


def audit(root,buyers):
    parts={}
    def add(w,key,n):
        r=parts.setdefault(key,Counter())
        r['calls']+=1
        r['reported']+=w['ticks']
        if 'rates'in w:
            grouped=2*w['chains']*int(not w['stop'])
            r['proposals']+=w['rates'][0]
            r['excess']+=8*n*grouped
            r['terminal_recounts']+=grouped
        r['adjusted']=r['reported']-r['excess']
    for b in buyers:
        for r in archive(root,'base-'+b):
            for name,v in r['arms'].items():
                tag=name.removesuffix('-cold')
                n=32 if name.endswith('-cold')else 16
                if tag in ('pooled-medoid','minimum','whole-minimum'):continue
                require(tag in ('old','simple','consensus','library','random','whole','identity'))
                add(v['work'],tag,n)
    total=sum(parts.values(),Counter())
    for r in archive(root,'buy-active'):
        for w in r['work']:
            add(w,'active',w['step'])
    return dict(groups=parts,base_calls=total)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('buyers',nargs='+')
    a=p.parse_args()
    print(json.dumps(audit(a.root,a.buyers),sort_keys=True,indent=2))
