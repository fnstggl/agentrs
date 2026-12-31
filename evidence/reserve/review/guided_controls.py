"""Isolate prediction equality and zero-affinity cases using locked receipts."""
from collections import Counter
from pathlib import Path

if __package__:
    from . import guided_read as g
else:
    import guided_read as g


def controls(root):
    out=Counter()
    for buyer in g.BUYERS:
        for mode in g.MODES:
            tag=mode+'-'+buyer
            grades=g.r.read(root,'go-'+tag)
            for row in grades.values():
                for name,z in row['arms'].items():
                    if name.endswith('-cold'):
                        continue
                    out.update(frozen=1,head_changes=int(z['16']['head']!=z['32']['head']),
                               prediction_changes=int(z['16']['prediction']!=z['32']['prediction']))
            if mode not in ('real','flat'):
                continue
            for key,row in g.r.read(root,tag).items():
                if key[1]!='Route':
                    continue
                for n,w in row['log'].items():
                    models,_=g.bank.programs(w['bank'])
                    g.check(all(m[0]=='single' for m in models) and w['alt']==0,'Route affinity tie')
                    out.update(route=1,route_entries=len(models),
                               route_distinct_choice=int(w['main']!=w['alt']))
    return out


if __name__=='__main__':
    print(g.r.canonical(controls(Path('reserve'))).decode())
