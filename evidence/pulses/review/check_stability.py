"""Arithmetic sensitivity of the early requests. Never changes deployed choices."""
from collections import Counter
from pathlib import Path
import sys
if __package__:
    from . import check_traces as t,check_star as s
else:
    import check_traces as t,check_star as s


def inspect(root):
    rows=t.archive(root,'tapes','star')
    raw=t.archive(root,'requests','star')
    changed=[]
    n=0
    for row,req in zip(rows,raw,strict=True):
        x,y=t.evidence(row,'star')
        for cap in (4,8):
            actual=req['schedules']['fresh']['records'][str(cap)]
            law,v,_=s.select(x[:cap],y[:cap],row['data']['work'])
            n+=1
            t.check(law==actual['kind'],'selector')
            if v!=actual['v']:
                affected=[i for i in range(16) if v[i]!=actual['v'][i]]
                seen={x&15 for w in x[:cap] for x in w}
                paid=lambda u:[t.energy(law,u,w) for w in x[:cap]]
                changed.append(dict(g=row['g'],k=row['k'],n=cap,v=v,affected=affected,
                          touched=sorted(set(affected)&seen),equal=paid(v)==paid(actual['v'])))
    return dict(archives=[t.sha(rows),t.sha(raw)],comparisons=n,differing=changed)


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('pulses')
    print(t.canonical(inspect(root)).decode())
