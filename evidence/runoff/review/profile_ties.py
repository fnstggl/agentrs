"""Counterfactual arithmetic only, on the ten retained rivals per local lock."""
from fractions import Fraction as Q
from pathlib import Path
import sys

if __package__:
    from . import check_panel as p
else:
    import check_panel as p

f=p.f


def criterion(v,y):
    cross=sum(a*b for a,b in zip(v,y,strict=True))
    energy=sum(a*a for a in v)
    unconstrained=cross/max(1,energy)
    magnitude=max(Q(17,20),min(Q(23,20),abs(unconstrained)))
    gain=-magnitude if cross<0 else magnitude
    return energy*gain*gain-2*cross*gain


def run(root):
    tag,data=p.read(root)
    reordered=[]
    distinct=[]
    tied=0
    for i in range(120):
        first=data[f'{i:03}.buy']
        x,y=first['data']['x'],first['data']['y']
        for stage,lock in data[f'{i:03}.lock']['data'].items():
            n=int(stage)
            tape=list(map(Q,y[:n]))
            values=lock['models']
            exact=[]
            for arm in p.TAGS:
                counts=[f.trace(values[arm],w)[-1] for w in x[:n]]
                exact.append(criterion(counts,tape))
            optimum=min(exact)
            tied+=exact.count(optimum)>1
            best=p.TAGS[exact.index(optimum)]
            saved=lock['bill']['choice']
            f.check(exact[p.TAGS.index(saved)]==optimum,'worse mathematical loss')
            if saved!=best:
                record=[*first['ix'],n,saved,best]
                reordered.append(record)
                if values[best]!=values[saved]:
                    rows=data[f'{i:03}.grade']['data']['steps'][stage]
                    scores={a:[v['score'][0] for _,v in sorted(rows[a]['fits'].items())]
                            for a in (saved,best)}
                    distinct.append(dict(lock=record,acceptable=scores))
    return dict(archive=tag,locks=240,tied=tied,reordered=reordered,distinct=distinct)


if __name__=='__main__':
    print(f.canonical(run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('runoff'))).decode())
