"""Rebuild public orders, tariffs and deterministic nuisance coupling."""
from collections import Counter
from pathlib import Path
import argparse
import numpy as np
if __package__:
    from . import read_math as m
else:
    import read_math as m
check=m.check


def controls(g,name):
    words=m.OPEN.copy()
    r=m.rng(g-m.START+309115 if name=='plain' else 712460)
    if name=='plain':
        words.extend(r.integers(10,size=(30,12)).tolist())
    elif name=='count':
        words.extend([[i]*12 for i in range(2,10)])
        for _ in range(22):
            words.append(np.r_[r.permutation(10),r.integers(10,size=2)].tolist())
    elif name=='pairs':
        for _ in range(3):
            ring=r.permutation(10)
            words.extend(np.roll(ring,-j)[:4].repeat(3).tolist() for j in range(10))
    else:
        raise ValueError('schedule')
    return words


def verify(t):
    x,y=t['x'],t['y']
    check(x[:2]==m.OPEN and len(x)==len(y)==32 and all(
          len(a)==12 and all(type(q) is int and low<=q<=9 for q in a)
          for rows,low in ((x,0),(y,-9)) for a in rows),'format')
    spec,h=m.source(t['g'],t['k'])
    raw=m.simulate(spec,x)
    check((h*raw+m.noise(t['g'])).tolist()==y and m.sig([x,y])==t['sha'],'answers')
    checks=[m.sig([x[:j],y[:j],w]) for j,w in enumerate(x)]
    check(checks==t['seals'] and len(t['events'])==32,'before')
    check([t[v] for v in ('orders','keys','moves','replies')]==[32,384,448,384]
          and t['ok']==m.eligible(t['cost']),'price')
    if spec[1]:
        count=m.MATCH[spec[1]].sum(0)
        for w,z in zip(x,raw):
            if len(set(w))==1:
                check(np.array_equal(z,np.minimum(count[w[0]],np.arange(1,13))),'saturation')
    return spec,h


def replay(t,log,name,totals):
    spec,h=verify(t)
    data={k:t[k] for k in ('x','y','events','work')}
    check(t['sha']==log['sha'] and log['trace']==m.sig(data) and log['additional_moves']==0,'replay')
    m.eligible(log['cost'])
    if name!='active':
        check(data['x']==controls(t['g'],name) and data['work']==dict(draws=32)
              and data['events']==[dict(before=z) for z in t['seals']],'choices')
    totals.update(tapes=1,orders=32,keys=384,moves=448,replies=384,seals=32,
                  late=int(not t['ok']),buy_cpu=t['cost']['cpu'],replay_cpu=log['cost']['cpu'])
    return spec,h


def run(root,buyers):
    results={}
    for name in buyers:
        totals=Counter()
        first={}
        for t,log in zip(*(m.read(root,stage+'-'+name) for stage in ('buy','check')),strict=True):
            spec,h=replay(t,log,name,totals)
            if spec[1]:
                check(first.setdefault(t['g'],t['y'][:2])==t['y'][:2],'same opening')
        results[name]=totals
    return results


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--buyers',nargs='+',default=m.BUYERS)
    args=ap.parse_args()
    print(m.pack(run(args.root,args.buyers)).decode())
