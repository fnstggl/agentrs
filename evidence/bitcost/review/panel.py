"""Reconstruct all committee exchange banks and reprice their public menus."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import meter as m,deployment as d,read_stages as batch
else:
    import meter as m,deployment as d,read_stages as batch

check=m.check


@lru_cache(None)
def menu(n):
    r=np.random.default_rng(544203+n)
    out=r.integers(576,size=(128,10)).tolist()
    for _ in range(128):
        pool=r.choice(36,5,replace=False)
        channels=r.choice(pool,10)
        out.append((channels*16+r.integers(16,size=10)).tolist())
    return out


def forecast(data,y):
    # Reproduce the order of centering for the binary64 commitment.
    observed=np.asarray(y)
    z=data-data.mean(1,keepdims=True)
    b=(z@(observed-observed.mean())+(1 if y[0]>=0 else -1))/(1+(z*z).sum(1))
    a=observed.mean()-b*data.mean(1)
    for i,counts in enumerate(data.tolist()):
        u,v,w=m.rational(counts,y)
        check(abs(a[i]-u/w)<1e-9 and abs(b[i]-v/w)<1e-9,'meter')
    return a,b


def decision(lib,x,y,kind,log):
    n=len(y)
    words=menu(n)
    check((n,kind,m.sha(words),256)==(log['n'],log['law'],log['menu'],log['count']),'menu')
    w=log['work']
    d.bill(w,n,20,1536,1)
    states,scores,work=batch.verify(lib,x,y,kind,w,True)
    chosen={}
    for j in sorted(range(20),key=lambda j:scores[j,3]):
        group=tuple(d.folded(states[j,3,:36].tolist()))
        chosen.setdefault(group,j)
    labels=np.array(list(chosen),np.uint8)
    indices=list(chosen.values())
    check(labels.tolist()==log['candidates'] and indices==log['entries']
          and len(chosen)==log['unique'],'bank')
    data=batch.table(lib,labels,x,kind).T
    check(np.array_equal(data,states[indices,3,36:36+n]),'prefix')
    losses=np.array([d.loss(v,y) for v in data.tolist()])
    check(np.max(abs(losses-log['loss']))<1e-8 and
          np.max(abs(losses-scores[indices,3]))<1e-7,'profile losses')
    a,b=forecast(data.copy().astype(float),y)
    raw=batch.table(lib,labels,words,kind)
    p=a[None,:]+raw*b[None,:]
    check(m.sha(np.ascontiguousarray(p.T).tobytes())==log['forecasts'],'forecast digest')
    gap=losses-losses.min()
    scale=max(4.,float(np.median(gap)))
    mass=np.exp(-gap/scale)
    mass/=mass.sum()
    usage=Counter(z>>4 for word in x for z in word)
    bonus=[.01*sum(1/(1+usage[z>>4]) for z in word) for word in words]
    # Compare weighted forecast differences under independent replica draws.
    value=np.zeros(256)
    for j in range(len(mass)):
        diff=p[:,j,None]-p[:,:j]
        value+=mass[j]*((diff*diff)@mass[:j])
    value+=bonus
    first,second=log['choose'],log['second']
    rank=sorted(range(256),key=lambda i:-value[i])
    check((first,second)==tuple(rank[:2]),'selection')
    check(max(abs(scale-log['temp']),abs(value[first]-log['score']),
            abs(value[first]-value[second]-log['gap']),max(abs(p[first]-log['prediction'])),
            max(abs(p[second]-log['alternative'])))<1e-8,'decision')
    return words[first],dict(**work,starts=20,forecasts=256*len(chosen),proposals_scored=256)


def read(root,lib):
    rows=m.archive(root,'tapes','committee')
    actions=Counter()
    fees=Counter()
    for row in rows:
        x,y=m.evidence(row,'committee')
        events=row['data']['events']
        work=row['data']['work']
        check(x[:4]==m.FOUR and len(events)==32 and events[:4]==[dict(initial=True)]*4,'commission')
        static=d.controls(x[:4],y[:4])
        loss=[min(static)]+[d.loss([m.bit_count(w,k,m.NORMAL) for w in x[:4]],y[:4])
                            for k in m.LAWS[3:]]
        kind=('constant','Delta','Trend')[int(np.argmin(loss))]
        check(kind==work['law'] and np.max(abs(np.array(loss)-work['selection']))<1e-8,'route')
        costs=Counter()
        for j in range(4,32):
            if kind=='constant':
                check(events[j]==dict(n=j,law=kind,fixed=True) and
                      x[j]==[(j-4)%16]*10,'constant')
            else:
                word,charge=decision(lib,x[:j],y[:j],kind,events[j])
                check(word==x[j],'actual purchase')
                costs.update(charge)
            actions.update([kind])
        check(dict(**costs,probes=32,law=kind,selection=work['selection'])==work,'counters')
        fees.update(costs)
    return dict(archive=m.sha(rows),actions=actions,total=fees)


if __name__=='__main__':
    lib=batch.open_library(sys.argv[1])
    folder=Path(sys.argv[2]) if len(sys.argv)>2 else Path('bitcost')
    print(m.canonical(read(folder,lib)).decode())
