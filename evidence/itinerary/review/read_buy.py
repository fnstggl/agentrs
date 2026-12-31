"""Reconstruct actual paid pages and one-step discrimination on the public panel."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
if __package__:
    from . import read_pages as p
else:
    import read_pages as p
check=p.check


def script(g,b):
    check(p.FIRST<=g<p.FIRST+8,'buy group')
    gen=p.rng([351119+p.BUYERS.index(b),g-p.FIRST])
    x=[[[j]+p.IDENTITY for _ in range(2)] for j in (0,1)]
    if b=='isolate':
        x.append([[0]+[2]*24,[0]+p.IDENTITY])
    while len(x)<32:
        pair=[]
        for i in range(2):
            if b=='isolate' and i==0:
                pair.append([0]+p.IDENTITY)
            else:
                a=0 if b=='isolate' else int(gen.integers(4))
                values=(gen.integers(4,size=24) if b=='plain' else
                        np.concatenate([gen.permutation(4) for _ in range(6)]))
                pair.append([a]+values.tolist())
        x.append(pair)
    return x


def verify(t,b):
    g,k=t['g'],t['k']
    x=script(g,b)
    spec,h=p.source(g,k)
    replies=(p.forecast(spec,x)+h)%4
    y=replies.tolist()
    check(p.pack([x,y])==p.pack([t['x'],t['y']]) and p.sig([x,y])==t['sha'],'trial mismatch')
    check(t['seals']==[p.sig([x[:i],y[:i],w]) for i,w in enumerate(x)],'commitment')
    check([t[key] for key in ('moves','resets','fields','replies','extra_moves')]==
          [53*32,32,50*32,2*32,0] and p.eligible(t['cost'])==t['ok'],'tariff')
    p.eligible(t['replay'])
    check(y[:2]==[[h,(h+1)%4],[(h+1)%4,(h+2)%4]],'openings')
    if b=='isolate':
        check(y[2]==([(h+2)%4]*2 if spec[0] else y[0]),'handoff')
    if b!='plain':
        idx=3 if b=='isolate' else 2
        check(np.all(replies[idx:,0]!=replies[idx:,1]),'bijection')
    return spec,h


def mutation(spec,x,y,h):
    """All one-letter alternatives plus handoff, with direct legal separation."""
    state,word=spec
    check(len(word)==18,'structural')
    pages=p.trials(x)
    def scores(other):
        eq=np.all((p.trajectory(other,pages)[:,-1].reshape(-1,2)+h)%4==y,axis=1)
        return int(eq[:16].all()),int(eq.all())
    out=Counter()
    a,b=scores([1-state,word])
    out.update(handoff16=a,handoff32=b)
    compatible=[0,0]
    for i,old in enumerate(word):
        for new in set(range(6))-{old}:
            alt=[state,word[:i]+[new]+word[i+1:]]
            a,b=scores(alt)
            compatible[0]+=a
            compatible[1]+=b
            if a:
                final=[0]+p.IDENTITY
                final[4*old+1:4*old+5]=[1,2,3,0]
                probe=[[[0]+p.IDENTITY,final]]
                check(np.all(p.forecast(spec,probe)!=p.forecast(alt,probe)),'single-letter separator')
    for n,c in zip((16,32),compatible):
        out['edits'+str(n)]+=c
        out['cases'+str(n)]+=int(bool(c))
    return out


def run(root):
    summary={}
    for b in p.BUYERS:
        rows=p.read(root,'buy-'+b)
        group={}
        triples=Counter()
        edits=Counter()
        for t in rows:
            spec,h=verify(t,b)
            g=t['g']
            check(group.setdefault(g,t['x'])==t['x'],'coupling')
            if t['k'] in p.RULES[-2:]:
                edits.update(mutation(spec,t['x'],np.array(t['y']),h))
            triples.update(orders=32,moves=t['moves'],replies=t['replies'],inputs=t['fields'],
                           reset=t['resets'],cases=1,misses=int(not t['ok']),
                           replay_misses=int(not p.eligible(t['replay'])))
        for i in range(0,40,5):
            check(len({p.sig(r['y'][:2]) for r in rows[i+2:i+5]})==1,'common openings')
        summary[b]=dict(trials=triples,single_edits=edits,
                max_cpu=max(t['cost']['cpu'] for t in rows),max_kib=max(t['cost']['kib'] for t in rows),
                sha=p.sig([t['sha'] for t in rows]))
    return summary


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--root',type=Path,default=p.ROOT)
    print(p.pack(run(arg.parse_args().root)).decode())
