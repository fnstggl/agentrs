"""Rebuild coupling, acquisition, replies and the two-page counting diagnostic."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
if __package__:
    from . import read_detour as p
else:
    import read_detour as p
check=p.check
PAIRS=list(combinations(range(6),2))


def schedule(g,name):
    check(name in p.BLIND and p.FIRST<=g<p.FIRST+8,'buyer')
    r=p.rng([351119+p.BLIND.index(name),g-p.FIRST])
    words=[[[a]+p.IDENTITY for _ in range(2)] for a in (0,1)]
    if name!='isolate':
        def page():
            j=int(r.integers(4))
            fields=(r.integers(4,size=24) if name=='plain' else
                    np.hstack([r.permutation(4) for _ in range(6)]))
            return [j]+fields.tolist()
        return words+[[page(),page()] for _ in range(30)],0
    rejects=0
    words.append([[0]+[2]*24,[0]+p.IDENTITY])
    for _ in range(8):
        good=[]
        while len(good)<24:
            b=r.permutation(4)
            if any(c==i for i,c in enumerate(b)):
                rejects+=1
                continue
            good+=b.tolist()
        words.append([[0]+p.IDENTITY,[0]+good])
    counts=[]
    for j,pair in enumerate(PAIRS+[PAIRS[0]]):
        move=(1,2,3,0) if j%2 else (2,1,3,0)
        counts.append([0]+[a for c in range(6) for a in (range(4) if c in pair else move)])
    words+=list(map(list,zip(counts[::2],counts[1::2])))
    for _ in range(13):
        row=[]
        for k in range(2):
            page=[0]
            for f in range(6):
                col=r.permutation(4).tolist()
                page+=p.IDENTITY[:4] if r.integers(2) else col
            row.append(page)
        words.append(row)
    return words,rejects


def residues(y):
    out=[]
    for u,v in y:
        step=(v-1)%4
        start=(u-step)%4
        if start==1:
            return None
        order=[0,2,3].index(start)
        out.extend([(9-order)%3,(9-step)%4])
    return out


def feasible(rows):
    """Count possible unordered histograms using just the ordered residues."""
    if rows is None:
        return 0
    ways=[1]+[0]*9
    for i in range(15):
        sizes=[j for j in range(10) if all(j%(4 if h%2 else 3)==rows[h]
                       for h in range(i,len(rows),15))]
        ways=[sum(ways[j-k] for k in sizes if k<=j) for j in range(10)]
    return ways[9]


def audit(t,b,stats=None):
    x,y=t['x'],t['y']
    g,k=t['g'],t['k']
    spec,offset=p.source(g,k)
    check(p.pack(x[:2])==p.pack([[[i]+p.IDENTITY]*2 for i in (0,1)]) and
          len(x)==len(y)==32 and all(type(u) is int for pair in x for page in pair for u in page),
          'input shape')
    expected=(p.predict(spec,x)+offset)%4
    check(p.pack(expected.tolist())==p.pack(y) and p.sig([x,y])==t['sha'],'paid data')
    check(t['seals']==[p.sig([x[:i],y[:i],w]) for i,w in enumerate(x)],'pre-answer seals')
    check([t[a] for a in ('moves','fields','replies','resets')]==[1696,1600,64,32] and
          t['ok']==p.eligible(t['cost']),'acquisition fees')
    if b in p.BLIND:
        legal,discards=schedule(g,b)
        check(x==legal and t['extra_moves']==0,'buyer path')
        p.eligible(t['replay'])
    else:
        check(b=='rival','buyer')
        discards=0
    check(y[:2]==[[offset,(offset+1)%4],[(offset+1)%4,(offset+2)%4]],'initial code')
    if stats is not None:
        stats.update(cases=1,moves=1696,resets=32,fields=1600,replies=64,
                     discarded_permutations=discards,orders=32,misses=int(not t['ok']))
        stats['max_cpu']=max(stats['max_cpu'],t['cost']['cpu'])
        stats['max_kib']=max(stats['max_kib'],t['cost']['kib'])
        if 'replay' in t:
            stats['replay_misses']+=int(not p.eligible(t['replay']))
    return spec,offset


def isolate(t,spec,off,report):
    replies=(np.array(t['y'])-off)%4
    check(replies[2].tolist()==([2,2] if len(spec[1])==9 else [0,1]),'handoff')
    if len(spec[1])!=9:
        return
    short=t['k']
    primary=[u//5 for u in spec[1]]
    page=np.array(t['x'][3:11])[:,1,1:].reshape(8,6,4)
    state=np.tile((0,1),(8,1))
    for field in primary:
        state=page[np.arange(8)[:,None],field,state]
    report[short+'_primary_exact']+=int(np.array_equal(state,replies[3:11]))
    if short=='Stay':
        check(np.array_equal(state,replies[3:11]),'derangement')
    mult=Counter(tuple(sorted(p.PAIRS[i])) for i in spec[1])
    full=residues(replies[11:19].tolist())
    wanted=[mult[pair]%(4 if j%2 else 3) for j,pair in enumerate(PAIRS+[PAIRS[0]])]
    if short=='Stay':
        check(full==wanted,'cycle measurement')
    report[short+'_residue_correct']+=int(full==wanted)
    for n in (16,32):
        ways=feasible(residues(replies[11:min(n,19)].tolist()))
        report.setdefault(short+'_histograms_'+str(n),[]).append(ways)


def run(root,buyers):
    summary={}
    for b in buyers:
        stats=Counter()
        by_group={}
        rows=p.read(root,'buy-'+b)
        for t in rows:
            spec,off=audit(t,b,stats)
            if b in p.BLIND:
                check(by_group.setdefault(t['g'],t['x'])==t['x'],'common input')
            if b=='isolate':
                isolate(t,spec,off,stats)
        for i in range(0,len(rows),5):
            check(len({p.sig(z['y'][:2]) for z in rows[i+2:i+5]})==1,'shared change')
        summary[b]=dict(stats=stats,history=p.sig([t['sha'] for t in rows]))
    return summary


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--root',type=Path,default=p.ROOT)
    arg.add_argument('--buyers',nargs='+',default=p.BLIND)
    args=arg.parse_args()
    print(p.pack(run(args.root,args.buyers)).decode())
