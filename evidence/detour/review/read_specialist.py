"""Independent 3+6 permutation inversion and capacity-aware backup reconstruction."""
from collections import defaultdict,Counter
from itertools import product
from functools import lru_cache
from pathlib import Path
import argparse
import numpy as np
if __package__:
    from . import read_detour as p,read_orders as o,read_choices as c,read_adaptive as a
else:
    import read_detour as p,read_orders as o,read_choices as c,read_adaptive as a
check=p.check
SLOTS=[tuple(o.PAIRS.index(tuple(sorted(q))) for q in p.PAIRS[5*k:5*k+5]) for k in range(6)]


@lru_cache(None)
def digits(width):
    return np.asarray(list(product(range(6),repeat=width)),np.uint8)


def primaries(x,y):
    # Match complete suffix images at roots 0,1 by a different split.
    columns=x[3:11,1,1:].reshape(8,6,4).astype('u1')
    check(np.all(columns!=np.arange(4)) and np.all(np.sort(columns,axis=2)==np.arange(4)),
          'derangement')
    pages=np.arange(8)[None,:,None]
    def evaluate(words,table,initial):
        u=initial
        for column in words.T:
            u=table[pages,column[:,None,None],u]
        return u.reshape(len(words),16)
    left=evaluate(digits(3),columns,np.arange(2))
    right=evaluate(digits(6)[:,::-1],columns.argsort(axis=2).astype('u1'),y[3:11])
    index=defaultdict(list)
    for w,row in zip(digits(3),left):
        index[row.tobytes()].append(w.tolist())
    return sorted(prefix+digits(6)[i].tolist() for i,row in enumerate(right)
                  for prefix in index.get(row.tobytes(),()))


def histograms(z):
    residue=o.residues(z[11:19].tolist())
    rows=[([],0)] if residue is not None else []
    for pos in range(15):
        rows=[(h+[value],s+value) for h,s in rows for value in range(10-s)
              if all(value%(4 if j%2 else 3)==residue[j] for j in range(pos,len(residue),15))]
    result=[h for h,s in rows if s==9]
    check(o.feasible(residue)==len(result),'residue DP')
    return result


def legal(prim,hist):
    # Pack a 15-dimensional monomial in base 16. Multiply by the five
    # eligible edges at each position and remove terms exceeding capacity.
    solutions=[]
    nodes=0
    for h in hist:
        start=sum(v<<(4*i) for i,v in enumerate(h))
        for primary in prim:
            table={start:[()]}
            for first in primary:
                updated=defaultdict(list)
                for state,items in table.items():
                    nodes+=len(items)
                    for second,slot in enumerate(SLOTS[first]):
                        if (state>>(slot*4))&15:
                            after=state-(1<<(slot*4))
                            updated[after].extend(word+(5*first+second,) for word in items)
                table=updated
            check(not table or list(table)==[0],'degree')
            solutions.extend(table.get(0,()))
    nodes+=len(solutions)
    return sorted(solutions),nodes


def audit(lib,t,old,f,s):
    observed,off=o.audit(t,'isolate')
    check(t['sha']==f['sha']==old['sha'],'tape')
    x=np.array(t['x'])
    y=np.array(t['y'])
    shift=int(y[0,0])
    z=(y-shift)%4
    check(shift==off,'opening')
    direct=z[2].tolist()==[0,1]
    if not direct:
        primary=primaries(x,z)
    for n,suffix in ((16,''),(32,'-cold')):
        item=f['arms']['specialist'+suffix]
        old_spec=old['arms'][('one' if direct else 'climb')+suffix]
        s.update(offers=1)
        if direct:
            check(item['work']==old_spec['work'] and item['spec']==old_spec['spec'],'direct')
            s.update(direct=1)
            continue
        hist=histograms(z[:n])
        pool,nodes=legal(primary,hist)
        bank=[]
        if pool:
            candidates=[(0,*word) for word in pool]
            counts=c.score(lib,x[:n],y[:n],candidates)
            bank=[[0,list(w)] for w,q in zip(pool,counts) if q[shift]==2*n]
        predicted=dict(offset=shift,primaries=primary,histograms=len(hist),nodes=nodes,
                       left=6**4,right=6**5,tested=len(pool),count=len(bank),
                       support=p.sig(bank),offered=bank[:256])
        if bank:
            chosen,choice=a.choose(bank[:256])
            predicted.update(selected=chosen,choice=choice)
            answer=bank[chosen]
            if t['k']=='Stay':
                check(observed in bank,'true Stay absent')
                s['support_'+str(n)].append(len(bank))
                s['truth_offered_'+str(n)]+=int(observed in bank[:256])
        else:
            predicted.update(fallback=old_spec['work'])
            answer=old_spec['spec']
            s.update(fallback=1)
        check(item['spec']==answer and p.pack(item['work'])==p.pack(predicted),'conditional choice')
        s.update(checked=len(pool),nodes=nodes,primaries=len(primary),retained=len(bank),
                 truncated=int(len(bank)>256))


def run(root,lib):
    c=Counter()
    c['support_16']=[]
    c['support_32']=[]
    rows=[p.read(root,w+'-isolate') for w in ('buy','base','conditional')]
    for t,b,f in zip(*rows,strict=True):
        try:
            audit(lib,t,b,f,c)
        except Exception as e:
            raise ValueError((t['g'],t['k'])) from e
    return c


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('lib',type=Path)
    ap.add_argument('--root',type=Path,default=p.ROOT)
    args=ap.parse_args()
    print(p.pack(run(args.root,c.native(args.lib))).decode())
