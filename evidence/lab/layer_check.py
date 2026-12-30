"""Offline exhaustive grading. Independent symbolic execution of the typed VM."""
from collections import defaultdict
from pathlib import Path
from functools import lru_cache
import json,sys
import numpy as np
from .graph import Program,check
from .worlds.layers import job,reference,setup
from .layer_rule import compile_rule,words

X=np.arange(4096)
DIGITS=(X[:,None]>>np.arange(12))&1


@lru_cache(maxsize=2048)
def vm(s):
    p=Program.load(s)
    state=[np.full(4096,v) for v in p.initial]
    for col in [*DIGITS.T,np.zeros(len(X),int)]:
        future=state.copy()
        values=[]
        for op,*args in p.ops:
            a=[values[q] for q in args] if op in ('compare','select') else []
            if op=='input': y=col
            elif op=='read': y=state[args[0]]
            elif op=='write':
                future[args[0]]=values[args[1]]
                y=None
            elif op=='affine': y=values[args[0]]*args[1]+args[2]
            elif op=='constant': y=args[0]
            elif op=='compare': y=a[0]==a[1]
            elif op=='select': y=np.where(*a)
            elif op=='gather': y=np.asarray(args[1])[values[args[0]]]
            else: raise ValueError(op)
            values.append(y)
        state=future
    return np.broadcast_to(values[p.out],(4096,)).copy()


def truth(h,j,kind):
    # Directly run the API on all combinations of affecting roles,
    # including both alternatives on the commissioning aliases.
    a,b,c=setup(h,j)[0]
    gate=next(i for i in range(6) if i not in (a,b,c) and
              reference(h,j,'both',1<<(c+6)|1<<(i+6)))
    touched=sum(1<<i for i in (a,b,c,a+6,b+6,c+6,gate+6))
    op=job(h,j,kind)
    table={i:op(int(i)) for i in X if i&touched==i}
    y=np.array([table[i&touched] for i in X])
    check(all(y[i]==reference(h,j,kind,int(i)) for i in X if i&touched==i))
    relevant=sum(1<<i for i in range(12) if (y!=y[X^(1<<i)]).any())
    return y,relevant


def grade(t,z,rows,y):
    def route(node,at):
        if isinstance(node,int):
            ids[at]=node
        else:
            b=DIGITS[at,node[0]]
            for v in (0,1):
                route(node[1+v],at[b==v])
    ids=np.zeros(len(y),int)
    route(t,X)
    votes=np.zeros(ids.max()+1,int)
    for x,b in rows:
        votes[ids[x]]+=2*b-1
    if 'extra' in z:
        for child,parent in enumerate(z['extra'],len(votes)-len(z['extra'])):
            if not votes[child] or not votes[parent]:
                votes[child]=votes[parent]=votes[child]+votes[parent]
    labels=(votes>0).astype(int)
    check(z['weights']==labels.tolist())
    p=compile_rule(t,z['weights'])
    check(len(p.dump())==z['bytes'])
    output=vm(p.dump())
    check(np.array_equal(output,labels[ids]))
    hits=int((output==y).sum())
    # Ceiling with oracle labels on the same representation.
    counts=np.bincount(ids,weights=2*y-1)
    return hits,int((len(y)+sum(abs(counts)))/2)


def checkfile(path):
    with open(path) as f:
        meta,*data,bill=map(json.loads,f)
    h=meta['h']
    check(len(data)==60)
    grouped=defaultdict(dict)
    for r in data:
        check(r['h']==h)
        grouped[r['j'],r['kind']][r['mode']]=r
    for j in range(4):
        for kind in ('keep','invert','config','command','both'):
            cell=grouped[j,kind]
            r=cell['live']
            if kind=='command':
                other=grouped[j,'config']['live']
                check(other['calls'][:8]==r['calls'][:8] and other['trace'][0]==r['trace'][0])
            y,mask=truth(h,j,kind)
            out=dict(h=h,j=j,kind=kind,mask=mask,selected=r['pick'],identified=mask==r['pick'])
            for mode in ('live','blind','cut'):
                a=cell[mode]
                rows=a['calls']
                check(rows[:8]==r['calls'][:8] and rows[16:]==r['calls'][16:])
                check(len(rows)==32 and all(y[x]==b for x,b in rows))
                check([e['test'] for e in a['trace']]==[x for x,b in rows[8:16]])
                if mode=='blind':
                    check(meta['script']==[x for x,b in rows[8:16]])
                check(a['read']['16']['arms']['live']['tree']==a['read']['32']['arms']['live']['tree'])
                for k in ('16','32'):
                    section=a['read'][k]
                    arms=section['arms']
                    check(arms['live']==arms['restore'])
                    if k=='16':
                        check(arms['live']==arms['restart'])
                    for name,z in arms.items():
                        if mode!='live' and name!='live':
                            continue
                        correct,ceiling=grade(z['tree'],z,rows[:int(k)],y)
                        label=name if mode=='live' else 'buy_'+mode
                        out[label+k]=correct/4096
                        if label=='live':
                            out['ceiling'+k]=ceiling/4096
                            out['coverage'+k]=mask in section['pool']
                            out['embedded'+k]=any(s&mask==mask for s in section['pool'])
            yield out


if __name__=='__main__':
    for path in sys.argv[1:]:
        for row in checkfile(path):
            print(json.dumps(row,separators=(',',':')),flush=True)
