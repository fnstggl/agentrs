"""Rebind anonymized incidence graphs using only fresh bench tests."""
import json
from itertools import permutations
from time import process_time
import sys
import resource
import numpy as np
from lab.bench import FEED,condition,query,select,evaluate
from lab.graph import check
from work.route import canonical,commit_once
from .screen import public_design
from .host import world,related,trial,outcomes,goals
from .study import code,deploy
from .practice import TMP,ROOT,GROUPS


def anonymize(program):
    # Sort equivalent column names within each job permutation. No IDs survive.
    if program[:5]==list(FEED):
        return None
    def signature(rows):
        return sorted(sum(((x>>j)&1)<<i for i,x in enumerate(rows)) for j in range(8))
    return [min(signature(order) for order in permutations(program[:5])),program[5]]


def binding(fragment,data):
    if fragment is None:
        return select(condition(data),public_design())[0],128*128*3
    # Sample relabelings at fixed cost and refit from the recipient's data.
    columns,consume=fragment
    base=np.array([[(col>>i)&1 for col in columns] for i in range(5)])
    rng=np.random.default_rng(82705)
    station=rng.random((4096,5)).argsort(axis=1)
    slot=rng.random((4096,8)).argsort(axis=1)
    masks=base[station]
    need=(masks*(1<<slot)[:,None,:]).sum(2)
    flip=data[0][1][0]
    errors=np.zeros(len(station),int)
    for (i,m,refill),y in data:
        ok=(m&need[:,i])==need[:,i]
        again=np.ones_like(ok) if refill else ok & (consume==0)
        errors+=(ok!=(y[0]^flip))
        errors+=(again!=(y[1]^flip))
    ids=np.flatnonzero(errors==errors.min())[:128]
    plants=np.column_stack((need[ids],np.full(len(ids),consume)))
    possible=evaluate(plants,public_design())
    j=np.square(possible-possible.mean(0)).sum(1).argmin()
    return plants[j].tolist(),len(data)*4096+len(ids)*128*3


def transfer(h,k,twin,graph,analog):
    law=related(h,k) if analog else world(h,k,True)
    words=goals(h,True)
    data=[]
    for step in range(8):
        a=([0,0,1] if step==0 else [0,255,0]) if step<2 else query(condition(data),step-2,'shared')
        data.append([a,outcomes(law,trial(*a))])
    frag=anonymize(graph)
    wrong=None if frag is None else [frag[0],1-frag[1]]
    fragments=dict(intact=frag,restore=frag,wrong=wrong,empty=None,misleading=anonymize(twin))
    trees={'deleted':[*map(int,FEED),0]}
    work={}
    for key,f in fragments.items():
        trees[key],work[key]=binding(f,data)
    a=deploy({key:code(v) for key,v in trees.items()},data,words,law)
    check(a['outputs']['intact']==a['outputs']['restore'])
    return dict(data=data,fragments=fragments,trees=trees,work=work,charge=112,**a)


def run(h):
    rows={r['kind']:r for r in map(json.loads,(ROOT/'rows.jsonl').read_text().splitlines()) if r['group']==h}
    records=[]
    for k,r in rows.items():
        t,c=process_time(),resource.getrusage(-1).ru_utime
        other=rows['return' if k=='spend' else 'spend']['trees']['live']
        g=r['trees']['live']
        arms={'independent':transfer(h,k,other,g,False)}
        if k in ('return','spend'):
            arms['related']=transfer(h,k,other,g,True)
        records.append(dict(group=h,kind=k,cpu=process_time()-t,child=resource.getrusage(-1).ru_utime-c,**arms))
    return records


if __name__=='__main__':
    for h in map(int,sys.argv[1:]):
        check(h in GROUPS)
        p=TMP/f'reuse{h}.jsonl'
        if not p.exists():
            commit_once(p,b''.join(canonical(r)+b'\n' for r in run(h)))
        print(h,flush=True)
