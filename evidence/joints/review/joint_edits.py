"""Verify that only the specified joint address path is changed."""
from functools import lru_cache
import json
if __package__:
    from . import joint_grades as grades
else:
    import joint_grades as grades
s,vm,proof,h,require=grades.s,grades.vm,grades.proof,grades.h,grades.require


@lru_cache(maxsize=512)
def mutate(program,edit):
    require(edit in ('intact','cut','sham','restore'),'edit')
    if edit in ('restore','intact'):
        return program
    graph=json.loads(program)
    nodes=graph['nodes']
    token,=[i for i,node in enumerate(nodes) if node==['input']]
    addresses=[i for i,node in enumerate(nodes)
               if node[:2]==['gather',token] and max(node[2])==3]
    left,=[i for i in addresses if len(nodes[i][2])==89]
    right,=[i for i in addresses if len(nodes[i][2])==90]
    a,b=nodes[left][2],nodes[right][2]
    require(a!=b[:-1] and a[:8]==b[:8] and b[-1]==0,'two addresses')
    if edit=='cut':
        b[:-1]=a
    else:
        b[:-1]=[3-i for i in b[:-1]]
        selectors=[node[2] for node in nodes if node[:2]==['gather',right]]
        require(len(selectors)==16 and len({tuple(q) for q in selectors})==16 and
                all(len(q)==4 for q in selectors),'second reads')
        for select in selectors:
            select.reverse()
    raw=s.canonical(graph).decode()
    require(raw!=program and len(raw)==len(program),'matched bytes')
    return raw


def effective(edit,masks):
    if edit=='cut':
        return [int(''.join(str((m>>j)&1) for j in [3,3,0,0]),2) for m in masks]
    return masks


def validate(raw,base,shift,masks,edit):
    require(type(shift) is bool and isinstance(masks,list),'schema')
    require(mutate(base,edit)==raw,'intervention bytes')
    proof.prove(base,shift,tuple(masks))
    proof.prove(raw,shift,tuple(masks),'intact' if edit=='restore' else edit)


def measurement(raw,model,edit,x,y,goals,truth,clean,records,eligible,stage):
    require(stage in ('16','32'),'stage')
    shift,masks=model['shift'],model['masks']
    validate(raw,model['raw'],shift,masks,edit)
    z,c=vm.evaluate(raw,tuple(map(tuple,x+goals)))
    require(z==s.feasible(x+goals,shift,effective(edit,masks)),'direct bits')
    values=[]
    for tag,n in ([('16',16),('frozen',32)] if stage=='16' else [('32',32)]):
        rec=records[tag]
        usable=eligible and h.eligible(rec['cost'])
        require(rec['within'] is usable and rec['prefix']==s.sha([x[:n],y[:n]]),'readout')
        err,d,q,g,l=grades.score(rec,z,y[:n],truth,s.sha(raw.encode()),usable)
        values.append(dict(q=q,long=g,short=l,error=err,delta=d,eligible=usable,
                           raw=rec['hash'],coeff=rec['head'],structure=int(z[32:]==clean)))
    return z,c,values
