"""Unsigned discrete payload selection and matched soft or hard recipient fits."""
from time import process_time
import numpy as np
import torch
from lab.portable import describe
from lab.graph import check
from work.route import canonical,digest
from . import features,duo_inverse,project
from .equivariant import normalize,orbits,unmap
from .relay import recipient,bind
from .fit import restore,tensors,fingerprint
from .teach import load
from .adapt import from_rows
from .propose import old

SIZE=8192
SEEDS=dict(donor=519303,recipient=519304)


def networks(h):
    model=restore(h,10000)[0][0][0].eval()
    versions={}
    for n in (0,100,1000,10000):
        models=load(h,n)
        versions['learned' if n==10000 else f'n{n}']=models[0][0].eval()
        if n==10000:
            versions['rotated']=models[1][0].eval()
    return model,versions


def pool(rows,phase):
    orientation,y=features.signals(rows)
    # Recipient polarity may be reversed even on a changed rule. Normalize
    # that interface before applying the original changed-family model.
    data=[[a,b,int(v)] for (a,b,t),v in zip(rows,y)]
    graphs,m=duo_inverse.draw(data,size=SIZE,seed=SEEDS[phase])
    check(len(graphs)==SIZE)
    w=np.stack([features.weights(g) for g in graphs])
    base,x=features.matrix([r[:2] for r in rows])
    check(((base+w@x.T>=0)==y).all())
    return w,dict(m,orientation=orientation)


def select(scores,perm,classes):
    # Stable role order after canonicalization. A whole orbit is included
    # or left out. One signed timing interpretation per underlying pair.
    blocks=orbits(classes)
    best=sorted(blocks,key=lambda b:-scores[b].mean())
    used=set()
    entries=np.zeros(len(features.LINKS),np.int8)
    for block in best:
        ids=set(features.GROUP[block])
        if len(ids)!=len(block) or ids&used or len(used)+len(block)>6:
            continue
        used|=ids
        entries[block]=1
        if len(used)==6:
            break
    chosen=unmap(entries,perm)
    return canonical(sorted(t for t,m in zip(features.LINKS,chosen,strict=True) if m))


@torch.no_grad()
def transmit(rows,model,versions):
    t=process_time()
    y,perm,cls=normalize(rows)
    inputs=tensors(*from_rows(y))
    reports=model(*inputs)
    x=describe(inputs,reports)
    score={k:a(x)[0].numpy() for k,a in versions.items()}
    score['magnitude']=reports[-1][0][0].abs().numpy()
    frozen=digest(x.numpy().tobytes())
    elapsed=process_time()-t
    tick=process_time()
    w,m=pool(y,'donor')
    score['inclusion']=abs(w).mean(0)
    pooled=process_time()-tick
    wires={k:select(v,perm,cls) for k,v in score.items()}
    return wires,dict(rows=digest(canonical(rows)),forecast=frozen,
            ratings={k:digest(v.tobytes()) for k,v in score.items()},draw=m,
            revision=fingerprint(model.state_dict()),
            networks={k:fingerprint(a.state_dict()) for k,a in versions.items()},
            network_cpu=elapsed,draw_cpu=pooled,cpu=process_time()-t)


def marginal(w,ids):
    overlap=np.count_nonzero(w[:,ids],axis=1)
    mass=np.left_shift(1,overlap)
    average=(mass@w)/mass.sum()
    return project.quantize(average),dict(denominator=int(mass.sum()),
              frequency=np.bincount(overlap,minlength=7).tolist())


def receive(wires,rows,names):
    t=process_time()
    w,m=pool(rows,'recipient')
    elapsed=process_time()-t
    _,keep=old(rows)
    graphs={}
    stats={}
    # Fresh bindings and zeroed signs in every arm, paired draws and rows.
    for tag,raw in wires.items():
        tick=process_time()
        mapping=names[1:]+names[:1] if tag=='wrong' else names
        ids=bind(raw,mapping)
        graphs['hard_'+tag],r=recipient(rows,mapping,raw)
        soft,detail=marginal(w,ids)
        graphs['soft_'+tag]=[] if keep else soft
        stats[tag]=dict(**detail,hard=r,payload=digest(raw),cpu=process_time()-tick)
    for mode in ('soft_','hard_'):
        check(graphs[mode+'learned']==graphs[mode+'restore'])
        check(graphs[mode+'delete']==graphs[mode+'none'])
    return graphs,dict(fit=stats,recipient=m,draw_cpu=elapsed,cpu=process_time()-t,keep=keep)
