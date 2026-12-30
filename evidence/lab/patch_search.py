"""Synthesize D03 sequences. Selection depends on public graph and paid rows alone."""
from hashlib import sha256
import json
import numpy as np

from .graph import check
from .patch_space import base_fit
from .patch_editor import Tasks,Programs,measure,expand,features,checked


def stack(pieces):
    return Programs(*[np.concatenate([getattr(b,field) for b in pieces])
                       for field in ('table','lamp','count','edited')])


def initial(base,memory):
    banks=[Programs.start(base)]
    histories=[[]]
    for edits in memory:
        after=checked(base,edits)
        g=banks[0].take([0])
        n=len(after['graph'])
        g.table[0,:n]=after['graph']
        g.lamp[0,:n]=after['labels']
        g.count[0]=n
        for op in edits:
            g.edited[0,op[1],op[2]]=True
        banks.append(g)
        histories.append(edits)
    return stack(banks),histories


def key(bank,i):
    return bank.table[i].tobytes()+bank.lamp[i].tobytes()


def signature(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def search(base,rows,net,mode='learned',width=8,memory=()):
    task=Tasks.pack(rows)
    defaults=base_fit(base,rows)
    record=dict(rows=signature(rows),previous=signature(memory),levels=[],tested=0,
            steps=sum(len(w) for w,_ in rows),rejected=0,duplicate=0,solved=0)
    if defaults is not None:
        record.update(compatible=True,best=0,selected=[],memory=[])
        return base['graph'],record
    bank,programs=initial(base,memory)
    current=measure(bank,task)
    cost=task.x.size
    record.update(compatible=False,steps=record['steps']+cost*len(programs))
    size=int((task.y>=0).sum())
    rng=np.random.default_rng(873281)
    # Full candidate table plus inherited lamp is the exact duplicate key.
    # Every request is allowed to choose the unedited graph or start again.
    def val(loss):
        return 1.-loss/size
    pool={key(bank,i):((int(current.loss[i]),-float(val(current.loss[i])),len(z)),z)
          for i,z in enumerate(programs)}
    for level in range(3):
        slate=expand(bank,task,current)
        n=len(slate.parent)
        if not n:
            break
        successor=measure(slate.bank,task)
        f=features(current,successor,slate,bank,task)
        if mode=='random':
            logits=rng.uniform(0,1,n)
        elif mode=='greedy':
            logits=val(successor.loss)
        else:
            logits=net.score(f,slate.parent)+val(current.loss[slate.parent])
        valid=np.ones(n,bool)
        if mode=='edges':
            valid&=~slate.copy
        valid&=slate.bank.edited.sum((1,2))<=3
        record['tested']+=n
        record['steps']+=n*cost
        record['solved']+=int(((successor.loss==0)&valid).sum())
        order=np.lexsort((np.arange(n),-logits,successor.loss>0))
        active=[]
        emitted=[]
        taken=[]
        seen=set()
        for j in order:
            if not valid[j]:
                continue
            ident=key(slate.bank,j)
            if ident in seen:
                record['duplicate']+=1
                continue
            seen.add(ident)
            token=slate.token(j)
            history=programs[slate.parent[j]]+[token]
            rank=(int(successor.loss[j]),-float(logits[j]),len(history))
            if ident not in pool or rank<pool[ident][0]:
                pool[ident]=(rank,history)
            emitted.append([int(j),int(slate.parent[j]),token,rank[0],-rank[1]])
            active.append(int(j))
            taken.append(history)
            if len(active)>=width:
                break
        record['levels'].append(dict(n=n,selected=emitted,
            logits=sha256(np.asarray(logits,dtype='<f8').tobytes()).hexdigest(),
            features=sha256(f.tobytes()).hexdigest()))
        record['rejected']+=n-len(active)
        if not active:
            break
        bank=slate.bank.take(active)
        programs=taken
        # Subset the already measured trajectories. Do not rerun proposals.
        current=type(successor)(*(getattr(successor,j)[active] for j in
                              ('states','errors','head','loss','visits','off_mode')))
    options=sorted(pool.values(),key=lambda e:e[0])
    best,edits=options[0]
    selected=checked(base,edits)
    retained=[z for rank,z in options if z][:width-1]
    record.update(selected=edits,memory=retained,best=best[0])
    return selected['graph'],record
