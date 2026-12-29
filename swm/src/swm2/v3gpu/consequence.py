"""Counterfactual teaching. Learn a rule from its effect on a new updater.

A history is a collection of observations with visible offers X and the
counterfactual one-purchase losses Y from completed practice. The target
is never exposed during the downstream acquisition episode.
"""
import torch
from . import mentor as M, selfteach as S


def rng(seed):
    return torch.Generator().manual_seed(seed)


def student(teacher, archive, seed, n=3):
    # Capture the full effect of teacher -> fresh updater -> question policy.
    # Reset on every invocation, including moments and the random projection.
    r=rng(seed)
    child=S.initial(r).to(teacher).requires_grad_()
    state=None
    for _ in range(n):
        i=int(torch.randint(len(archive),(1,),generator=r))
        w=M.fit(child,archive[:i]+archive[i+1:],r)
        g,=torch.autograd.grad(M.loss(w,archive[i]),child,create_graph=True)
        child,state=M.step(teacher,child,g,state,.023)
    return child


def objectives(parent, archive, seed):
    if len(archive)!=6:
        raise ValueError('use six independent training histories')
    order=torch.randperm(6,generator=rng(seed)).tolist()
    a,b,c,d,e,f=[archive[j] for j in order]
    child=student(parent,[a,b,c],seed+1)
    direct=M.fit(parent,[d,e],rng(seed+2))
    via=M.fit(child,[d,e],rng(seed+2))
    return M.loss(direct,f),M.loss(via,f)


def generation(previous,teacher,archive,seed,credit,steps=8):
    p=previous.detach().clone().requires_grad_()
    if credit not in ('direct','via'):
        raise ValueError(credit)
    state=None
    costs=[]
    for j in range(steps):
        losses=objectives(p,archive,seed+10*j)
        # Evaluate BOTH gradients even on controls. Only the named one
        # enters this update. The teacher is frozen for the generation.
        gd,gv=[torch.autograd.grad(v,p)[0] for v in losses]
        g=gv if credit=='via' else gd
        if not all(torch.isfinite(z).all() for z in (gd,gv)):
            raise ArithmeticError('nonfinite gradient')
        costs.append([*[float(v.detach()) for v in losses],
                      float(torch.cosine_similarity(gd,gv,0)),float(gd.norm()),float(gv.norm())])
        p,state=M.step(teacher.detach(),p.detach(),g,state,.023)
        p=p.detach().requires_grad_()
    return p.detach(),costs


def family(archive,seed):
    base=S.initial(rng(seed))
    root=M.train(base,base,archive,seed+1,32)
    results={'adam':base,'root':root}
    notes={}
    for name in ('self','direct','frozen','ordinary'):
        cur=root
        for j in range(1,4):
            teach={'self':cur,'direct':cur,'frozen':root,'ordinary':base}[name]
            cur,rec=generation(cur,teach,archive,seed+100*j,'direct' if name=='direct' else 'via')
            results[name+str(j)]=cur
            notes[name+str(j)]=rec
    assert torch.equal(results['self1'],results['frozen1'])
    return results,notes
