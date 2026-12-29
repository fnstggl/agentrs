"""Consolidate an operation by alternating structural inference and parameter updates."""
import torch

from . import branch as B, assembly as A


def consolidate(op,X,Y,anneal=True,steps=100):
    """Use the observed practice tasks, re-inferring all latent input assignments.
    Anneal from a broad transition to a nearly discrete boundary. Control:
    identical full-batch updates with the original gate width held fixed.
    """
    if not isinstance(op,B.Piece):
        return op
    w=op.weights.clone().requires_grad_()
    opt=torch.optim.Adam([w],lr=.012)
    for i in range(steps):
        p=i/max(1,steps-1)
        sharp=12*30**p if anneal else op.sharp
        opt.param_groups[0]['lr']=.012*(.02+(1-p)**2)
        loss=A.profile(B.Piece(w,sharp),X,Y,3)
        obj=loss.min(dim=2).values.mean()
        opt.zero_grad()
        obj.backward()
        opt.step()
    return B.Piece(w.detach(),sharp)
