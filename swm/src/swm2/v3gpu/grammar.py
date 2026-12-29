"""Learn how internal instructions compose from unlabeled program identities.

Every observed task has numeric inputs and outputs. No tree, input assignment,
change parameter, label convention, or test score enters the sufficient statistics.
"""
from dataclasses import dataclass
from functools import lru_cache

import torch
from . import combine as C, assembly as A, edit_basis as E, conventions as CV


@lru_cache(None)
def edge_index(d, shapes):
    # Index = parent, child, sign of the child. Sign at the root can be
    # absorbed by an affine readout. For a leaf no operation is involved.
    D=C.specs(d,2,shapes,True)
    count=[]
    for bits in range(4):
        for tree,bindings in D:
            v=torch.zeros(8)
            def add(t):
                for q in t[1:]:
                    if isinstance(q,tuple):
                        v[t[0]*4+q[0]*2+((bits>>q[0])&1)]+=1
                        add(q)
            add(tree)
            count.append(v.expand(len(bindings),-1))
    return torch.cat(count).contiguous()


@dataclass(frozen=True)
class Grammar:
    counts: torch.Tensor

    @classmethod
    def empty(cls):
        return cls(torch.zeros(2,2,2))

    @torch.no_grad()
    def observe(self,bank,X,y):
        """Infer a soft count from a short composition in a smaller grammar.

        Integrate out input selection, both internal signs, readout and gate
        edits. Keep ambiguous explanations rather than labelling a winner.
        """
        if not (X.ndim==2 and X.shape[0]==len(y) and X.shape[1]>=3 and len(y)>=4):
            raise ValueError("invalid observation")
        search=C.Search(shapes=('left3',))
        edge=edge_index(X.shape[1],search.shapes)
        values=torch.cat([C.compile_all(ops,X,search)[1]
                          for ops in E.policy(bank,E.universal()).settings])
        loss=A.fit(values,y,.03)[0]
        temp=max(.005,1.6*float(loss.min())/(len(y)-2))
        weight=(-loss/temp).softmax(0).reshape(7,-1).sum(0)
        evidence=(weight@edge).view(2,2,2)
        return Grammar(self.counts+evidence),len(loss)

    def log_ratio(self,d,mode):
        # Shrink toward the uniform reference. Factor the orientation
        # separately since the same function can feed two different parents.
        e=edge_index(d,C.Search().shapes)
        t=self.counts.sum(2)+.5
        s=self.counts.sum(0)+.5
        a=(2*t/t.sum(1,keepdim=True)).log()
        b=(2*s/s.sum(1,keepdim=True)).log()
        if mode in ('sign','none'):
            a=torch.zeros_like(a)
        if mode in ('edge','none'):
            b=torch.zeros_like(b)
        if mode=='reversed':
            a=a.flip(1)
        elif mode not in ('both','sign','edge','none'):
            raise ValueError("unrecognized observation model")
        return e@(a[:,:,None]+b[None]).flatten()
