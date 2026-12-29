"""Bounded collections of executable hypotheses with independently refit heads."""
from dataclasses import dataclass
import torch
from . import conventions as CV, combine as C


@dataclass(frozen=True)
class Council:
    programs: tuple

    def deploy(self,host,x):
        # No cached predictions or fitted affine weights are in this object.
        return torch.stack([C.deploy(p,host,x) for p in self.programs]).mean(0)


def compress(values,prob,n):
    """Greedily approximate the mean prediction with n equally weighted atoms."""
    target=prob@values
    norm=values.square().sum(1)
    residual=torch.zeros_like(target)
    ids=[]
    for _ in range(n):
        residual=residual+target
        j=int((norm-2*(values@residual)).argmin())
        ids.append(j)
        residual=residual-values[j]
    return ids


class Export:
    def __init__(self,count=8):
        if count<1:
            raise ValueError("empty council")
        self.count=count
        self.history=[]

    def __call__(self,offers,programs,ops,a,b,prob,pred,winner):
        from .refine import render
        n=self.count
        # These probes require neither a simulator nor a new target response.
        r=torch.Generator().manual_seed(753+len(self.history))
        probe=torch.stack([v[torch.randperm(len(v),generator=r)] for v in offers.T],1)
        values=a*render(programs,probe,ops)+b
        ids={
            'anchor':compress(values,prob,n),
            'offered':compress(pred,prob,n),
            'quantile':torch.searchsorted(prob.cumsum(0),(torch.arange(n)+.5)/n).clamp(max=len(prob)-1).tolist(),
            'top':prob.topk(n).indices.tolist(),
            'single':[winner],
        }
        def program(idx):
            i,q=divmod(idx,len(ops.weights))
            base=programs[i]
            op=CV.Oriented(ops.take(q),base.ops[1].sign)
            return C.Program(base.tree,(base.ops[0],op),base.ridge)
        group={k:Council(tuple(program(j) for j in js)) for k,js in ids.items()}
        self.history.append((group,ids))
        return group['anchor']
