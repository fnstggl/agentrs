"""Remember how two adjacent internal edges tend to occur together."""
from dataclasses import dataclass
from functools import lru_cache
import torch
from .weave import catalogue,trees,evaluate,A,C,CV,E


def paths(tree):
    # The middle operation q receives r in slot v. The result of q in
    # turn enters p in slot u. Do this at every depth, including branches.
    if isinstance(tree,int):
        return
    for u,q in enumerate(tree[1:]):
        if not isinstance(q,int):
            for v,r in enumerate(q[1:]):
                if not isinstance(r,int):
                    yield q[0],tree[0]*2+u,r[0]*2+v
            yield from paths(q)


@lru_cache(None)
def features(d):
    out=[]
    for t in trees(tuple(range(d))):
        z=torch.zeros(2,4,4)
        for ix in paths(t):
            z[ix]+=1
        out.append(z.flatten())
    return torch.stack(out)


@dataclass(frozen=True)
class Motifs:
    counts: torch.Tensor
    mode: str='joint'

    @classmethod
    def empty(cls):
        return cls(torch.zeros(2,4,4))

    @torch.no_grad()
    def observe(self,bank,x,y):
        # Learn from 4-column problems. Include balanced trees even though
        # they cannot contribute a length-two path.
        assert x.shape==(len(y),4)
        cat=catalogue(4,(4,))
        z=evaluate(bank,x,E.universal(),cat)
        loss=A.fit(z,y,.03)[0]
        temp=max(.005,1.6*float(loss.min())/(len(y)-2))
        weight=(-loss.flatten()/temp).softmax(0).view(7,4,40,24).sum((0,1,3))
        return Motifs(self.counts+(weight@features(4)).view(2,4,4),self.mode),loss.numel()

    def weights(self):
        count=self.counts
        if self.mode=='independent':
            # Destroy only the association while preserving both marginals.
            count=count.sum(1,keepdim=True)*count.sum(2,keepdim=True)/count.sum((1,2),keepdim=True).clamp_min(1e-12)
        elif self.mode!='joint':
            raise ValueError('unknown conditioning')
        p=count+.1
        return p/p.sum(2,keepdim=True)

    def prepare(self,bank,d):
        assert d==5
        cat=catalogue(5,(5,))
        center=(bank[0],E.move(bank[1],E.universal()[:1]))
        bias=(features(5)@(self.weights()*4).log().flatten()).repeat_interleave(120).repeat(4)
        def emit(j):
            bits,i=divmod(j,len(cat[1]))
            return C.Program(cat[1][i],CV.signs(center,bits),.03)
        def screen(x,y):
            moves=E.universal()
            initial=A.fit(evaluate(bank,x,moves[:1],cat)[0],y,.03)[0]
            temp=max(.005,1.6*float(initial.min())/(len(y)-2))
            ids=(initial-temp*bias).topk(4096,largest=False).indices
            extra=A.fit(evaluate(bank,x,moves[1:],cat,ids),y,.03)[0]
            initial[ids]=torch.minimum(initial[ids],extra.amin(0))
            return initial,initial.numel()+extra.numel()
        return screen,emit,bias
