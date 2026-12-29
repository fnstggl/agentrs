"""Allocate the gate budget deeper. Diagnose one contradictory measurement."""
from dataclasses import dataclass
import torch
from .motif import Motifs,E,A,evaluate,catalogue


def single_error(z,y,loss,a,b,ridge=.03):
    # Exact decrease in regularized loss when refitting without one row.
    # Eliminate the readout analytically. No test data or external labels.
    centered=z-z.mean(-1,True)
    leverage=1./len(y)+centered.square()/(centered.square().sum(-1,True)+ridge)
    gain=(a*z+b-y).square()/(1.-leverage).clamp_min(1e-6)
    return (loss-gain.amax(-1)).clamp_min(0.)


def cover():
    # Six large moves plus a disk with finer resolution near zero.
    i=torch.arange(42)
    t=i*.61803398875*(2*torch.pi)
    u=torch.stack([t.cos(),t.sin()],1)*(.41*(i+.5)/42)[:,None]
    return torch.cat([E.universal()[1:],u])


@dataclass(frozen=True)
class Repair:
    memory: Motifs
    robust: bool

    def prepare(self,bank,d):
        _,emit,bias=self.memory.prepare(bank,d)
        cat=catalogue(d,(5,))
        def screen(x,y):
            z=evaluate(bank,x,E.universal()[:1],cat)[0]
            loss,a,b=A.fit(z,y,.03)
            temp=max(.005,1.6*float(loss.min())/(len(y)-2))
            rank=loss-temp*bias
            k=256 if self.robust else 512
            ids=rank.topk(k,largest=False).indices
            if self.robust:
                # Allow one early gate mistake when deciding which programs
                # to repair. All survivors still have to explain every label.
                alt=single_error(z,y,loss,a,b)-temp*bias
                alt[ids]=torch.inf
                ids=torch.cat((ids,alt.topk(k,largest=False).indices))
            extra=A.fit(evaluate(bank,x,cover(),cat,ids),y,.03)[0]
            loss[ids]=torch.minimum(loss[ids],extra.amin(0))
            return loss,loss.numel()+extra.numel()
        return screen,emit,bias
