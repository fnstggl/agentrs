"""Learn the range of affine readouts used in prior tasks. Reweight programs at export."""
from dataclasses import dataclass
import torch
from .motif import Motifs,features,catalogue,evaluate,E,A
from .weave import Quantiles


@dataclass(frozen=True)
class Calibration:
    center: torch.Tensor
    spread: torch.Tensor

    @classmethod
    def fit(cls,samples):
        # Samples are inferred from the earlier problems, without any
        # operation labels. Use one prediction per task to limit dependence.
        if len(samples)<2:
            raise ValueError('need independent calibration tasks')
        v=torch.stack(samples)
        if v.shape!=(len(samples),2) or not torch.isfinite(v).all():
            raise ValueError('invalid calibration')
        return cls(v.mean(0),v.std(0).clamp_min(.15))

    def condition(self,prob,a,b):
        z=torch.stack((a.flatten().abs().clamp_min(.001).log(),b.flatten()),1)
        distance=(((z-self.center)/self.spread)**2).sum(1)
        # Gaussian relative plausibility with an uninformative escape component.
        density=.01+.99*torch.exp(-distance/2)
        p=prob*density
        return p/p.sum()


@torch.no_grad()
def observe(bank,tasks):
    cat=catalogue(4,(4,))
    samples=[]
    counts=Motifs.empty().counts
    for x,y in tasks:
        z=evaluate(bank,x,E.universal(),cat)
        loss,a,b=A.fit(z,y,.03)
        temp=max(.005,1.6*float(loss.min())/(len(y)-2))
        w=(-loss.flatten()/temp).softmax(0)
        joint=w.view(7,4,40,24).sum((0,1,3))
        counts=counts+(joint@features(4)).view(2,4,4)
        samples.append(torch.stack((w@a.flatten().abs().clamp_min(.001).log(),w@b.flatten())))
    return Motifs(counts),samples


class CalibratedExport:
    """Use the same candidates, measured answers, quantile rule and fresh refits."""
    def __init__(self,calibration):
        self.calibration=calibration

    def __call__(self,offers,programs,ops,a,b,prob,pred,winner):
        weight=self.calibration.condition(prob,a,b)
        return Quantiles()(offers,programs,ops,a,b,weight,pred,winner)
