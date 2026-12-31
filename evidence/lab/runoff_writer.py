"""Learn directed component scores from metered public evidence only."""
import numpy as np
import torch
from torch import nn
from .graph import check


def endpoints(words):
    """Recognize the public experimental design, including different inlet orderings."""
    check(10<=len(words)<=32 and words[:2]==[[4],[22]])
    ix = []
    for w in words[2:]:
        check(len(w)==6 and all(type(t) is int and 0<=t<144 and t%18==17 for t in w)
              and w==w[:2]*3)
        ix.append([t//18 for t in w[:2]])
    check(sorted(ix[:8])==[[i,i] for i in range(8)] and all(a!=b for a,b in ix[8:]))
    return torch.tensor(ix)


def unpack(y,ix,mask):
    B = y.shape[0]
    i,j = ix.T
    check(y.ndim==2 and y.shape==mask.shape and len(i)+2==y.shape[1] and mask[:,:10].all())
    v = torch.where(mask[:,2:],y[:,2:],0.)
    solo = v[:,:8][:,i[:8].argsort()]
    sign = torch.where(solo.sum(1)<0,-1.,1.)
    anchor = (sign[:,None]*solo).topk(4,dim=1).values.mean(1).div(39.).clamp(.85,1.15)*sign
    a = solo/anchor[:,None]
    indexes = (8*i[8:]+j[8:]).expand(B,-1)
    zeros = y.new_zeros(B,64)
    count = zeros.scatter_add(1,indexes,mask[:,10:].float()).view(B,8,8)
    paid = zeros.scatter_add(1,indexes,v[:,8:]).view(B,8,8)/count.clamp(min=1)
    pair = paid/anchor[:,None,None]
    # The first and second endpoints are physically distinct. A common linear
    # contrast gives the net effect of replacing two solo probes by a joint one.
    left,right = a[:,:,None],a[:,None,:]
    delta = (pair-left-right+46.)/5.
    visible = (count>0).float()
    return torch.stack(torch.broadcast_tensors(
        (left-35.)/6.,(right-35.)/6.,(left-right)/10.,anchor.abs()[:,None,None]-1,
        torch.eye(8),count,count.mT,(pair-27.)*visible/8.,(pair.mT-27.)*visible.mT/8.,
        delta*visible,delta.mT*visible.mT),dim=-1),anchor


class Writer(nn.Module):
    """Shared message passing. No site or host embeddings and no target IDs."""
    def __init__(self,width=48,steps=2):
        super().__init__()
        self.steps = steps
        self.start = nn.Sequential(nn.Linear(11,width),nn.SiLU(),nn.Linear(width,width))
        self.cell = nn.GRUCell(6*width,width)
        self.norm = nn.LayerNorm(width)
        self.bind = nn.Linear(width,1)
        self.storage = nn.Linear(width,50)
        self.single = nn.Linear(width,5)
        self.context = nn.Linear(width,2)

    def forward(self,y,ix,mask):
        x,g = unpack(y,ix,mask)
        e = self.start(x)
        b,n,_,d = e.shape
        for _ in range(self.steps):
            h = self.norm(e)
            avg,high = h.mean(2),h.amax(2)
            z = torch.cat(torch.broadcast_tensors(
                h,h.transpose(1,2),avg[:,:,None,:],avg[:,None,:,:],
                high[:,:,None,:],high[:,None,:,:]),-1)
            e = self.cell(z.reshape(-1,d*6),e.reshape(-1,d)).view_as(e)
        h = self.norm(e)
        lag,calibration = self.context(h.mean((1,2))).unbind(1)
        gain = g.sign()*(g.abs()+.095*calibration.tanh()).clamp(.85,1.15)
        score = self.bind(h).squeeze(-1)
        # Symmetric matrix scaling conserves the available site mass for
        # each directed pair and for the unconnected alternative.
        log_weight = score.clamp(-12,12)
        diag = torch.eye(n,dtype=torch.bool)
        mass = torch.where(diag,log_weight,torch.logaddexp(log_weight,log_weight.mT))
        for _ in range(12):
            shrink = .5*mass.logsumexp(2)
            mass = mass-shrink[:,:,None]-shrink[:,None,:]
        weight = torch.where(diag,mass,mass+torch.nn.functional.logsigmoid(score-score.mT))
        cap = self.storage(h).reshape(b,n,n,2,25)
        solo = self.single(h.diagonal(dim1=1,dim2=2).transpose(1,2))
        return weight,cap,solo,lag,gain


def single(words):
    """Terminal contributions of one unconnected site at each admissible limit."""
    table = np.zeros((8,5,len(words)),np.float32)
    for i in range(8):
        for a in range(2,7):
            for j,w in enumerate(words):
                z = total = 0
                for t in w:
                    z = max(0,z-(t&1))+((t%18)//2 if t//18==i else 0)
                    total += max(0,z-a)
                    z = min(z,a)
                table[i,a-2,j] = total
    return table.reshape(40,-1)


def forecast(result,tables):
    weight,cap,solo,lag,gain = result
    p = weight.exp()
    free = p.diagonal(dim1=1,dim2=2)[:,:,None]*solo.softmax(2)
    link = p.masked_fill(torch.eye(8,dtype=torch.bool),0.)
    timing = torch.stack((-lag/2,lag/2),-1).softmax(1)
    law = cap.softmax(-1)*timing[:,None,None,:,None]*link[...,None,None]
    combined = torch.cat([law.permute(0,3,1,2,4).flatten(1),free.flatten(1)],1)
    return (combined@tables)*gain[:,None]
