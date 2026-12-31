"""Shared recurrent inference over observations and prospective program edges."""
import numpy as np
import torch
from torch import nn
from .interface import PAIRS

WIDTH = 16
STEPS = 4


def public(x,y,pairs=PAIRS):
    """No true latch. Approximate the selective reference by earlier displayed events."""
    a = np.asarray(x,dtype=np.int32)
    y = np.asarray(y,dtype=np.int32)
    if not (a.shape==y.shape and a.ndim==3 and a.shape[-1]==8 and a.shape[1]>=2):
        raise ValueError('complete histories expected')
    sign = y[:,0].sum(-1)>y[:,1].sum(-1)
    bit = y[:,2:]^sign[:,None,None]
    frame = a[:,2:]
    adjacent = frame^np.pad(frame[:,:,:-1],((0,0),(0,0),(1,0)))
    posted = np.empty_like(adjacent)
    old = np.zeros(frame.shape[:2],dtype=np.int32)
    for t in range(8):
        posted[:,:,t] = frame[:,:,t]^old
        old = np.where(bit[:,:,t],frame[:,:,t],old)
    d = np.stack([adjacent,posted],1).reshape(len(x),2,-1,1)
    masks = np.asarray(pairs,dtype=np.int32)
    hit = (d&masks)==masks
    return (torch.from_numpy(hit.astype('float32')),
            torch.from_numpy(bit.reshape(len(x),-1).astype('float32')))


def target(x,y,pairs):
    """Only measured probe edges get credit. No injection of an untested edge."""
    place = {v:j for j,v in enumerate(pairs)}
    out = np.full((len(x),len(pairs)), -1, np.float32)
    policy = np.empty(len(x),np.float32)
    for i,(w,b) in enumerate(zip(x,y,strict=True)):
        flip = int(sum(b[0])>sum(b[1]))
        for row,label in zip(w[16:31],b[16:31],strict=True):
            for j in range(0,8,2):
                out[i,place[row[j]]] = ((label[j]^flip)+(label[j+1]^flip))/2
        policy[i] = sum(t^flip for t in b[31][1:])/7
    return torch.from_numpy(out),torch.from_numpy(policy)


class Propose(nn.Module):
    """Wire probabilities and a memory-write probability shared over binding slots."""
    def __init__(self,width=WIDTH):
        super().__init__()
        self.cell = nn.GRUCell(12,width)
        self.edge = nn.Linear(width,1)
        self.mode = nn.Sequential(nn.Linear(2*width,width),nn.Tanh(),nn.Linear(width,1))

    def forward(self,hit,y,steps=STEPS,keep=None):
        b,_,t,n = hit.shape
        edges = hit.reshape(2*b,t,n)
        on = y[:,None,:].expand(-1,2,-1).reshape(2*b,t)
        valid = torch.ones_like(on)
        if keep is not None:
            visible = torch.arange(t,device=y.device)[None,:] < 8*(keep[:,None]-2)
            valid = visible[:,None,:].expand(-1,2,-1).reshape(2*b,t).to(y.dtype)
            edges = edges*valid[:,:,None]
        inv = 1/(edges.sum(-1)+1)
        degree = edges.sum(1)
        norm = torch.sqrt(1+degree)
        h = hit.new_zeros(2*b*n,self.cell.hidden_size)
        logits = hit.new_full((2*b,n),-2.)
        for _ in range(steps):
            hazard = nn.functional.softplus(logits)
            silent = (-torch.bmm(edges,hazard.unsqueeze(-1)).squeeze(-1)).exp()
            residual = on+silent-1
            msg = torch.stack([on,1-on,inv*on,inv*(1-on),silent*on,
                               silent*(1-on),residual,inv*residual],dim=-1)
            local = torch.bmm(edges.transpose(1,2),msg)/norm[:,:,None]
            mismatch = (residual.square()*valid).sum(1)/valid.sum(1).clamp(min=1)
            context = torch.stack([torch.log1p(degree),logits,
                                   mismatch[:,None].expand_as(degree),
                                   logits.sigmoid().mean(1,keepdim=True).expand_as(degree)],dim=-1)
            features = torch.cat([local,context],-1).reshape(2*b*n,12)
            h = self.cell(features,h)
            logits = self.edge(h).reshape(2*b,n)-2
        mode = self.mode(h.reshape(b,2,n,-1).mean(2).flatten(1)).squeeze(1)
        return logits.reshape(b,2,n),mode


def losses(logits,mode,responses,clock):
    q = mode.sigmoid()
    a,b = logits.sigmoid().unbind(1)
    prob = .06+.88*(q[:,None]*a+(1-q[:,None])*b)
    mask = responses>=0
    edge_loss = nn.functional.binary_cross_entropy(prob[mask],responses[mask])
    policy_loss = nn.functional.binary_cross_entropy(.06+.88*q,clock)
    return edge_loss,policy_loss


def serialize(model):
    return {k:v.detach().numpy().tolist() for k,v in model.state_dict().items()}


def restore(snapshot):
    model = Propose()
    model.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in snapshot.items()})
    model.eval()
    return model
