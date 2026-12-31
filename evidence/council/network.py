"""Learn to predict the effect of a challenge and the use of an appeal."""
import numpy as np
import torch
from torch import nn

WIDTH = 16
FLOOR = (3+8+15)/300


def counts(x,y,size=25,keep=None):
    """Six evidence channels per directed comparison. Never read the actual state."""
    x = np.asarray(x,dtype=np.int32)
    y = np.asarray(y,dtype=np.int32)
    b,n,k = x.shape
    if k!=9 or y.shape!=(b,n,8) or n<2 or x.min()<0 or x.max()>=size:
        raise ValueError('bad input')
    sign = (y[:,:2].sum((1,2))+1-2*y[:,1,0])>8
    observed = y^sign[:,None,None]
    capacity = np.full(b,n) if keep is None else np.asarray(keep)
    item,time = np.indices((b,n))
    valid = time<capacity[:,None]
    out = np.zeros((b,size,size,6),np.float32)
    leader = x[:,:,0].copy()
    for t in range(8):
        before = x[:,:,t]
        c = x[:,:,t+1]
        win = observed[:,:,t]
        differs = before!=leader
        # For each result use (0,1) if the two comparisons coincide,
        # else (2,3) for the estimated leader and (4,5) for its alternative.
        np.add.at(out,(item,c,leader,win+2*differs),valid)
        np.add.at(out,(item,c,before,win+4),differs&valid)
        leader = np.where(win,c,leader)
    return torch.from_numpy(out)


def tests(x,y):
    a,b = np.asarray(x),np.asarray(y)
    sign = (b[:,:2].sum((1,2))+1-2*b[:,1,0])>8
    z = b^sign[:,None,None]
    # A duel concerns challenger (second token) against initial holder.
    pair = a[:,16:30,:2][:,:,::-1].copy()
    return (torch.from_numpy(pair),torch.tensor(z[:,16:30,0],dtype=torch.float32),
            torch.tensor(z[:,30:32,3::2].mean((1,2)),dtype=torch.float32))


class Preference(nn.Module):
    def __init__(self,w=WIDTH):
        super().__init__()
        self.embed = nn.Linear(14,w)
        self.address = nn.Linear(w,2)
        self.cell = nn.GRUCell(3*w,w)
        self.duel = nn.Sequential(nn.Linear(3*w,w),nn.Tanh(),nn.Linear(w,1))
        self.route = nn.Sequential(nn.Linear(3*w,w),nn.Tanh(),nn.Linear(w,1))

    def forward(self,x,rounds=3):
        b,n = x.shape[:2]
        used = x.sum(-1)>0
        used = used|used.transpose(1,2)
        present = used.unsqueeze(-1)
        idle = x.new_zeros(b,n,n,1)
        idle[:,0] = 1
        v = torch.log1p(x)
        edge = torch.cat([v,v.transpose(1,2),idle,idle.transpose(1,2)],-1)
        local = torch.tanh(self.embed(edge))
        state = (local*present).sum(2)/(1+present.sum(2)).to(x.dtype).sqrt()
        weights = self.address(local)-5*(~present).to(x.dtype)
        left,right = weights.softmax(dim=2).unbind(-1)
        h = torch.zeros_like(state)
        for _ in range(rounds):
            msg = torch.cat([state,left@h,right@h],dim=-1)
            h = self.cell(msg.flatten(0,1),h.flatten(0,1)).reshape_as(state)
        src = h[:,:,None,:].expand(-1,-1,n,-1)
        score = self.duel(torch.cat([src,src.transpose(1,2),local],-1)).squeeze(-1)
        pooled = torch.cat([h[:,0],h[:,1:].mean(1),h[:,1:].amax(1)],-1)
        return score-score.transpose(1,2),self.route(pooled).squeeze(-1)


def prediction(logit):
    return FLOOR+(1-2*FLOOR)*logit.sigmoid()


def losses(model,x,pair,actual,clock):
    edge,policy = model(x)
    ids = torch.arange(len(x))[:,None]
    target = edge[ids,pair[:,:,0],pair[:,:,1]]
    return (nn.functional.binary_cross_entropy(prediction(target),actual),
            nn.functional.binary_cross_entropy(prediction(policy),clock))


def encode(net):
    return {key:value.numpy().tolist() for key,value in net.state_dict().items()}


def load(snapshot):
    net = Preference()
    net.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in snapshot.items()})
    net.eval()
    return net
