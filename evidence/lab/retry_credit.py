"""Score legal conjunctions by iterative messages from the purchased terminal residuals."""
from itertools import combinations,product
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .graph import check

CLAUSES = tuple(sorted((i,b,j,d) for i,j in combinations(range(8),2) for b,d in product(range(2),repeat=2)))
AXES = (4,3,2,7,1,6,0,5)
BITS = np.arange(256)[:,None] >> np.array(AXES) & 1
FIRES = np.stack([(BITS[:,i]==b)&(BITS[:,j]==d) for i,b,j,d in CLAUSES],axis=1).astype('<f4')
ALL = 256+32*256


def design(codes):
    check(codes.ndim==2 and codes.dtype==torch.long)
    check(bool(((codes>=0)&(codes<ALL)).all()))
    fork = codes>=256
    x = torch.where(fork,(codes-256)>>5,codes)
    z = (x&224)|(codes&31)
    y = ((z&7)<<5)|(z&24)|(z>>5)
    return x,z,y,fork.float()


def scores_for(logits,mode,count):
    one = logits.transpose(1,2).softmax(-1)@torch.from_numpy(FIRES.T)
    return 1.-(1.-one).pow(count),mode.sigmoid()


def project(state,terms):
    (a,d),mode = state[0].unbind(1),state[1]
    x,z,y,fork = terms
    ax,az,ay = [a.gather(1,c) for c in (x,z,y)]
    dx,dz = [d.gather(1,c) for c in (x,z)]
    early = ax*(1-ay)*(x!=y)
    enter = (1-ax)*dx*az*(x!=z)
    change = enter*(1-dz)
    estimate = early+enter-mode*change
    pred = torch.where(fork.bool(),estimate,ax)
    return pred,fork*change,(ax,az,ay,dx,dz)


class RetryNet(nn.Module):
    def __init__(self,policy):
        super().__init__()
        check(policy in ('live','shuffled','blind','single','answer'))
        self.policy = policy
        self.msg = nn.Sequential(nn.Linear(12,24),nn.SiLU(),nn.Linear(24,24))
        self.update = nn.Sequential(nn.Linear(10,24),nn.SiLU(),nn.Linear(24,2))
        self.law = nn.Sequential(nn.Linear(12,16),nn.SiLU(),nn.Linear(16,1))

    def forward(self,codes,answers,count):
        t = design(codes)
        fired = torch.from_numpy(FIRES)
        active = torch.cat([fired[i] for i in t[:3]],dim=1)-.25
        b,n = codes.shape
        if self.policy=='blind':
            answers = answers*0.+.5
        logit,mode = answers.new_zeros(b,112,2),answers.new_zeros(b,1)
        for _ in range(1 if self.policy=='single' else 4):
            forecast,change,effects = project(scores_for(logit,mode,count),t)
            delta = answers-forecast
            modes = mode.sigmoid().expand_as(delta)
            inp = torch.stack([t[3],answers,*effects,forecast,change,delta,modes,t[3]*delta],-1)
            mail = self.msg(inp).reshape(b,n,3,8).transpose(1,2).reshape(b,n*3,8)
            totals = active.transpose(1,2)@mail
            logit = logit+self.update(torch.cat([logit,totals],dim=-1))
            mode = mode+self.law(inp).sum(1)
        return logit,mode


def initialize(policy):
    torch.manual_seed(18696350)
    torch.use_deterministic_algorithms(True)
    return RetryNet(policy)


def forecasts(net,codes,observed):
    logit,mode = net(codes[:,:14],observed,2)
    probs = scores_for(logit,mode,2)
    return project(probs,design(codes[:,14:]))[:2]


def loss(policy,pred,change,future):
    if policy=='shuffled':
        future = future.roll(len(future)//2,0)
    diff = (future[::2,8:]!=future[1::2,8:]).float().repeat_interleave(2,dim=0)
    answer = F.binary_cross_entropy(pred.clamp(1.e-6,1-1.e-6),future)
    both = F.binary_cross_entropy(change[:,8:].clamp(1.e-6,1-1.e-6),diff)
    cost = answer if policy=='answer' else answer+both
    return cost,answer,both


@torch.no_grad()
def infer(net,history):
    c,y = zip(*history) if history else ([],[])
    bits = torch.tensor([y],dtype=torch.float32)
    logits,mode = net(torch.tensor([c],dtype=torch.long),bits,3)
    check(torch.isfinite(logits).all() and torch.isfinite(mode).all())
    answer,change,_ = project(scores_for(logits,mode,3),design(torch.arange(ALL)[None]))
    return logits[0].numpy(),mode.item(),answer[0].numpy(),change[0].numpy()
