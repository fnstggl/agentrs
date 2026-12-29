"""Estimate a distribution of edits to a learned instruction from anonymous tasks.

A direction lives in normalized offset / angle coordinates. No target graph,
underlying direction or prior task identities are required. Changing the
instruction in a bank changes its execution at every depth of a new graph.
"""
from dataclasses import dataclass
import math
import torch
from . import assembly as A, branch as B, combine as C, conventions as CV, probe as P


def move(op,delta):
    v=P.normalize(op)
    angle=torch.atan2(v[2],v[1])+delta[:,1]
    w=op.weights.expand(len(delta),-1).clone()
    w[:,:3]=torch.stack((v[0]+delta[:,0],angle.cos(),angle.sin()),1)
    return B.Piece(w,op.sharp)


def rays(n=24):
    angles=torch.arange(n)*math.pi/n
    return torch.stack((angles.cos(),angles.sin()),1)


def along(v):
    return torch.arange(-3,4)[:,None]*v[None]*.15


def universal():
    angle=torch.arange(6)*math.pi/3
    return torch.cat([torch.zeros(1,2),.32*torch.stack([angle.cos(),angle.sin()],1)])


@dataclass(frozen=True)
class Memory:
    score: torch.Tensor
    count: int=0

    def direction(self):
        # Directions, unlike vectors, have no sign.
        u=rays(len(self.score))
        M=u.T @ (self.score.softmax(0)[:,None]*u)
        return torch.linalg.eigh(M).eigenvectors[:,-1]


@torch.no_grad()
def teach(memory,op,X,y):
    """Integrate out the unknown input pair and shift magnitude.

    The bounded score keeps a single unmodeled task from dominating a history.
    """
    u=rays(len(memory.score))
    delta=torch.stack([along(q) for q in u]).reshape(-1,2)
    bank=move(op,delta)
    z=A.execute(bank,X[None],A.graphs(X.shape[1],2))[:,0]
    l,a,b=A.fit(z,y,.002)
    penalty=torch.log1p((a*z+b-y).square()/.01).sum(-1)
    by_dir=torch.logsumexp(-penalty.reshape(len(u),-1),1)
    evidence=(by_dir-by_dir.max()).clamp(min=-8.)
    return Memory(memory.score+evidence,memory.count+1)


def policy(bank,delta,**kw):
    op=move(bank[1],delta)
    settings=tuple(CV.signs((bank[0],op.take(j)),k) for j in range(len(delta)) for k in range(4))
    return CV.Alternatives((C.Search(**kw),)*len(settings),settings)
