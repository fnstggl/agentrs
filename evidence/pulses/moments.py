"""Conventional linear regression on products, with no hidden site state."""
import numpy as np
from .interface import validate


MAG = np.arange(8,33)/32
M2,M4 = np.mean(MAG**2),np.mean(MAG**4)
S2 = 1+.1**2/3
DIAG = np.sqrt(S2*(M4-M2**2))
PAIR = np.sqrt(2*S2)*M2
COMMON = M2*np.sqrt(S2-1)
OFFSET = 20/np.sqrt(12)
EYE = np.eye(16)


def matrices(words,kind):
    """Sum outer products of signed differences as a quadratic form."""
    if kind not in ('Plain','Follow','Bridge'):
        raise ValueError('basis')
    n = len(words)
    commands = np.full((n,max(map(len,words),default=0)),64)
    for j,row in enumerate(words):
        validate(row,16)
        commands[j,:len(row)] = row
    changes = np.empty((*commands.shape,16))
    registers = np.zeros((n,2,16))
    idx = np.arange(n)
    for t,z in enumerate(commands.T):
        x = EYE[z%16]*(1-2*((z//16)%2))[:,None]
        lane = (z//32)%2
        d = x if kind=='Plain' else x-registers[idx,lane^int(kind=='Bridge')]
        changes[:,t] = d*(z!=64)[:,None]
        registers[idx,lane] = x
    return changes.transpose(0,2,1)@changes


def features(words,kind):
    q = matrices(words,kind)
    diag = q.diagonal(axis1=1,axis2=2).copy()
    tr = diag.sum(1)
    q[:,np.arange(16),np.arange(16)] = 0
    return 40+M2*tr,np.c_[OFFSET*np.ones(len(q)),tr*COMMON,diag*DIAG,
                           q.reshape(len(q),256)*PAIR]


def solve(mu,f,target,sd=.14):
    gram = f@f.T+sd**2*np.eye(len(f))
    inv = np.linalg.inv(gram)
    err = np.asarray(target)-mu
    a = inv@err
    loss = (err@a+np.linalg.slogdet(gram)[1])/2
    return f.T@a,float(loss),inv


def estimate(words,target,kind):
    mu,f = features(words,kind)
    beta,loss,inv = solve(mu,f,target)
    body = PAIR*beta[18:].reshape(16,16)
    np.fill_diagonal(body,M2+COMMON*beta[1]+DIAG*beta[2:18])
    return body,40+OFFSET*beta[0],loss
