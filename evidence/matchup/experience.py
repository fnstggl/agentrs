"""Synthetic practice. The episode API exposes A/B tapes and win bits only."""
from itertools import combinations
import numpy as np

TEAMS=list(combinations(range(8),2))
BATCH=20
FUTURE=96
HISTORIES=range(8)


def create(rng):
    # Uniformly two to four terms. Permit zero to two previous-shift terms.
    if rng.random()<.1:
        return [],int(rng.integers(2))
    n=int(rng.integers(2,5))
    delayed=int(rng.integers(3))
    z=[]
    for k,a in enumerate(rng.choice(28,n,replace=False)):
        i,j=TEAMS[a]
        if k<delayed and rng.integers(2):
            i,j=j,i
        z.append([i,j,int(k<delayed),int(rng.choice([-1,1]))])
    return z,0


def decisions(queries,cases):
    # This host computes separate totals per plan directly. It shares no
    # signed-margin routines or indexing convention with the controller.
    x=((queries[...,None]>>np.arange(8,dtype=np.uint8))&1).astype(np.int16)
    score=x.sum((-1,-2),dtype=np.int16)
    for r,(terms,flip) in enumerate(cases):
        for i,j,d,s in terms:
            score[r]+=s*(x[r,:,:,:x.shape[-2]-d,i]*x[r,:,:,d:,j]).sum(-1)
    return (score[:,:,0]>=score[:,:,1]).astype(np.int8)^np.array([f for _,f in cases],np.int8)[:,None]


def batch(h,j):
    rng=np.random.default_rng([417932,h,j])
    tasks=[create(rng) for _ in range(BATCH)]
    tape=rng.integers(256,size=(BATCH,32,2,5),dtype=np.uint8)
    tape[:,0,1]=tape[:,0,0]
    # Seven mandatory balanced followed by four additional balanced and
    # four unconditioned. The final sixteen are unconditioned.
    bits=np.unpackbits(tape[:,1:12,0],axis=-1)
    tape[:,1:12,1]=np.packbits(rng.permuted(bits,axis=-1),axis=-1)
    goal=rng.integers(256,size=(BATCH,FUTURE,2,10),dtype=np.uint8)
    return tape,decisions(tape,tasks),goal,decisions(goal,tasks)
