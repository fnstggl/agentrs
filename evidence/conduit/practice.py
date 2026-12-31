"""Smaller devices, with paid observations only returned to learning."""
import numpy as np


def draw(g,start,size):
    world=np.random.default_rng([845032,g,start])
    depth=int(world.integers(3,5))
    d=6*depth
    p=world.random((size,d)).argsort(1)
    delay=world.choice([0,0,1,2],size)
    flip=world.integers(2,size=(size,1,1))
    return p,delay,flip


def signals(setting,x):
    p,delay,flip=setting
    tracks=np.full(x.shape,7)
    for j in range(p.shape[1]//6):
        if j in (1,2):
            past=np.zeros_like(tracks)
            past[:,:,1:]=tracks[:,:,:-1]
            tracks=np.where(delay[:,None,None]==j,past,tracks)
        avail=0
        for k in range(3):
            v=0
            for step in range(2):
                pos=p[:,6*j+2*k+step,None,None]
                v=v|((((x>>pos)&1)&(tracks>>k))<<((k+step)%3))
            avail=avail|v
        tracks=avail
    return (tracks!=0)^flip


def support(g,start,size):
    setting=draw(g,start,size)
    d=setting[0].shape[1]
    r=np.random.default_rng([935115,g,start])
    x=r.integers(1<<d,size=(size,16,8))
    x[:,0]=0
    x[:,1]=1<<np.arange(8)
    style=r.integers(3,size=size)
    dense=style==1
    prob=r.uniform(.25,.72,(dense.sum(),14,1,1))
    x[dense,2:]=(r.random((dense.sum(),14,8,d))<prob)@(1<<np.arange(d))
    # Thin a pair of successive frames from the first block. Use only completed replies.
    y=signals(setting,x[:,:9])
    ok=(y[:,:,1:]^y[:,0:1,:1]).reshape(size,-1)
    choice=np.argmax(r.random(ok.shape)*ok,axis=1)
    j=np.arange(size)
    pair=np.stack([x[j,choice//7,choice%7+v] for v in (0,1)],axis=1)
    pair=np.where(ok.any(1)[:,None],pair,(1<<d)-1)
    masks=(r.random((size,7,8,d))<.85)@(1<<np.arange(d))
    thin=style==2
    x[thin,9:]=masks[thin]&np.tile(pair[thin],(1,4))[:,None,:]
    return x,np.concatenate((y,signals(setting,x[:,9:])),1),d


def payoff(g,start,size):
    setting=draw(g,start,size)
    d=setting[0].shape[1]
    r=np.random.default_rng([935116,g,start])
    x=r.integers(1<<d,size=(size,8,1,4,2))
    x=np.repeat(x,4,axis=2)
    # Each adjacent pair of frames has two distinct bit/time positions.
    # Randomly invert the factorial signs per pair to balance other transitions.
    first=r.integers(2*d,size=(size,8,1,4))
    second=r.integers(2*d-1,size=first.shape)
    second+=second>=first
    for i,position in enumerate((first,second)):
        levels=(((np.arange(4)>>i)&1)[None,None,:,None]^r.integers(2,size=first.shape))
        for j in range(2):
            mask=(1<<(position%d))*(position//d==j)
            x[...,j]=(x[...,j]&~mask)|(mask*levels)
    x=np.concatenate((x.reshape(size,32,8),r.integers(1<<d,size=(size,32,8))),1)
    return x,signals(setting,x)
