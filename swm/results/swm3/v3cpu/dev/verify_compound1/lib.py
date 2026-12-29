import json, sys, time, copy, itertools, math, os
import numpy as np, torch
torch.set_num_threads(1)
import founder as FO
from swm2.investigation import episodes as E, sources as S
from swm2.v3cpu import born as BO, deep as DE, fast as FA, population as PO, recognise as RC, sharpen as SH
B='/home/user/agentrs/swm/results/swm3/v3cpu/'; W=B+'runs/founder1'; N=1024
def ops(salt):
    told=json.load(open(B+f'POPULATION_{salt}.json'))['operations']; names=list(told) if isinstance(told,dict) else None
    want=[told[n]['formula'] for n in names]; r=S.rng('v3 population',salt); out=[]
    while len(out)<len(want):
        t,f=PO.formula(r)
        if t==want[len(out)]: out.append(f)
    return out
F,G=ops('founder1'),ops('compound1')
def stored(h,c): return json.load(open(B+f'runs/compound1/c.{h}.{c}.json'))
def world(h,c):
    f,g,key=F[2*h+c],G[2*h+c],('v3 compound','compound1',h,c)
    return DE.problem((*key,'deep',0),f,g,E.TRAIN_FAM),[DE.problem((*key,'fresh',i),f,g,E.HELD_FAM) for i in range(2)]
def loss(p,a): return float(-np.log(np.maximum(p[np.arange(len(a)),a],1e-4)).mean())
def blind(y,m,k,seed=0):
    """labels from row m on replaced by noise"""
    z=np.array(y).copy(); z[m:]=np.random.default_rng(seed).integers(0,k,len(z)-m); return z
def read(V,y,k,m,A=slice(N,None)): return loss(SH.readout(V[:m],y[:m],k,V[A]),y[A])
