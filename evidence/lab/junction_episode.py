"""A meter and a public grid are the entire interface. Indexing of observed
channels is arbitrary. Only the independent reference knows the triangle law.
"""
import json,hashlib
from collections import Counter
import numpy as np
from .junction import (recover,numbers,factor,assembly,design,forecasts,library,Program,check)

def digest(v):
    return hashlib.sha256(np.ascontiguousarray(v,dtype='<f8').tobytes()).hexdigest()

def observations(X,record):
    ids=np.array([i for i,y in record])
    return X[ids//3],ids%3,np.array([y for i,y in record])

def infer(X,record,w):
    return recover(*observations(X,record),w)

def calibrate(X,prefix,meter,w):
    record=prefix.copy()
    choices=infer(X,record,w)
    log=[]
    while choices and len(choices)>1 and len(record)<12:
        P=np.stack([numbers(t,X).ravel() for t in choices])
        w['component_forecasts']+=P.size
        ids=np.setdiff1d(np.arange(P.shape[1]),[i for i,y in record])
        j=design(P,ids)
        if np.ptp(P[:,j])<=1e-7:break
        pre=receipt(j,P[:,j])
        y=meter('pair',j,pre)
        log.append(pre)
        record.append((j,y))
        choices=[t for t,a in zip(choices,P[:,j]) if abs(a-y)<=1e-7]
    return record,choices,log

def receipt(j,p):
    return dict(index=j,size=len(p),low=float(p.min()),high=float(p.max()),digest=digest(p))

def inputs(model,G,mode):
    if mode=='inverse':
        # Analytic control with three pairwise sum equations.
        u=numbers(model,G[:,:-2])
        return np.c_[u.sum(1,keepdims=True)/2-u,G[:,-2:]]
    return assembly(model,G,raw=mode=='raw')

def menu(model,laws,G,mode,w):
    # A failed fit still has a default. Keep and sign change are possible.
    vals=numbers(model,G[:,:-2])
    programs=[('bare',i) for i in range(3)]
    pred=[vals.T]
    for k in (['raw'] if mode=='raw' else ['raw',mode]):
        Z=inputs(model,G,k)
        if Z.shape[1]>5 or Z.shape[1]<3:
            w['arity_refusal']+=1
            continue
        plans=library(Z.shape[1])
        A,cost=forecasts(laws,plans,Z)
        w['combines']+=cost
        programs.extend((k,t) for t in plans)
        pred.append(A)
    w['proposed']+=len(programs)
    return programs,np.vstack(pred)

def acquire(A,budget,meter,w):
    log=[]
    record=[]
    losses=np.zeros(len(A))
    for i in range(budget):
        near=losses<=losses.min()+1e-12
        live=A[near]
        w['proposal_forecasts']+=live.size
        ids=np.setdiff1d(np.arange(A.shape[1]),[j for j,y in record])
        j=design(live,ids)
        if np.ptp(live[:,j])<1e-7:
            # Fixed count endpoint. Fill with a fresh calibration row.
            j=int(ids[np.argmax(abs(live[0,ids]-live[0].mean()))])
        pre=receipt(j,live[:,j])
        y=meter('load',j,pre)
        log.append(pre)
        record.append((j,y))
        losses+=(A[:,j]-abs(y))**2
    w['rejected']+=len(losses)-1
    return record,log,int(losses.argmin())

def pooled(X,record,G,loaded,laws,mode):
    w=Counter()
    # Use the same equations and the same learned primitives at a new start.
    # Process all observations jointly. No retained choices or buyer required.
    options=infer(X,record,w)
    if not options:return None,w
    ids=[i for i,y in loaded]
    y=np.abs([q for i,q in loaded])
    best=None
    for model in options[:24]:
        plans,P=menu(model,laws,G[ids],mode,w)
        loss=((P-y)**2).sum(1)
        j=int(loss.argmin())
        if best is None or loss[j]<best[0]:
            best=(loss[j],model,plans[j])
    if len(options)>24:w['censored']=1
    w['rejected']=w['proposed']-1
    return best[1:],w

def emit(model,plan,laws,G,cut=False):
    # D01 partial evaluation of each operand separately. The final addition
    # is a live node. For a nonlinear root keep a flat diagnostic and mark it.
    mode,t=plan
    nodes=[['input'],['constant',0]]
    def add(*args):
        nodes.append(list(args))
        return len(nodes)-1
    def table(a):
        return add('gather',0,np.rint(1e7*a).astype(int).tolist())
    separate=False
    if mode=='bare':
        out=table(numbers(model,G[:,:-2])[:,t])
    else:
        x=inputs(model,G,mode)
        if laws[t[0]]==('+','a','b'):
            parts,_=forecasts(laws,t[1:],x)
            left,right=map(table,parts)
            out=add('combine',1 if cut else left,right)
            separate=True
        else:
            out=table(forecasts(laws,[t],x)[0][0])
    return Program(dict(initial=[],nodes=nodes,out=out)).dump(),separate
