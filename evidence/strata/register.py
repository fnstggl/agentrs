"""Turn a prediction bank into one bounded pulse integrator, removing all examples."""
import base64
import numpy as np
from bookflow.compile import Emitter
from lab.graph import check
from . import model,soft
from .buyer import sha

N=192
CODES=8
SCALE=soft.SCALE


def features(bank,mass):
    x=model.field([s[:2] for s in bank])[:,:N].astype(np.float64)
    p=np.asarray(mass,dtype='d')
    p/=p.sum()
    m=np.asarray([g[2] for g in bank],dtype='d')
    return p@x,(x.T*(p*m))@x


def canonical(address,values):
    labels=np.asarray(address)
    check(labels.shape==(N,) and labels.min()>=0 and labels.max()<CODES)
    check(values.shape==(CODES,N) and np.isfinite(values).all())
    quant=np.rint(np.clip(values,0,1)*SCALE).astype('u1')
    # Merge rows identical after quantization, keeping zero for reset.
    rows=[quant[0].tobytes()]
    state=[]
    for i in labels:
        row=quant[int(i)].tobytes()
        if row not in rows:
            rows.append(row)
        state.append(rows.index(row))
    table=np.zeros((CODES,N+1),dtype='u1')
    for i,x in enumerate(rows):
        table[i,:N]=np.frombuffer(x,'u1')
    return encode(state+[0],table)


def encode(state,table):
    check(len(state)==N+1 and state[-1]==0 and min(state)>=0 and max(state)<CODES)
    check(table.dtype=='u1' and table.shape==(CODES,N+1) and table.max()<=SCALE and not table[:,N].any())
    return dict(address=state,rows=base64.b64encode(table.tobytes()).decode())


def decode(z):
    raw=base64.b64decode(z['rows'],validate=True)
    table=np.frombuffer(raw,'u1').reshape(CODES,N+1)
    check(z==encode(z['address'],table))
    return np.asarray(z['address']),table


def intervene(z,mode):
    a,t=decode(z)
    if mode=='cut':
        # Remove just the state transition. Keep the same readout,
        # capacity, initial state, and prior-dependent local contributions.
        return encode([0]*(N+1),t)
    check(mode=='sham')
    perm=np.array([0,7,6,5,4,3,2,1])
    return encode(perm[a].tolist(),t[perm])


def predict(z,words):
    a,t=decode(z)
    x=np.asarray(words)
    prev=np.pad(a[x[:,:-1]],((0,0),(1,0)))
    return (t[prev,x].sum(1,dtype='i8')+SCALE//2)//SCALE


def build(z):
    if 'field' in z:
        return soft.build(z)
    state,table=decode(z)
    e=Emitter()
    token=e.node('input')
    prior=e.cell()
    old=e.read(prior)
    e.write(prior,e.gather(token,state.tolist()))
    index=e.add(e.node('affine',old,N+1,0),token)
    value=e.gather(index,table.ravel().tolist())
    counter=e.cell()
    total=e.add(e.read(counter),value)
    e.write(counter,total)
    return e.finish(e.gather(total,[(j+SCALE//2)//SCALE for j in range(64*SCALE+1)]))


def learned(net,base,lag):
    import torch
    with torch.no_grad():
        a=torch.from_numpy(base.astype('f')[None])
        b=torch.from_numpy(lag.astype('f')[None])
        u,emission,prob=net(a,b)
        selected=u[0].argmax(-1).numpy()
        value=emission[0].T.numpy().astype(float)
        value[0]=base
    spec=canonical(selected,value)
    active=sorted(set(spec['address']))
    return spec,dict(classes=len(active),sizes=[spec['address'][:N].count(i) for i in active],
                    proposed=sha(selected.tolist()),confidence=float(prob.max(-1).values.mean()))


def classical(base,lag,random=False):
    # Fixed reset center. Lloyd iterations assign each prior event by
    # its effect on all subsequent events. All optimization uses forecasts.
    centers=np.zeros((CODES,N))
    if random:
        labels=np.random.default_rng(460779).integers(CODES,size=N)
    else:
        norms=(lag**2).sum(1)
        nearest=norms.copy()
        for i in range(1,CODES):
            centers[i]=lag[nearest.argmax()]
            nearest=np.minimum(nearest,((lag-centers[i])**2).sum(1))
    for j in range(1 if random else 16):
        if not random:
            labels=((centers**2).sum(1)-2*lag@centers.T).argmin(1)
        old=centers.copy()
        for k in range(1,CODES):
            if (labels==k).any():
                centers[k]=lag[labels==k].mean(0)
        if np.array_equal(centers,old):
            break
    return canonical(labels,base[None]-centers),j+1


def dense(base,lag=None):
    if lag is None:
        return soft.pack(np.append(base,0))
    t=np.zeros((193,193))
    t[:N,:N]=base[None]-lag
    t[N,:N]=base
    return soft.pack(t)


def forecast(z,words):
    return soft.batch(z,words) if 'field' in z else predict(z,words)
