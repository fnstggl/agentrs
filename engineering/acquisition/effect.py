"""Shared learned transition of predictive state, with explicit reverse mode.
No simulator calls or true outcomes enter the intervention planner.
"""
import numpy as np

def softmax(x):
    e=np.exp(x-x.max(axis=-1,keepdims=True))
    return e/e.sum(-1,keepdims=True)

def relations(X):
    # Pair coordinates are observed signed products and differences.
    x=X[:,None,:,:]
    y=X[:,:,None,:]
    d=np.abs(x-y)
    s=(x*y).mean(-1,keepdims=True)
    return np.concatenate([x*y,d-1,s*2,s*s*2,d.mean(-1,keepdims=True)-1],-1)

def initialize(seed,width=32,H=6,dtype='f'):
    r=np.random.default_rng(seed)
    n=19+3+H*4
    return [(r.normal(size=(n,width))*.35).astype(dtype),
            (r.normal(size=(width,H))*(.24/width**.5)).astype(dtype)]

def update(params,h,i,y,d,t,tape=None):
    """Each outcome updates all action/class states in parallel.
    h [B,A,C,H]. Per batch i,y give the intervention and its response.
    d [B,A,19]. Readout is always state coordinate zero.
    """
    w,v=params
    b,n,c,k=h.shape
    r=np.arange(b)
    u=h[r,i]                              # what we expected here
    a=h[r,:,y]                            # evidence for this class elsewhere
    z=u[r,y]                              # what we expected for that response
    same=(y[:,None]==np.arange(c)).astype(h.dtype)
    x=np.empty((b,n,c,w.shape[0]),dtype=h.dtype)
    x[:,:,:,:19]=d[:,:,None,:]
    x[:,:,:,19]=same[:,None,:]*2-1
    x[:,:,:,20]=t/8.
    x[:,:,:,21]=1.
    x[:,:,:,22:22+k]=h
    x[:,:,:,22+k:22+2*k]=a[:,:,None,:]
    x[:,:,:,22+2*k:22+3*k]=u[:,None,:,:]
    x[:,:,:,22+3*k:]=z[:,None,None,:]
    x=x.reshape(-1,w.shape[0])
    g=np.tanh(x@w)
    if tape is not None: tape.append((x,g,i,y))
    return h+(g@v).reshape(h.shape)

def step_back(params,grads,dh,record):
    x,g,i,y=record
    b,n,c,k=dh.shape
    r=np.arange(b)
    w,v=params
    f=dh.reshape(-1,k)
    grads[1]+=g.T@f
    dg=(f@v.T)*(1-g*g)
    grads[0]+=x.T@dg
    dx=(dg@w[22:].T).reshape(b,n,c,4,k)
    out=dh+dx[:,:,:,0,:]
    out[r,:,y]+=dx[:,:,:,1,:].sum(2)
    out[r,i]+=dx[:,:,:,2,:].sum(1)
    out[r,i,y]+=dx[:,:,:,3,:].sum((1,2))
    return out

def loss_grad(params,D,Y,horizon=8):
    # Score only future replies within the purchased history.
    B,N=Y.shape
    assert horizon<N
    h=np.zeros((B,N,4,params[1].shape[1]),params[0].dtype)
    tape=[]; dl=[]; total=0.
    eye=np.eye(4,dtype=h.dtype)
    for t in range(horizon):
        h=update(params,h,np.full(B,t),Y[:,t],D[:,t],t,tape)
        z=h[:,t+1:,:,0]
        logz=z-z.max(-1,keepdims=True)
        logp=logz-np.log(np.exp(logz).sum(-1,keepdims=True))
        y=eye[Y[:,t+1:]]
        count=B*(N-t-1)*horizon
        total-=float((logp*y).sum())/count
        dl.append((np.exp(logp)-y)/count)
    grad=[np.zeros_like(x) for x in params]
    dh=np.zeros_like(h)
    for t in reversed(range(horizon)):
        dh[:,t+1:,:,0]+=dl[t]
        dh=step_back(params,grad,dh,tape[t])
    return total,grad

def learn(X,Y,seed,steps=300,width=32,batch=16,start=None):
    """Cycles through purchased actions in random reveal orders. All models see the same labels."""
    p=initialize(seed,width) if start is None else [a.copy() for a in start]
    rng=np.random.default_rng(seed+1)
    m,v=([np.zeros_like(a) for a in p] for _ in range(2))
    loss=[]
    for j in range(1,steps+1):
        a=rng.integers(len(X),size=(batch,1))
        i=rng.random((batch,Y.shape[1])).argsort(1)[:,:12]
        val,g=loss_grad(p,relations(X[a,i]),Y[a,i])
        loss.append(val)
        scale=max(1.,sum(float((z*z).sum()) for z in g)**.5)
        rate=.006*(.3 if j>.85*steps else 1.)
        for k,dx in enumerate(g):
            m[k]=.9*m[k]+.1*dx/scale
            v[k]=.99*v[k]+.01*(dx/scale)**2
            p[k]-=rate*(m[k]/(1-.9**j))/(np.sqrt(v[k]/(1-.99**j))+1.e-7)
    return p, np.mean(np.array_split(loss,5),axis=1).tolist()

class Network:
    def __init__(self,params,x):
        self.params=params
        self.D=relations(x)
        self.h=np.zeros((*x.shape[:2],4,params[1].shape[1]),dtype=params[0].dtype)
        self.step=0

    def see(self,i,y):
        self.h=update(self.params,self.h,i,y,self.D[np.arange(len(i)),i],self.step)
        self.step+=1

    def forecast(self):
        return softmax(self.h[...,0])

    def branches(self,a,t):
        """Predict all outcomes, then propagate each into fresh copies of unseen targets.
        Evaluate each counterfactual on the actual state at its own chosen action.
        """
        b,m=a.shape
        h=self.h
        r=np.arange(b)[:,None]
        ht=np.broadcast_to(h[:,None,t],(b,m,len(t),4,h.shape[-1]))
        hp=np.concatenate((h[r,a][:,:,None],ht),axis=2)
        d=self.D[r,a][:,:,np.r_[0,t]].copy()
        d[:,:,0]=self.D[r,a,a]
        # local index 0 in the copied state is the candidate
        f=lambda x: np.repeat(x.reshape(b*m,*x.shape[2:]),4,axis=0)
        z=update(self.params,f(hp),np.zeros(4*b*m,int),np.tile(np.arange(4),b*m),f(d),self.step)
        return softmax(z[:,1:,:,0]).reshape(b,m,4,len(t),4)
