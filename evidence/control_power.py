"""Finite laboratory. Reward-trained selector with supplied goal and wire axes.
No hypothesis tables or response data passed to selector. No human labels.
"""
import numpy as np
from control_rig import Public,build,assess,hypotheses


def init(r):
    def w(m,n):return r.normal(size=(m,n))/np.sqrt(m)
    return [w(3,8),w(9,12),w(13,1)]


def bias(x):
    return np.concatenate([x,np.ones_like(x[...,:1])],-1)


def forward(weights,p):
    a,b,c=weights
    # Shared encoder of wire and requested lamp observations in each row.
    x=p.x.transpose(0,2,1)
    y=p.y[np.arange(len(x)),:,p.goal][:,None,:]
    z=bias(np.stack((2*x-1,np.broadcast_to(2*y-1,x.shape)),axis=-1).astype(float))
    u=np.tanh(z@a)
    v=bias(u.mean(2)**2)
    q=bias(np.tanh(v@b))
    logits=np.concatenate(((q@c)[:,:,0],np.zeros((len(x),1))),axis=1)
    prob=np.exp(logits-logits.max(1,keepdims=True))
    return prob/prob.sum(1,keepdims=True),(z,u,v,q)


def step(weights,state,probs,a,feedback,rate):
    # REINFORCE with a fixed baseline. One sampled command per training board.
    z,u,v,q=state
    g=((np.arange(7)==a[:,None])-probs)*(feedback[:,None]-.5)/len(a)
    d=g[:,:6,None]
    b=(d@weights[2][:-1].T)*(1-q[:,:,:-1]**2)
    e=(b@weights[1][:-1].T)[:,:,None,:]*2*u.mean(2,keepdims=True)*(1-u*u)/u.shape[2]
    grads=[np.einsum('ijkm,ijkn->mn',z,e),np.einsum('ijm,ijn->mn',v,b),np.einsum('ijm,ijn->mn',q,d)]
    for w,grad in zip(weights,grads):w+=rate*grad


def test(model,h):
    p=h.visible
    a=forward(model,p)[0].argmax(1)
    score,hit,choice=assess(h,a)
    swap=assess(h,a,True)[1]
    new=Public(p.x,p.y,(p.goal+1)%3)
    after=forward(model,new)[0].argmax(1)
    valid=hypotheses(new)[0]
    both=choice&(after!=6)&valid[np.arange(len(a)),np.minimum(after,5)]
    return dict(hit=hit.mean(),diagnostic=choice.mean(),utility=score.mean(),
                crossed=swap.mean(),both=both.mean(),stop=(a==6).mean())


def train(seed):
    r=np.random.default_rng(seed)
    w=init(r)
    h=build(512,seed+900000)
    rows={}
    # Keep test outputs outside update. Development only.
    for j in range(1001):
        if j in (0,10,100,500,1000):rows[j*32]=test(w,h)
        if j==1000:break
        t=build(32,seed*2000+j)
        p,s=forward(w,t.visible)
        a=(r.random((32,1))>p.cumsum(1)).sum(1)
        feedback=assess(t,a)[0]
        step(w,s,p,a,feedback,.5)
    return rows


if __name__=="__main__":
    import json
    print(json.dumps([train(k) for k in range(10,18)],indent=1))
