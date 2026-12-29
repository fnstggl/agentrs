"""Exchangeable two-action model. Nothing in here receives a game ID or reward key."""
import numpy as np
from scipy.special import ndtr

GRID = np.linspace(0.,100.,21)
X,Y = np.meshgrid(GRID,GRID,indexing='ij')
X,Y=X.ravel(),Y.ravel()
D=X-Y
FLAT=np.ones_like(D)/len(D)


def sufficient(act, pay):
    """Separate recurrent state for each choice, in points."""
    assert act.shape==pay.shape
    return np.stack([v for j in range(2) for v in (
        (act==j).sum(-1), (pay*(act==j)).sum(-1),
        (pay**2*(act==j)).sum(-1))],axis=-1).astype(float)


def append(state, act, pay):
    return state+sufficient(act[...,None],pay[...,None])


def likelihood(s,sd):
    a,b,_,d,e,_=s.T
    z=-.5*((a[:,None]*(X-b[:,None]/a[:,None])**2
           +d[:,None]*(Y-e[:,None]/d[:,None])**2)/sd**2)
    return np.exp(z-z.max(1,keepdims=True))


def posterior(s,model):
    atoms,sd=model
    p=likelihood(s,sd)*atoms
    return p/p.sum(1,keepdims=True)


def refit(past, kind="joint"):
    """Fit a variable graph of mean pairs. Edges are mixture components.
    A batch refit is from scratch. No hidden means or free human actions.
    """
    if len(past)==0:
        return FLAT,12.
    a,b,c,d,e,f=past.T
    sd=np.sqrt(np.maximum(0,(c-b*b/a+f-e*e/d).sum())/(a+d-2).sum())
    sd=np.clip(sd,2.,35.)
    L=likelihood(past,sd)
    p=FLAT
    for _ in range(32):
        w=L*p
        mass=(w/w.sum(1,keepdims=True)).sum(0)
        p=(.5*(mass+mass.reshape(21,21).T.ravel())+2*FLAT)/(len(w)+2)
        if kind=="independent":
            q=p.reshape(21,21).sum(1)
            p=np.outer(q,q).ravel()
    # Drop unsupported edges, retain a small escape probability for new pairs.
    if kind=="joint":
        take=np.where(p>1/len(p),p,0.)
        if take.sum():
            p=.98*take/take.sum()+.02*FLAT
    elif kind=="flat":
        p=FLAT
    elif kind!="independent":
        raise ValueError(kind)
    return p,sd


def features(s,model,remaining):
    """Joint belief then shared features at either action. Last axis is action.
    Information from the two competing actions is presented in relative coordinates.
    """
    p=posterior(s,model)
    sd=model[1]
    out=[]
    for r,t,u,v in [(X,Y,0,3),(Y,X,3,0)]:
        mu=p@r
        var=np.maximum(0,p@(r*r)-mu**2)
        cov=p@(r*(r-t))-mu*(p@(r-t))
        lead=p@(r-t)
        prob=p@(np.sign(r-t))
        room=p@np.maximum(r-t,0.)
        n=s[:,u]
        # Features are candidates, not targets. No solver receives latent rank.
        out.append(np.stack([mu/100,lead/sd,prob,room/sd,np.sqrt(var)/sd,
                    cov/sd**2,n/4,1/np.sqrt(n),s[:,u+1]/(n*100),
                    remaining/5,np.ones(len(n))],axis=-1))
    return np.stack(out,axis=-1)


def kg(s,model,remaining,exact=False):
    """Conventional one-step value of information. Commit afterwards.
    Either integrate a Gaussian fit or enumerate all integer outcomes.
    """
    p=posterior(s,model)
    sd=model[1]
    lead=p@D
    values=[]
    for j,r in enumerate((X,Y)):
        if exact:
            edges=np.arange(.5,100,1.)
            cdf=ndtr((edges[None,:]-GRID[:,None])/sd)
            pm=np.diff(cdf,axis=1,prepend=0.,append=1.)
            dp=(p*D).reshape(-1,21,21).sum(axis=2-j)
            plus=np.maximum(0,dp@pm).sum(1)
        else:
            mu=p@r
            scale=np.abs(p@(D*r)-lead*mu)/np.sqrt(np.maximum(0,p@(r*r)-mu**2)+sd**2)
            z=lead/np.maximum(scale,1e-8)
            plus=lead*ndtr(z)+scale*np.exp(-z*z/2)/np.sqrt(2*np.pi)
        values.append((1-j)*lead+remaining*plus)
    return np.stack(values,axis=1)


def choices(scores, tie):
    return np.where(np.abs(scores[:,0]-scores[:,1])<1e-9,tie,
                    (scores[:,1]>scores[:,0]).astype(int))


def compile_graph(tree):
    """Synthesize the arithmetic circuit once. Memoize identical subtrees."""
    ops={"add":np.add,"sub":np.subtract,"mul":np.multiply,"min":np.minimum,
         "max":np.maximum,"div":lambda a,b:a/(.2+np.abs(b))}
    instructions=[]
    r={}
    def build(node):
        if isinstance(node,int):
            assert 0<=node<11
            return node
        key=str(node)
        if key not in r:
            op,a,b=node
            ia,ib=build(a),build(b)
            r[key]=11+len(instructions)
            instructions.append((ops[op],ia,ib))
        return r[key]
    out=build(tree)
    def call(F):
        cols=list(np.moveaxis(F,-2,0))
        for fn,i,j in instructions:
            cols.append(np.clip(fn(cols[i],cols[j]),-50,50))
        return cols[out]
    call.size=len(instructions)
    return call
