"""Anchor-pair tomography and exact star likelihood conditional on two rotations."""
from itertools import permutations,product,combinations
import numpy as np

CAT=np.asarray([np.eye(3,dtype=int)[:,r]*s for r in permutations(range(3))
                for s in product((1,-1),repeat=3)
                if round(np.linalg.det(np.eye(3)[:,r]*s))==1])
A=CAT.reshape(24,9)
D={tuple(w):i for i,w in enumerate(A)}
M=np.array([[D[tuple((a@b).ravel())] for b in CAT] for a in CAT])
NEG=M!=M.T
OPEN=[[0,1,2,3,4,5,6,8]]+[[9*i,1,2,3,4,5,6,8] for i in range(1,13)]
VAR=.32**2
# Contexts give mode, frame and clutch bit on two anchors.
ROOTS=np.asarray([(1,0,0,0,0)]+[(2,u,0,v,0)for u,v in product(range(2),repeat=2)]
                +[(3,*t)for t in product(range(2),repeat=4)])
MASS=np.log([1.]+[.25]*4+[1/16]*16)
SIDE=np.array(list(product(range(24),range(2),range(2))))
PRIOR=-np.log(24.)-np.log(2.)*(ROOTS[:,0]-1)
LOCAL=np.where((ROOTS[:,0,None]==3)|((SIDE[:,2]==0)&
                   ((ROOTS[:,0,None]==2)|(SIDE[:,1]==0))),PRIOR[:,None],-np.inf)


def normalized(v):
    high=np.max(v,axis=-1,keepdims=True)
    w=np.exp(v-high)
    s=w.sum(axis=-1,keepdims=True)
    return w/s,(np.log(s)+high)[...,0]


def sensor_fit(z,y,sign):
    u=np.ravel(z)
    t=np.ravel(y)
    r=u-u.mean()
    a=sign*np.clip(sign*((t-t.mean())@r)/max(r@r,1.e-9),.90,1.10)
    return float(a),float(np.clip(t.mean()-a*u.mean(),-.30,.30))


def commission(y):
    out=[]
    t=np.asarray(y[:13])
    z=A[:,OPEN[0]]
    for sign in (1.,-1.):
        a,b=sign,0.
        for _ in range(4):
            cost=np.square(t[:,None]-b-a*z).sum(2)
            i=np.argmin(cost,axis=1)
            i[0]=0
            a,b=sensor_fit(z[i],t,sign)
        proba,ev=normalized(-cost/(2*VAR))
        out.append((float(ev[1:].sum()-cost[0,0]/(2*VAR)),a,b,i,proba))
    return max(out,key=lambda q:q[0])[1:]


def root_pair(p,confidence):
    def key(pair):
        j,i=pair
        u,v=p[j],p[i]
        coverage=int((NEG[u]|NEG[v]).sum())
        safety=min(confidence[i,p[i]],confidence[j,p[j]])
        sep=int(np.max(np.abs(A[M[u,v]]-A[M[v,u]])))
        return (int(NEG[u,v]),coverage==23,safety>.9999,sep,safety,coverage)
    return max(combinations(range(1,13),2),key=key)


def options():
    r=np.random.default_rng(730928)
    v=r.choice(4,size=(176,8),p=[.2,.2,.2,.4])
    v[:,0]=r.integers(1,4,len(v))
    block=[list(seq)+[0]*(8-len(seq)) for q in (1,2) for seq in
           ([q,3,3],[q,3,0,0,3],[3,q,3],[3,q,0,0,3],[3,q,q,3],
            [q,3,3,q,3,q,3,q],[q,3,3,3-q],[q,3,0,0,3-q],[3,3,q,3-q])]
    v=np.vstack([block,v])
    return v[(v==3).any(1)]


MENU=options()


def profile(p,roots):
    """One unresolved key per word, conditionally independent given the two anchors."""
    z=np.zeros((3,4,len(ROOTS),len(SIDE)),int)
    for j,k in enumerate(roots,1):
        z[0,j]=p[k]
        z[1,j]=ROOTS[:,2*j-1,None]
        z[2,j]=ROOTS[:,2*j,None]
    z[:,3]=SIDE.T[:,None]
    literal=np.broadcast_to(ROOTS[:,0,None]==1,z[0,0].shape)
    return z.reshape(3,4,-1),literal.ravel()


def runs(model,scripts,index=None,sensors=None):
    v,bind=model
    if index is not None:
        v,bind=v[:,:,index],bind[index]
    p,f,c=v
    state=np.zeros((len(scripts),len(bind)),int)
    latch=state.copy()
    result=[]
    for t,k in enumerate(scripts.T):
        rot=p[k]
        u=np.where(f[k]^latch,M[rot,state],M[state,rot])
        state=np.where(bind&(k[:,None]!=0),rot,u)
        latch^=c[k]
        result.append(state if sensors is None else A[state,sensors[:,t,None]])
    return np.stack(result,axis=2)


def optimize(states,weights):
    """Choose sensors greedily within each script by reducing pairwise Gaussian overlap."""
    h,j=np.triu_indices(len(weights),1)
    weight=np.sqrt(weights[h]*weights[j])
    costs=np.broadcast_to(weight,(len(states),len(weight)))
    sim=np.exp(-np.square(A[None]-A[:,None])*.95**2/(8*VAR))
    answers=[]
    for u in states.transpose(2,0,1):
        dist=sim[u[:,h],u[:,j]]
        assess=np.einsum('ab,abc->ac',costs,dist)
        choice=assess.argmin(1)
        costs=costs*dist[np.arange(len(u)),:,choice]
        answers.append(choice)
    ix=int(np.argmin(costs.sum(1)))
    return ix,np.asarray(answers).T[ix],float(costs[ix].sum()/weight.sum())


def reciprocal(p,j,i):
    scripts=np.array([[1,2]+[0]*d+[2]+[0]*(5-d) for d in range(6)])
    # 0 = reset model. Other rows represent (f_i xor c_j,c_i).
    ix=np.array([0,5,6,7,8])*len(SIDE)
    states=runs(profile(p,(j,i)),scripts,ix)
    best,sensors,bound=optimize(states,np.ones(5))
    return (9*np.array([0,j,i])[scripts[best]]+sensors).tolist(),bound


def key_map(roots):
    inv=np.full(13,3,int)
    inv[0]=0
    inv[list(roots)]=[1,2]
    return inv


class Posterior:
    def __init__(self,p,roots,a,b):
        self.a,self.b=a,b
        self.p=p
        self.roots=roots
        self.model=profile(p,roots)
        self.inv=key_map(roots)
        self.local=np.broadcast_to(LOCAL,(13,*LOCAL.shape)).copy()
        self.context=MASS.copy()
        self.visits=np.zeros(13,int)
        self.steps=0

    def consume(self,x,y):
        keys=np.asarray(x)//9
        scripts=self.inv[keys]
        u=np.where(scripts==3,keys,0).max(axis=1)
        if not np.all((scripts!=3)|(keys==u[:,None])):
            raise ValueError('coupled nonroot keys')
        rows=runs(self.model,scripts,sensors=np.asarray(x)%9)
        ll=-np.square(self.a*rows+self.b-np.asarray(y)[:,None]).sum(axis=-1)/(2*VAR)
        for q,L in zip(u,ll.reshape(len(u),len(ROOTS),len(SIDE))):
            self.visits[q]+=1
            if q:
                self.local[q]+=L
            else:
                self.context+=L[:,0]
        self.steps+=rows.size

    def infer(self):
        conditional,evidence=normalized(self.local)
        posterior,_=normalized(self.context+evidence.sum(axis=0))
        return posterior,conditional

    def release(self):
        context,prob=self.infer()
        j=int(context.argmax())
        mode,f1,c1,f2,c2=map(int,ROOTS[j])
        q=SIDE[prob[:,j].argmax(axis=-1)]
        for i,f,c in zip(self.roots,(f1,f2),(c1,c2)):
            q[i]=[self.p[i],f,c]
        p,f,c=q[1:].T.tolist()
        if mode==1 and p==list(range(1,13)):
            return [0,[],[],[]],float(context[j])
        return [mode,p,f if mode>=2 else [],c if mode==3 else []],float(context[j])

    def design(self):
        post,conditional=self.infer()
        belief=conditional*post[None,:,None]
        # Merge inactive frame flags on the identity rotation for choosing a target.
        w=belief.sum(1)
        w[:,:2]+=w[:,2:4]
        w[:,2:4]=0
        remaining=[k for k in range(1,13) if k not in self.roots]
        q=min(remaining,key=lambda k:(int(self.visits[k]>1),w[k].max(),self.visits[k],k))
        # Compress duplicate direction assignments and ignore numerically negligible tails.
        probs=belief[q].copy()
        probs[:,:2]+=probs[:,2:4]
        probs[:,2:4]=0.
        order=np.argsort(-probs.ravel(),kind='stable')
        ix=order[:min(16,max(5,int((probs>1.e-11).sum())))]
        scores=np.maximum(probs.ravel()[ix],1.e-14)**.75
        paths=runs(self.model,MENU,ix)
        best,sensors,bound=optimize(paths,scores)
        script=MENU[best]
        keys=np.array([0,*self.roots,q])[script]
        word=(keys*9+sensors).tolist()
        features=runs(self.model,script[None],sensors=sensors[None])[0]
        forecast=(self.a*(belief[q].ravel()@features)+self.b).tolist()
        note=dict(forecast=forecast,key=q,risk=float(1-w[q].max()),relative_overlap=bound,
                  profiles=len(ix),winner=best,mode_mass=[float(post[ROOTS[:,0]==m].sum())for m in [1,2,3]])
        return word,note


def buyer(ask):
    x,y,events=[],[],[]
    def push(word,note):
        events.append(note)
        x.append(word)
        y.append(list(map(float,ask(word))))
    for w in OPEN:
        push(w.copy(),dict(forecast=[0.]*8))
    a,b,p,conf=commission(y)
    roots=root_pair(p,conf)
    star=Posterior(p,roots,a,b)
    star.consume(x,y)
    for j,i in (roots,roots[::-1]):
        word,ratio=reciprocal(p,j,i)
        states=runs(star.model,star.inv[(np.asarray(word)//9)[None]],
                    sensors=(np.asarray(word)%9)[None]).reshape(len(ROOTS),len(SIDE),8)
        fc=(a*(star.infer()[0]@states[:,0,:])+b).tolist()
        push(word,dict(forecast=fc,relative_overlap=ratio))
        star.consume([word],y[-1:])
    for _ in range(17):
        word,note=star.design()
        push(word,note)
        star.consume([word],y[-1:])
    return dict(x=x,y=y,events=events,work=dict(roots=list(roots),steps=star.steps,
            scripts=len(MENU),scans=13,reciprocal=2,adaptive=17))


def simulated(spec,x):
    mode,p,f,c=spec
    p=np.array([0]+(p if mode else list(range(1,13))))
    f=np.array([0]+(f or [0]*12))
    c=np.array([0]+(c or [0]*12))
    u=np.zeros(len(x),int)
    latch=u.copy()
    z=[]
    for cmd in np.asarray(x).T:
        k,sensor=divmod(cmd,9)
        op=p[k]
        if mode<2:
            u=np.where(k==0,u,op)
        else:
            u=np.where(f[k]^latch,M[op,u],M[u,op])
            latch^=c[k]
        z.append(A[u,sensor])
    return np.asarray(z).T


def solve(x,y):
    if len(x)<15 or list(map(list,x[:13]))!=OPEN:
        return None,dict(fallback='missing scans')
    keys=[int(t)//9 for t in x[13] if t>=9]
    if len(keys)!=3 or keys[1]!=keys[2] or keys[0]==keys[1]:
        return None,dict(fallback='missing reciprocal')
    roots=keys[0],keys[1]
    if [int(t)//9 for t in x[14] if t>=9]!=[keys[1],keys[0],keys[0]]:
        return None,dict(fallback='missing reciprocal')
    a,b,p,_=commission(y)
    history=[]
    for _ in range(3):
        star=Posterior(p,roots,a,b)
        try:
            star.consume(x,y)
        except ValueError:
            return None,dict(fallback='nonstar')
        spec,mass=star.release()
        z=simulated(spec,x)
        a,b=sensor_fit(z,y,np.sign(a))
        history.append(dict(mode=spec[0],peak=mass,loss=float(np.square(z*a+b-y).sum())))
    return spec,dict(roots=list(roots),steps=3*star.steps,passes=history)
