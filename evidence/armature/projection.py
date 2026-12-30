"""Conventional search over products of rotations. Only the paid positions enter."""
from functools import lru_cache
from itertools import combinations,product
import numpy as np
from lab.graph import check
from work.route import digest,canonical

AXES=(1,-1,2,-2,3,-3)
PAIRS=tuple(combinations(range(6),2))
OPTIONS=tuple(product(AXES,PAIRS,(0,1)))
OPTIONS=OPTIONS+tuple((axis,(j,),play) for axis,j,play in product(AXES,range(6),(0,1)))
LOC={v:i for i,v in enumerate(OPTIONS)}


def tables():
    matrices=[]
    free=[]
    incidence=[]
    for axis,pair,play in OPTIONS:
        j=abs(axis)-1
        u,v=(j+1)%3,(j+2)%3
        free.append([u,v])
        sign=1 if axis>0 else -1
        r=np.zeros((3,3))
        r[j,j],r[v,u],r[u,v]=1,sign,-sign
        matrices.append([np.linalg.matrix_power(r,i) for i in range(4)])
        incidence.append([int(m in pair) for m in range(6)])
    return np.array(matrices),np.array(free),np.array(incidence,np.int8)


ROT,PERP,COUPLING=tables()


def rotations(words):
    n=len(words)
    x=np.array(words,int)
    check(x.ndim==2 and x.min()>=0 and x.max()<12)
    angle=np.zeros((len(OPTIONS),n),np.int8)
    previous=angle.copy()
    phases=[]
    backlash=np.array([p for _,_,p in OPTIONS],bool)[:,None]
    for col in x.T:
        delta=COUPLING[:,col%6]*np.where(col<6,1,-1)
        engage=backlash&(delta==-previous)
        angle=(angle+np.where(engage,0,delta))%4
        previous=np.where(delta,delta,previous)
        phases.append(angle)
    schedule=np.stack(phases,axis=2).reshape(len(OPTIONS),-1)
    return ROT[np.arange(len(OPTIONS))[:,None],schedule]


def decode(links):
    return tuple(LOC[a,tuple(d),p] for a,l,d,p in links)


def trace(R,links):
    # Components act on the distal point in their own local coordinates.
    x=np.zeros((R.shape[1],3))
    for index,(_,l,_,_) in reversed(list(zip(decode(links),links))):
        x=np.einsum('nij,nj->ni',R[index],x+np.asarray(l))
    return np.rint(x-sum(np.asarray(l) for a,l,d,p in links)).astype(int)


def displacement(rows):
    y=np.asarray([r[1] for r in rows],float)
    return (y[:,1:]-y[:,0:1]).reshape(-1,3)


def identity(n):
    return np.broadcast_to(np.eye(3),(n,3,3))


def increments(R,frame,candidates):
    nxt=frame@R[candidates]
    delta=nxt-frame
    # One axial component is invariant. Only two new columns can be
    # added to the span of endpoint displacements at a joint.
    X=np.take_along_axis(delta,PERP[candidates,None,None,:],axis=-1)
    return nxt,X.reshape(len(candidates),-1,2)


def extension(Q,X):
    if Q.shape[1]:
        X=X-Q@(Q.T@X)
    first=X[:,:,0]
    second=X[:,:,1]
    def normalize(a):
        n=np.linalg.norm(a,axis=1,keepdims=True)
        return np.divide(a,n,out=np.zeros_like(a),where=n>1.e-7)
    first=normalize(first)
    second=normalize(second-(first*second).sum(1,keepdims=True)*first)
    return np.stack([first,second],2)


def legal_pairs(prefix):
    # A proper prefix of a cycle is a set of paths, possibly disjoint.
    edges=[OPTIONS[k][1] for k in prefix]
    degree=[0]*6
    component=list(range(6))
    for a,b in edges:
        degree[a]+=1
        degree[b]+=1
        x,y=component[a],component[b]
        component=[x if z==y else z for z in component]
    return [pair for pair in PAIRS if pair not in edges and all(degree[j]<2 for j in pair)
            and (len(prefix)==5 or component[pair[0]]!=component[pair[1]])]


def eligible(prefix,allow_play):
    prev=abs(OPTIONS[prefix[-1]][0]) if prefix else 0
    count=sum(OPTIONS[j][2] for j in prefix)
    choices=[p for p in (0,1) if (not count and not p) or
             (allow_play and count+p<=3<=count+p+5-len(prefix))]
    return np.array([LOC[a,d,z] for a in AXES if abs(a)!=prev
                     for d in legal_pairs(prefix) for z in choices],int)


def coefficients(R,path):
    frame=identity(R.shape[1])
    cols=[]
    for i in path:
        nxt,X=increments(R,frame,np.array([i]))
        frame=nxt[0]
        cols.append(X[0])
    return np.column_stack(cols)


def integer_chain(path,values):
    # Project the fitted suffix sums onto realizable integer links.
    # Minimize squared coordinate error subject to bounded differences.
    n=len(path)
    target=np.zeros((n,3))
    mask=np.zeros_like(target)
    for j,i in enumerate(path):
        target[j,PERP[i]]=values[2*j:2*j+2]
        mask[j,PERP[i]]=1
    grid=np.arange(-4*n,4*n+1)
    transitions=grid[:,None]-grid[None,:]
    allowed=np.where(abs(transitions)<=4,transitions.astype(float)**2*1.e-8,np.inf)
    costs=np.where(grid[:,None]==0,0.,np.inf)+np.zeros((len(grid),3))
    back=[]
    for v,m in zip(target[::-1],mask[::-1]):
        scores=allowed[:,:,None]+costs[None,:,:]
        back.append(scores.argmin(1))
        costs=scores.min(1)+m*(grid[:,None]-v)**2
    s=costs.argmin(0)
    output=[]
    for i,step in zip(path,back[::-1]):
        nxt=step[s,np.arange(3)]
        a,d,b=OPTIONS[i]
        output.append([a,(grid[s]-grid[nxt]).tolist(),list(d),b])
        s=nxt
    check((grid[s]==0).all())
    return output


def search(rows,width=12,random=False):
    R=rotations([r[0] for r in rows])
    y=displacement(rows).ravel()
    can_reverse=any(a>=6 for x,z in rows for a in x)
    norm=float(y@y)
    beam=[((),identity(len(y)//3),np.empty((len(y),0)),0.)]
    rng=np.random.default_rng(185192)
    tested=0
    log=[]
    for depth in range(6):
        proposals=[]
        for prefix,frame,Q,explained in beam:
            options=eligible(prefix,can_reverse)
            if not len(options):
                continue
            frames,X=increments(R,frame,options)
            U=extension(Q,X)
            gains=((y@U)**2).sum(1)
            loss=np.maximum(0,norm-explained-gains)
            ranking=rng.random(len(options)) if random else loss
            for i in np.argsort(ranking,kind='stable')[:width]:
                path=prefix+(int(options[i]),)
                proposals.append((float(ranking[i]),path,frames[i].copy(),
                                  np.column_stack((Q,U[i])),float(explained+gains[i])))
            tested+=len(options)
        check(proposals)
        proposals.sort(key=lambda z:(z[0],z[1]))
        beam=[p[1:] for p in proposals[:width]]
        log.append(dict(tested=tested,paths=[k[0] for k in beam],
                        residual=[max(0.,norm-k[3]) for k in beam]))
    final=[]
    for path,_,_,score in beam:
        D=coefficients(R,path)
        v=np.linalg.lstsq(D,y,rcond=1.e-8)[0]
        check(abs(np.linalg.norm(D@v-y)**2-max(0.,norm-score))<1.e-4)
        out=integer_chain(path,v)
        error=int(np.sum((trace(R,out).ravel()-y)**2))
        final.append((error,path,out))
    loss,path,links=min(final,key=lambda t:(t[0],t[1]))
    return links,dict(tested=tested,steps=(len(OPTIONS)+tested+12*len(beam))*R.shape[1],
           levels=log,choice=path,error=loss,slate=digest(canonical([s[2] for s in final])),
           final=[z[2] for z in final])
