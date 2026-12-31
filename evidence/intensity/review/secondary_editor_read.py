"""Reconstruct conditional edits from the supplied noisy prefix and a verified prior."""
import json
import numpy as np
from intensity.review import intensity_math as m, intensity_grade_read as grade

check=m.check
ZERO=[0,0,[0]*12]
ATOMS=[(0,0)]+[(kind,d) for kind in (1,2,3) for d in range(1,5)]


def digest(*arrays):
    return m.sha(b''.join(np.asarray(a,dtype='<f8').tobytes() for a in arrays))


def checkpoint(path,g):
    d=json.loads((path/str(g)/'1000.json').read_bytes())
    check(d['g']==g and d['n']==1000,'checkpoint')
    theta=[np.array(t) for t in d['src']['true'][0]]
    check([t.shape for t in theta]==[(18,32),(32,),(32,1)] and
          digest(*theta)==d['logs'][-1]['mode']['true']['weights'],'network')
    return theta


def regressors(x,kinds):
    now=m.CHARS[x].astype(float)
    basis=[]
    for k,d in kinds:
        if d:
            lag=np.pad(now[:,:-d],((0,0),(d,0),(0,0)))
        else:
            lag=np.zeros_like(now)
        primary=now+lag*{0:0,1:0,2:-1,3:1}[k]
        basis.append((primary,lag if k==1 else np.zeros_like(lag)))
    a,b=np.asarray(basis).reshape(len(kinds),2,-1,12).transpose(1,0,2,3)
    return a,b


def centered(a):
    return a-a.mean(axis=-1,keepdims=True)


def relaxation(a,b,target):
    # Maximal eigenvector, then seven damped linearizations, one per operator.
    sign=1 if target.mean()>=target[:15].mean() else -1
    signal=sign*centered(target)
    y=signal[None,:,None]/len(target)
    gram=a.transpose(0,2,1)@(a*y)+b.transpose(0,2,1)@(b*y)
    vectors=np.linalg.eigh(gram)[1][:,:,-1:]*15.
    penalty=np.full(len(a),.09)
    for _ in range(7):
        p=a@vectors
        q=b@vectors
        r=centered((p*p+q*q)[:,:,0])-signal
        j=(p*a+q*b)*2
        j-=j.mean(1,keepdims=True)
        jt=j.transpose(0,2,1)
        normal=jt@j
        ridge=30+penalty*(normal.trace(axis1=1,axis2=2)/12)
        k=np.arange(12)
        normal[:,k,k]+=ridge[:,None]
        proposed=(vectors-np.linalg.solve(normal,jt@r[:,:,None])).clip(-10,10)
        fresh=centered(((a@proposed)**2+(b@proposed)**2)[:,:,0])-signal
        better=np.square(fresh).sum(-1)<np.square(r).sum(-1)
        vectors[better]=proposed[better]
        penalty=np.clip(penalty*np.where(better,.4,5.),.0001,10.)
    return vectors[:,:,0]


def moves(w):
    raw=w[:,None,:]*np.linspace(.78,1.24,9)[None,:,None]
    base=np.rint(raw).clip(-8,8)
    closest=np.square(raw-base).sum(2).argmin(1)
    center=base[np.arange(len(w)),closest,None,:]
    shifts=np.vstack((np.eye(12),-np.eye(12)))
    return np.concatenate((base,(center+shifts).clip(-8,8)),1)


def descriptors(a,b,target,w,actions):
    count=len(target)
    cols=actions.transpose(0,2,1)
    x=(a@cols)**2+(b@cols)**2
    mu=x.mean(1)
    x-=mu[:,None]
    norm=(x*x).sum(1)
    y=centered(target)
    slopes=np.einsum('mtj,t->mj',x,y)/np.maximum(1e-10,norm)
    intercept=target.mean()-slopes*mu
    residual=y[None,:,None]-x*slopes[:,None,:]
    risk=np.square(residual).mean(1)/25600
    score=np.log1p(risk)
    gap=actions*np.sqrt(np.abs(slopes))[:,:,None]-w[:,None,:]
    features=[score,score-score.min(),score-score.min(axis=1,keepdims=True),
              (np.abs(residual)/160).mean(1),(np.abs(residual)<=160).mean(1),
              np.abs(slopes),np.abs(intercept)/240,np.sqrt(norm/count)/640,mu/640,
              np.abs(actions).max(2)/8,np.square(actions).mean(2)/32,
              (actions==0).mean(2),(np.abs(actions)==8).mean(2),
              np.square(gap).mean(2),np.abs(gap).max(2),(np.abs(gap)>.5).mean(2),
              np.full_like(score,np.sqrt(np.square(y).mean())/640),
              np.full_like(score,np.sqrt(128/count))]
    return np.stack(features,-1).clip(-10,10),risk


def proposal(x,y,old,params,atoms):
    a,b=regressors(x,atoms)
    w=relaxation(a,b,y)
    options=moves(w)
    desc,loss=descriptors(a,b,y,w,options)
    all_features=desc.reshape(-1,18)
    risks=loss.flatten()
    codes=np.column_stack([np.repeat(atoms,33,axis=0),options.reshape(-1,12)]).astype(int)
    key=tuple(old[:2])
    if key in atoms:
        i=atoms.index(key)
        z=w[i:i+1].copy()
        if z[0]@old[2]<0:
            z*=-1
        row,cost=descriptors(a[i:i+1],b[i:i+1],y,z,np.array(old[2]).reshape(1,1,12))
        current=row[0,0]
        current[1]=current[0]-desc[...,0].min()
        current[2]=current[0]-desc[i,:,0].min()
        codes=np.vstack([codes,[*old[:2],*old[2]]])
        risks=np.r_[risks,cost[0,0]]
        all_features=np.vstack([all_features,current])
    # First representative modulo sign, without sorting the rows.
    keep={}
    for i,action in enumerate(codes):
        coeff=tuple(action[2:])
        representative=(*action[:2],min(coeff,tuple(-v for v in coeff)))
        keep.setdefault(representative,i)
    raw=len(codes)
    take=list(keep.values())
    f=all_features[take]
    codes=codes[take]
    risks=risks[take]
    mat,bias,vector=params
    scores=(np.tanh(f@mat+bias)@vector).ravel()
    j,l=int(np.argmin(scores)),int(np.argmin(risks))
    def spec(i):
        k,d,*u=codes[i].tolist()
        return [k,d,u]
    return dict(inputs=digest(y),offers=digest(codes,f,risks),scores=digest(scores),
                choice=j,sp=spec(j),score=float(scores[j]),risk=float(risks[j]),
                rank=int(np.count_nonzero(risks<risks[j])),raw=raw,unique=len(take),
                least=l,best=spec(l),low=float(risks[l]))


def fit(f,y,stats):
    result=grade.refit(f,y,stats)[0]
    # The search stores path columns contiguously, unlike deployment rows.
    error=np.asfortranarray(grade.matrix(f))@result['h']-np.ravel(y)
    result['sse']=float(error@error)
    return result


def solve(x,y,params,stats,message=None,start=None):
    check(not message or len(message)==2 and all(type(z) is int and 0<=z<13 for z in message),'message')
    state=list(start) if start else [ZERO,ZERO]
    path=[]
    columns=np.asarray(x)
    for side in (0,1)*3:
        f=m.emissions(state,columns)
        before=fit(f,y,stats)
        partner=1-side
        residual=np.ravel(y)-before['h'][partner+1]*f[...,partner].ravel()
        atoms=[ATOMS[message[side]]] if message else ATOMS
        info=proposal(columns,residual,state[side],params,atoms)
        path.append(dict(info,side=side,before=before))
        state[side]=info['sp']
    base=fit(m.emissions(m.BASE,columns),y,stats)['sse']
    proposed=fit(m.emissions(state,columns),y,stats)['sse']
    drop=bool(base<=proposed+24*np.log(np.size(y))*160**2)
    trace=dict(base=base,updated=proposed,keep=drop,path=path,read=m.sha([x,y]),proposal=state)
    return (m.BASE if drop else state),trace
