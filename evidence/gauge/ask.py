"""Choose and commit a whole sensor word. Only the buyer receives the new bits."""
from itertools import product
import sys
import numpy as np
from .action import TRAINED,POLICIES,load,predict
from .buyer import patterns,chance,initial,update,entropy
from .probe import TEMPLATES,learners,construct,describe
from .port import OPEN,history,price
from .records import read,archive,FIRST,digest,canonical,measure,require


def setup():
    p=np.stack([chance(t) for t in patterns()]).reshape(16,-1,8)
    outcomes=np.array(list(product(range(2),repeat=8)))
    joint=np.ones((16,p.shape[1],256))
    for i in range(8):
        joint*=np.where(outcomes[None,None,:,i],p[:,:,None,i],1-p[:,:,None,i])
    noise=entropy(p).sum(2)
    require(np.allclose(joint.sum(2),1),'distribution')
    return p,joint,noise,initial()


def exact(bank,j):
    p,joint,noise,(mass,cond)=bank
    w=(mass[:,:,None]*cond[j]).ravel()
    mixture=(w[None,None,:]@joint)[:,0,:]
    scores=-(mixture*np.log(mixture)).sum(1)-noise@w
    forecast=(w[None,None,:]@p)[:,0,:]
    return scores,forecast


def propose(x,y,models,policy,m,j):
    data,resp=np.asarray([x],np.int16),np.asarray([y],np.int8)
    bank=construct(models,data,resp)
    feat,forecast,variance=describe(data,resp,TEMPLATES[None,j],bank)
    values=variance[0] if m=='variance' else predict(policy,feat)[0]
    live=int(bank[-1][0])
    return values,forecast[0],dict(graph=bank[0][0,live].astype(int).tolist(),edit=live,
                    bank=digest(bank[0].tobytes()),ranking=digest(bank[3].tobytes()),
                    evidence=digest(feat.tobytes()),valid=int(bank[1].sum()))


def buy(m,g,reply):
    require(m in POLICIES,'method')
    setup_info={}
    if m=='joint':
        joint=setup()
    else:
        models=learners(g)
        policy=load(g,m) if m in TRAINED else None
        setup_info=dict(prior=models[1],selector=models[2][3],policy=policy[3] if policy else None)
    x,y,orders=[],[],[]
    for n in range(32):
        j=(n-2)%8 if n>=2 else 0
        info={}
        if n<6:
            a=10 if n>=2 else None
            w=OPEN[n].copy() if n<2 else TEMPLATES[j,a].tolist()
            point=[.5]*8
        else:
            if m=='joint':
                values,p=exact(joint,j)
                info['state']=digest(joint[3][0].tobytes()+joint[3][1].tobytes())
            else:
                values,p,info=propose(x,y,models,policy,m,j)
            a=int(np.argmax(values))
            w=TEMPLATES[j,a].tolist()
            point=p[a].tolist()
            info.update(values=values.tolist(),menu=digest(canonical(TEMPLATES[j].tolist())))
        message=dict(context=digest(canonical([x,y])),offer=a,word=w,prediction=point,detail=info)
        seal=digest(canonical(message))
        answer=reply(w.copy())
        if m=='joint':
            state=joint[3]
            p=chance([4+n]*8) if n<2 else joint[0][a].reshape(6,6,4,8)
            update(state,p,answer,j)
        orders.append(dict(message=message,seal=seal,reply=digest(canonical(answer))))
        x.append(w)
        y.append(answer)
    history(x,y,32)
    return dict(x=x,y=y,orders=orders,models=setup_info,prices={str(n):price(n) for n in (16,32)},
                sha=digest(canonical([x,y])))


def unit(m,g,k):
    from .host import device
    v,fee=measure(buy,m,g-FIRST,device(g,k))
    return dict(g=g,k=k,cost=fee,**v)


def replay(t,m):
    j=0
    def reply(w):
        nonlocal j
        require(w==t['x'][j],'chronology')
        j+=1
        return t['y'][j-1].copy()
    z,fee=measure(buy,m,t['g']-FIRST,reply)
    require(j==32 and all(t[k]==v for k,v in z.items()),'forecast')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],seal=digest(canonical(z)),actions=0,cost=fee)


if __name__=='__main__':
    for b in sys.argv[1:]:
        archive('tapes-'+b,lambda g,k:unit(b,g,k))
        items=read('tapes-'+b)
        archive('check-'+b,lambda g,k:replay(items[g,k],b))
