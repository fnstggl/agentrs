"""Train an acquisition policy by counterfactually purchasing each remaining label.
The branch teacher uses completed practice cases only. It approximates the
final refresh by holding the program set fixed for a single extra response.
"""
import sys,time,json
from pathlib import Path
from refine_study import F,A,host,r,np,torch,generator,paired,key
from swm2.v3gpu.questions import Ask
from fork_banks import load

TRAIN=6102000
CACHE='operation_cache'


def tasks(seed,i,test=False):
    f,g=generator(seed,i)
    rng=np.random.default_rng(seed+1800)
    t=rng.uniform(0,np.pi)
    axis=np.array([np.cos(t),np.sin(t)])
    for j in range(2):
        u=axis if j==0 else np.array([-axis[1],axis[0]])
        b=g(u*rng.choice([-1,1])*rng.uniform(.12,.48))
        r0=np.random.default_rng(seed+2351+j)
        a,m,c,d,e=r0.permutation(5)
        base=r0.uniform(-1,1,(152,5))
        ratio=r0.uniform(.45,1.35)*r0.choice([-1,1])
        offset=r0.uniform(-.25,.25)
        alpha=r0.choice([-1,1])*r0.uniform(.7,1.4)
        noise=r0.uniform(-.5,.5)+r0.normal(0,.03,152)
        # New missing direction at evaluation, two coordinates instead of one.
        for kind,count in [('open',48),('restricted',8)]:
            x=base.copy()
            permitted=r0.permutation(48)[:count]
            if kind=='restricted':
                mask=np.ones(56,bool)
                mask[8+permitted]=False
                z=x[:56]
                z[mask,e]=ratio*z[mask,a]+offset
                if test:
                    z[mask,e]+=.57*z[mask,c]
            h,l,p,q=x[:,[e,m,c,d]].T
            if test:
                signal=f(b(h,l),f(p,q)) if j==0 else b(f(h,l),b(p,q))
            else:
                signal=f(b(h,l),b(p,q)) if j==0 else b(f(h,l),f(p,q))
            yield kind,j,torch.tensor(x,dtype=torch.float32),torch.tensor(alpha*signal+noise,dtype=torch.float32),permitted.tolist()


@torch.no_grad()
def future(event,offered,queries,grade):
    x,available,z,u,y,programs,ops,prior=event
    n=len(y)+1
    indices=available.nonzero()[:,0]
    test=F.render(programs,queries,ops)
    out=[]
    for j in indices:
        zz=torch.cat([z,u[:,j,None]],1)
        yy=torch.cat([y,offered[j,None]])
        loss,a,b=A.fit(zz,yy,.03)
        temp=max(.005,1.6*float(loss.min())/(n-2))
        prob=(-loss/temp+prior.log().repeat(len(programs))).softmax(0)
        pred=a*u+b
        keep=available.clone()
        keep[j]=False
        risk=(pred[:,keep]-(prob@pred)[keep]).square().mean(1)
        s=int((risk+loss/n).argmin())
        out.append((a[s]*test[s]+b[s]-grade).square().mean())
    return x[indices],torch.stack(out)


def practice(i,out):
    t=time.process_time()
    bank,v=load(CACHE,TRAIN,i)
    data=[]
    for kind,j,x,y,perm in tasks(TRAIN+3000*i,i):
        q=Ask('variance',record=True)
        policy=F.Explore(v,carry=True,inquire=q)
        _,tr,stats=r.E.research_episode(bank,host(x,y),4,None,policy=policy)
        assert len(q.calls)==4 and stats['fits']==143200
        # All predictions and choices have been made before practice grading.
        for e in q.calls:
            data.append(future(e,y[8:56],x[56:],y[56:]))
    torch.save(data,Path(out)/f'practice_{i}.pt')
    n=sum(len(y) for _,y in data)
    return dict(i=i,cpu=time.process_time()-t,states=len(data),alternatives=n,fits=4*143200+4000*n)


def learn(path,indices,shuffle=False):
    rows=[item for i in indices for item in torch.load(Path(path)/f'practice_{i}.pt',weights_only=True)]
    rng=torch.Generator().manual_seed(1307)
    w=torch.zeros(rows[0][0].shape[1],requires_grad=True)
    opt=torch.optim.Adam([w],lr=.06)
    # Relative regret is capped so rare catastrophes cannot erase the other tasks.
    pack=[]
    for x,y in rows:
        if shuffle:
            y=y[torch.randperm(len(y),generator=rng)]
        scale=y.mean()+.01
        z=((y-y.min())/scale).clamp(max=4.)
        pack.append((x,z))
    X=torch.nn.utils.rnn.pad_sequence([x for x,y in pack],batch_first=True)
    Y=torch.nn.utils.rnn.pad_sequence([y for x,y in pack],batch_first=True,padding_value=-1)
    for _ in range(180):
        p=(X@w).masked_fill(Y<0,-torch.inf).softmax(1)
        cost=(p*Y).sum(1).mean()+.002*w.square().sum()
        opt.zero_grad()
        cost.backward()
        opt.step()
    return w.detach()


if __name__=='__main__':
    Path(sys.argv[1]).mkdir(exist_ok=True)
    for i in map(int,sys.argv[2:]):
        print(json.dumps(practice(i,sys.argv[1])),flush=True)
