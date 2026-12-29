"""Locate disagreements between algebraically equivalent discrete selectors."""
from imagined_precise import *
from swm2.v3gpu.imagine import revision


def locate(i,j):
    bank,axis=load(CACHE,ORIGIN,i)
    x,y=list(recipients_fresh(i))[j]
    h=Ask('variance',record=True)
    r.E.research_episode(bank,host(x,y),1,None,policy=F.Explore(axis,screen_once=True,inquire=h))
    _,_,z,u,seen,programs,ops,prior=h.calls[0]
    lp=prior.log().repeat(len(programs))
    out=y[8:56]
    fast=revision(z,seen,u,torch.arange(48),out,lp)[0]
    orig=precise(z,seen,u,out,lp)[0]
    double=revision(z.double(),seen.double(),u.double(),torch.arange(48),out.double(),lp.double())[0]
    test=F.render(programs,x[56:],ops)
    rows=[]
    for action in (orig!=fast).nonzero()[:,0].tolist():
        yy=torch.cat([seen,out[action,None]])
        zz=torch.cat([z,u[:,action,None]],1)
        loss,a,b=A.fit(zz,yy,.03)
        temp=max(.005,1.6*float(loss.min())/7)
        pred=a*u+b
        keep=torch.arange(48)!=action
        p=(-loss/temp+lp).softmax(0)
        cost=(pred-p@pred)[:,keep].square().mean(1)+loss/9
        grade=(a*test+b-y[56:]).square().mean(1)
        m,n=int(orig[action]),int(fast[action])
        rows.append(dict(offer=action,original=m,compressed=n,double=int(double[action]),
                         winning_margin=float(cost[n]-cost[m]),loss_gap=float(grade[n]-grade[m])))
    return dict(i=i,j=j,changes=rows)


if __name__=='__main__':
    data=json.loads(Path('evidence/imagined_factors.json').read_text())['data']
    t=time.process_time()
    out=[locate(b['i'],j) for b in data for j,r in enumerate(b['rows']) if r['err']>2.e-5]
    print(json.dumps(dict(cpu=time.process_time()-t,mismatches=out),indent=1))
