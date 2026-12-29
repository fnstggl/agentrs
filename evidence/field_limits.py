"""Exploratory decomposition of the short decisions. No training."""
import json,sys
import numpy as np
from field_match import load
from field_verify import recover,calc

def main(folder):
    _,data=load(folder)
    graphs=[json.load(open(f'field_{k}.json'))['live']['graph'] for k in range(5111,5116)]
    source=[]
    for index,(y,arm,life,mu,human,_) in enumerate(data):
        starts=[0,16,32,64,*range(96,321,32)]
        actions=[]
        ties=np.random.default_rng(92001+index).integers(2,size=(320,6))[:,0]
        for lo,hi in zip(starts,starts[1:]):
            p,sd=recover((arm[:lo],y[:lo]))
            actions.append(calc(p,sd,arm[lo:hi],y[lo:hi],np.ones_like(y[lo:hi]),graphs,ties[lo:hi]))
        model=np.concatenate(actions,axis=1).T
        use=life==1
        source.append((mu[use],arm[use],y[use],model[use],human[use,0]))
    mu,a,y,model,human=map(np.concatenate,zip(*source))
    assert len(mu)==4960
    # Exact prior support, treating rounded values as continuous Gaussian samples.
    # Endpoints, dependence from scheduling and counterbalancing are ignored.
    pairs=np.array([(x,z) for x in (40,60) for d in (4,8,12,20,30)
                    for z in (x+d,x-d)])
    pairs=np.vstack((pairs,pairs[:,::-1]))
    assert all(tuple(k) in set(map(tuple,pairs)) for k in np.unique(mu,axis=0))
    ll=-np.sum((pairs[:,a]-y)**2,axis=2)/(2*8**2)
    mass=np.exp(ll-ll.max(0));mass/=mass.sum(0)
    pr=mass.T@(pairs[:,1]>pairs[:,0])
    diff=mass.T@(pairs[:,1]-pairs[:,0])
    right=(mu[:,1]>mu[:,0]).astype(int)
    gap=np.abs(mu[:,1]-mu[:,0])
    even=a.sum(1)==2
    sample=model[:,5]
    assert np.all((sample[even]==(diff[even]>0))|(abs(diff[even])<1e-9))
    out={}
    for key,keep in {"all":gap>0,"balanced":even,"unequal":~even,"hard":gap<=8,
                     "easy":gap>=20,"middle":gap==12}.items():
        stats={"n":int(keep.sum()),"model_expected_max_accuracy":np.maximum(pr,1-pr)[keep].mean()}
        for name,b in [("sample",sample[:,None]),("live",model[:,:5]),("kg",model[:,6:]),
                       ("human",human[:,None]),("informed",(diff[:,None]>0).astype(int))]:
            err=(b!=right[:,None])
            e=(b!=(diff[:,None]>0))
            dev=(b!=sample[:,None])
            stats[name]=dict(accuracy=1-err[keep].mean(),regret=(err*gap[:,None])[keep].mean(),
                model_headroom=(e*np.abs(diff[:,None]))[keep].mean(),depart=dev[keep].mean(),
                corrected=(dev&~err)[keep].mean(),spoiled=(dev&err)[keep].mean())
        out[key]=stats
    print(json.dumps(out,indent=1))

if __name__=="__main__":main(sys.argv[1])
