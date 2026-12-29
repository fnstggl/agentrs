"""Second calculation of the short-horizon endpoint from raw records.
No imported campaign code. Replay every fitted live expression, check per
participant, and run an exploratory within-game masking study.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.special import softmax

axis=np.arange(0,101,5.)
i,j=np.indices((21,21))
u,v=axis[i],axis[j]


def recover(first):
    """Reimplement the mixing measure using explicit 2d normal likelihood products."""
    ids,y=first
    if not len(y):
        return np.ones((21,21))/441,12.
    sq=0.
    l=[]
    for k in range(2):
        n=(ids==k).sum(1)
        m=((ids==k)*y).sum(1)/n
        sq+=np.sum(((ids==k)*(y-m[:,None]))**2)
        l.append(n[:,None]*(m[:,None]-axis)**2)
    sigma=np.clip(np.sqrt(sq/(2*len(y))),2,35)
    ll=-(l[0][:,:,None]+l[1][:,None,:])/(2*sigma**2)
    w=np.ones((21,21))/441
    for _ in range(32):
        counts=softmax(ll+np.log(w),axis=(1,2)).sum(0)
        w=(counts+counts.T+4/441)/(2*len(y)+4)
    w[w<=1/441]=0
    assert w.sum()>0
    return .98*w/w.sum()+.02/441,sigma


def expr(node,z):
    if isinstance(node,int):return z[node]
    a,b=expr(node[1],z),expr(node[2],z)
    return np.clip({"add":np.add,"mul":np.multiply,"sub":np.subtract,
                    "min":np.minimum,"max":np.maximum,"div":lambda a,b:a/(.2+abs(b))}[node[0]](a,b),-50,50)


def calc(prior,sd,act,y,mask,graphs,tie):
    xs,ys=act==0,act==1
    counts=np.stack([(mask*xs).sum(1),(mask*ys).sum(1)],axis=1)
    x=np.stack([(mask*xs*y).sum(1),(mask*ys*y).sum(1)],axis=1)/counts
    lo,hi=(x[:,k,None,None] for k in range(2))
    probs=softmax(np.log(prior)-((u-lo)**2*counts[:,0,None,None]+(v-hi)**2*
                  counts[:,1,None,None])/(2*sd**2),axis=(1,2))
    def expected(val):
        return (probs*val).sum((1,2))
    def channels(a,b,k):
        mu=expected(a)
        d=expected(a-b)
        du=a-mu[:,None,None]
        cnt=counts[:,k]
        return [mu/100,d/sd,expected(np.sign(a-b)),expected(np.maximum(a-b,0))/sd,
                np.sqrt(expected(du**2))/sd,expected(du*(a-b))/sd**2,
                cnt/4,cnt**(-.5),x[:,k]/100,0.,1.]
    p,q=channels(u,v,0),channels(v,u,1)
    decide=lambda d:np.where(abs(d)<1e-9,tie,(d<0).astype(int))
    return np.stack([decide(expr(g,p)-expr(g,q)) for g in graphs]+
                    [decide(x[:,0]-x[:,1]),decide(p[1]*sd)])


def verify(folder):
    full=Path(folder)/"allHorizonData_cut.csv"
    if not full.exists():full=Path(folder)/"audit.csv"
    with full.open() as f:
        src=list(csv.DictReader(f))
    logs=[json.loads(l) for l in Path("field_human.jsonl").read_text().splitlines()]
    graphs=[json.loads(Path(f"field_{k}.json").read_text())["live"]["graph"] for k in range(5111,5116)]
    curves=[]
    for person in range(31):
        rows=sorted((r for r in src if int(r['subjectNumber'])==person+1),key=lambda r:int(r["game"]))
        short=np.array([int(r['gameLength'])==5 for r in rows])
        mat=lambda keys:np.array([[float(r[k]) for k in keys] for r in rows])
        arm=mat(["c1","c2","c3","c4"]).astype(int)-1
        y=mat(["r1","r2","r3","r4"])
        means=mat(["m1","m2"])
        right=means.argmax(1)
        human=mat(["c5"]).astype(int).ravel()-1
        tie=np.random.default_rng(92001+person).integers(2,size=(320,6))[:,0]
        starts=[0,16,32,64,*range(96,321,32)]
        first=np.stack([np.argmax(arm==j,axis=1) for j in range(2)],axis=1)
        indices=np.arange(4)
        two=(indices[None,None,:]==first[:,:,None]).any(1)
        masks=[two,two|(indices[None,:]==np.argmax(~two,axis=1)[:,None]),np.ones_like(two)]
        panel=[]
        for mask in masks:
            pieces=[]
            for a,b in zip(starts,starts[1:]):
                prior,sd=recover((arm[:a],y[:a]))
                pieces.append(calc(prior,sd,arm[a:b],y[a:b],mask[a:b],graphs,tie[a:b]))
            answer=np.concatenate(pieces,axis=1)
            answer=np.vstack((answer,human))
            ok=(answer[:,short]==right[short]).mean(1)
            regret=((answer[:,short]!=right[short])*np.abs(means[short,0]-means[short,1])).mean(1)
            panel.append(np.stack([ok,regret]))
        for j,m in enumerate(("short","regret")):
            orig=np.concatenate([logs[person][k][m] for k in ("live","sample","kg","human")])
            np.testing.assert_allclose(orig,panel[-1][j],atol=1e-12,rtol=0)
        curves.append(panel)
    a=np.array(curves)
    out={"verified":len(curves),"order":["five discovered programs","sample","joint","human at four"],"points":[]}
    for i in range(3):
        v=a[:,i,0,:5]-a[:,i,0,-1,None]
        gen=np.random.default_rng(28711)
        samples=v[gen.integers(31,size=(10000,31))].mean(1)
        delta=np.take_along_axis(samples,gen.integers(5,size=samples.shape),axis=1).mean(1)
        out["points"].append(dict(k=i+2,accuracy=a[:,i,0].mean(0).tolist(),
            regret=a[:,i,1].mean(0).tolist(),gain_vs_four_human=[v.mean(),*np.quantile(delta,[.025,.975])]))
    return out

if __name__=="__main__":
    print(json.dumps(verify(sys.argv[1]),indent=1))
