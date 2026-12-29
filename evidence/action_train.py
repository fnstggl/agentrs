"""Counterfactual practice for the first acquisition with the evidence updater held fixed."""
from credit_trial import *
from swm2.v3gpu import action_credit as AC


class Archive:
    uses_reweighted_predictions=True
    def __init__(self):
        self.score=credit.EvidenceRule(weights())

    def update(self,z,y,a,b,pred,loss,lp):
        if len(y)==8:
            self.lp=lp.clone()
        return self.score(z,y,a,b,pred,loss,lp)

    def __call__(self,X,y,offers,available,pred,prob,winner,loss,z,u,programs,ops,prior):
        self.features=AC.view(X,y,offers,available,pred,prob,winner,loss,z,u)
        self.support=z,u,y,programs,ops
        return self.features[:,0]

    def judge(self,x,y):
        z,u,seen,programs,ops=self.support
        q=F.render(programs,x[56:],ops)
        costs=[]
        for i in range(48):
            values=torch.cat((z,u[:,i:i+1]),1)
            target=torch.cat((seen,y[8+i:9+i]))
            loss,a,b=A.fit(values,target,.03)
            p=self.score(values,target,a,b,a*u+b,loss,self.lp).softmax(0)
            ids=torch.searchsorted(p.cumsum(0),(torch.arange(8)+.5)/8).clamp(max=len(p)-1)
            est=(a[ids]*q[ids]+b[ids]).mean(0)
            costs.append(float((est-y[56:]).square().mean()))
        return costs


def practice(i):
    t=time.process_time()
    bank,axis=load(CACHE,ORIGIN_ALLOC,i)
    tasks,targets,_=worlds(ORIGIN_ALLOC,i)
    mem=Motifs.empty()
    for x,y in tasks:
        mem,_=mem.observe(bank,x,y)
    cases=[]
    for x,y in targets:
        q=Archive()
        p=F.Explore(axis,carry=True,routing=Repair(mem,True),exporter=Quantiles(),
                    inquire=q,evidence_rule=q.update,final_refresh=False)
        h=host(x,y)
        obj,tr,s=r.E.research_episode(bank,h,1,None,policy=p)
        score=grade((obj,tr,s),h,x,y)
        cost=q.judge(x,y)
        assert s['fits']==140096 and abs(cost[tr[0]['row']]-score['loss'][-1])<.00001
        cases.append(dict(x=q.features.tolist(),loss=cost))
    return dict(i=i,cases=cases,cpu=time.process_time()-t)


def train(groups):
    t=time.process_time()
    assert [h['i'] for h in groups]==list(range(16))
    X,Y=[torch.tensor([[c[k] for c in h['cases']] for h in groups]).flatten(0,1) for k in ('x','loss')]
    assert X.shape==(64,48,12) and Y.shape==(64,48)
    assert torch.isfinite(X).all() and torch.isfinite(Y).all()
    def summarize(ids):
        return float(Y.gather(1,ids[:,None]).mean())
    all_ids=torch.arange(64)
    def learn(data):
        w=AC.fit(X,data)
        insample=(X@torch.tensor(w)).argmax(1)
        folds=[]
        for i in range(16):
            train=all_ids//4!=i
            v=AC.fit(X[train],data[train])
            folds.append((X[~train]@torch.tensor(v)).argmax(1))
        return dict(policy=w,inside=summarize(insample),outside=summarize(torch.cat(folds)))
    g=torch.Generator().manual_seed(57433)
    wrong=Y.gather(1,torch.rand(Y.shape,generator=g).argsort(1))
    return dict(correct=learn(Y),shuffled=learn(wrong),product=summarize(X[:,:,0].argmax(1)),
                variance=summarize(X[:,:,2].argmax(1)),random=float(Y.mean()),best=float(Y.amin(1).mean()),
                cpu_train=time.process_time()-t,cpu_research=sum(h['cpu'] for h in groups))


if __name__=='__main__':
    if sys.argv[1]=='fit':
        groups=[json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
        print(json.dumps(train(groups),indent=1,allow_nan=False))
    else:
        for i in map(int,sys.argv[1:]):
            print(json.dumps(practice(i),separators=(',',':'),allow_nan=False),flush=True)
