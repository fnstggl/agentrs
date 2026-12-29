"""Privileged diagnostic. Does reweighting hypotheses after a factual reply help?

This sees every candidate reply for grading. It cannot be used as an action
policy. Evaluator inputs and labels are excluded from the score calculation.
"""
from imagined_study import *


def condition(event,offers,answers):
    _,_,z,u,seen,programs,ops,prior=event
    gen=torch.Generator().manual_seed(772+8)
    probes=torch.stack([v[torch.randperm(len(v),generator=gen)] for v in offers.T],1)
    view=F.render(programs,probes,ops)
    lp=prior.log().repeat(len(programs))
    old,a0,b0=A.fit(z,seen,.03)
    first=(-old/max(.005,1.6*float(old.min())/6)+lp).softmax(0)
    v0=a0*view+b0
    w=params(event)[2]
    src=torch.searchsorted(first.cumsum(0),(torch.arange(12)+.5)/12).clamp_max(len(first)-1)
    values=[]
    for j,reply in enumerate(answers):
        loss,a,b=A.fit(torch.cat([z,u[:,j,None]],1),torch.cat([seen,reply[None]]),.03)
        temp=max(.005,1.6*float(loss.min())/7)
        p=(-loss/temp+lp).softmax(0)
        pred=a*u+b
        risk=(pred-p@pred)[:,torch.arange(48)!=j].square().mean(1)
        s=int((risk+loss/9).argmin())
        fitted=a*view+b
        def squared(truth):
            return (truth-fitted[s]).square().mean(1)
        after=squared(fitted)
        before=(fitted-v0[w]).square().mean(1)
        values.append(torch.stack([squared(v0[src]).mean(),first@squared(v0),
                                  p@squared(v0),p@after,p@(after-before)]))
    return torch.stack(values).argmin(0).tolist()


def check(ref,expected):
    tic=time.process_time()
    i=ref['i']
    bank,axis=load(CACHE,ORIGIN,i)
    decisions=[]
    for (x,y),old in zip(recipients_fresh(i),expected['rows']):
        hook=Ask('variance',record=True)
        _,tr,_=r.E.research_episode(bank,host(x,y),1,None,policy=F.Explore(axis,screen_once=True,inquire=hook))
        actions=condition(hook.calls[0],x[8:56],y[8:56])
        assert actions[0]==old['ids']['true_replies']
        decisions.append(actions)
    return dict(i=i,decisions=decisions,cpu=time.process_time()-tic)


def analyze(d,ref):
    assert [b['i'] for b in d]==list(range(16))
    rows=[(x,y) for u,v in zip(d,ref) for x,y in zip(u['decisions'],v['rows'])]
    assert len(rows)==64
    out=dict(cpu=sum(r['cpu'] for r in d))
    L=np.array([[y['loss'][j] for j in x] for x,y in rows])
    for i,name in enumerate(('sample','full_prior','reweight','refit','improvement')):
        out[name]=dict(loss=float(L[:,i].mean()),vs_prior=paired((L[:,1]-L[:,i]).reshape(16,4).mean(1)),
                       vs_reweight=paired((L[:,2]-L[:,i]).reshape(16,4).mean(1)))
    return out


if __name__=='__main__':
    refs=[json.loads(l) for p in sorted(Path('evidence').glob('consequence_?.jsonl')) for l in p.read_text().splitlines()]
    precise=json.loads(Path('evidence/imagined_precise.json').read_text())['data']
    records=[check(a,b) for a,b in zip(refs,precise)]
    print(json.dumps(dict(summary=analyze(records,refs),records=records),indent=1))
