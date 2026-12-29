"""Retrospective factorial diagnostics only. These use the grader.
No privileged output enters a deployment, practice or action policy.
"""
from imagined_study import *
from swm2.v3gpu.imagine import precise


def diagnostics(event,x,y):
    # Reconstruct hypothetical states from the production callback after
    # the only paid decision has been made.
    features,available,z,u,seen,programs,ops,prior=event
    pred,p,winner,_=params(event)
    loss,a,b=A.fit(z,seen,.03)
    gen=torch.Generator().manual_seed(772+8)
    offers=x[8:56]
    probes=torch.stack([v[torch.randperm(len(v),generator=gen)] for v in offers.T],1)
    proxy=F.render(programs,probes,ops)
    targets=F.render(programs,x[56:],ops)
    t=12
    src=torch.searchsorted(p.cumsum(0),(torch.arange(t)+.5)/t).clamp_max(len(p)-1)
    eps=torch.randn(t,generator=gen)*max(.03,(float(loss.min())/6)**.5)
    virtual=pred[src]+eps[:,None]
    lp=prior.log().repeat(len(programs))
    def outcomes(replies):
        c,s,d=precise(z,seen,u,replies,lp)
        return s[:,None]*proxy[c]+d[:,None],s[:,None]*targets[c]+d[:,None]
    got=outcomes(y[8:56])
    imagined=[outcomes(v) for v in virtual]
    proxy_pred=torch.stack([z[0] for z in imagined])
    actual_pred=torch.stack([z[1] for z in imagined])
    # Keep the synthetic program paired with the reply it predicted.
    # When replacing only replies, all hypotheses share the observed answer.
    proxy_truth=(a[src]*proxy[src]+b[src])[:,None,:]
    synthetic_truth=(a[src]*targets[src]+b[src])[:,None,:]
    real_truth=y[56:]
    def grade(pr,truth):
        return (pr-truth).square().mean(-1).reshape(-1,48).mean(0)
    costs={
        'simulated':grade(proxy_pred,proxy_truth),
        'inputs_only':grade(actual_pred,synthetic_truth),
        'true_replies':grade(got[0],proxy_truth),
        'true_replies_inputs':grade(got[1],synthetic_truth),
        'true_grades':grade(actual_pred,real_truth),
        'both':grade(got[1],real_truth)}
    return costs


def run_block(block,im):
    start=time.process_time()
    i=block['i']
    bank,axis=load(CACHE,ORIGIN,i)
    rows=[]
    for (x,y),original,previous in zip(recipients_fresh(i),block['rows'],im['rows']):
        record=Ask('variance',record=True)
        p=F.Explore(axis,screen_once=True,inquire=record)
        _,tr,_=r.E.research_episode(bank,host(x,y),1,None,policy=p)
        assert tr[0]['row']==original['controls']['variance']
        scores=diagnostics(record.calls[0],x,y)
        ids={k:int(val.argmin()) for k,val in scores.items()}
        match=bool(ids['simulated']==previous['picks']['gain'])
        real=torch.tensor(original['loss'])
        err=float((scores['both']-real).abs().max())
        rows.append(dict(ids=ids,err=err,matched=match))
    return dict(i=i,rows=rows,cpu=time.process_time()-start)


def contrasts(rows,ref):
    assert [q['i'] for q in rows]==list(range(16))
    pairs=[(u,v) for x,y in zip(rows,ref) for u,v in zip(x['rows'],y['rows'])]
    assert len(pairs)==64
    out=dict(cpu=sum(q['cpu'] for q in rows),max_error=max(q['err'] for q,_ in pairs),
             count_nontrivial=sum(q['err']>2e-5 for q,_ in pairs))
    costs={k:np.array([v['loss'][u['ids'][k]] for u,v in pairs]) for k in pairs[0][0]['ids']}
    for k,v in costs.items():
        out[k]=dict(loss=float(v.mean()),delta=paired((costs['simulated']-v).reshape(16,4).mean(1)),
                    vs_inputs=paired((costs['inputs_only']-v).reshape(16,4).mean(1)))
    return out


if __name__=='__main__':
    read=lambda k:[json.loads(l) for f in sorted(Path('evidence').glob(k+'_?.jsonl')) for l in f.read_text().splitlines()]
    ref,im=read('consequence'),read('imagined')
    assert len(ref)==len(im)==16
    if sys.argv[1]=='read':
        data=[json.loads(l) for l in Path(sys.argv[2]).read_text().splitlines()]
    else:
        for i in map(int,sys.argv[1:]):
            print(json.dumps(run_block(ref[i],im[i])),flush=True)
        sys.exit(0)
    print(json.dumps(dict(summary=contrasts(data,ref),data=data),indent=1))
