"""Retrospective diagnosis only. No policy may read these targets or outputs."""
from allocate_live import *
from audit_allocate import read,stat
from motif_judge import judge,CV,E


def inspect_group(h):
    t=time.process_time()
    bank,axis=load(CACHE,ORIGIN_ALLOC,h['i'])
    _,targets,_=worlds(ORIGIN_ALLOC,h['i'])
    delta,prior=F.edits(F.Explore(axis))
    def nest(z):
        return z if type(z) is int else (z[0],nest(z[1]),nest(z[2]))
    rows=[]
    for (tree,x,y,latent),(u,v),rec in zip(judge(h['i'],ORIGIN_ALLOC),targets,h['rows']):
        assert torch.equal(x,u) and torch.equal(y,v)
        ref=rec.get('extension',rec)
        ids=list(range(8))+[8+j for j in ref['ids']]
        progs=[F.C.Program(nest(tree),CV.signs(bank,b),.03) for b in range(4)]
        readings=F.render(progs,x,E.move(bank[1],delta))
        fit,a,b=A.fit(readings[:,ids],y[ids],.03)
        estimate=a*readings[:,56:]+b
        assert estimate.shape==(500,96)
        w=(-fit/max(.005,1.6*float(fit.min())/10)+prior.log().repeat(4)).softmax(0)
        pick=torch.searchsorted(w.cumsum(0),(torch.arange(8)+.5)/8).clamp(max=len(fit)-1)
        # Best on grading set is a diagnostic of coverage, never a deployable estimate.
        best=float((estimate-y[56:]).square().mean(1).min())
        given=float((estimate[pick].mean(0)-y[56:]).square().mean())
        _,a,b=A.fit(latent[ids],y[ids],.03)
        exact=float((a*latent[56:]+b-y[56:]).square().mean())
        rows.append(dict(original=ref['loss'][-1],given=given,best_single=best,exact=exact))
    assert len(rows)==4
    return dict(i=h['i'],rows=rows,cpu=time.process_time()-t)


if __name__=='__main__':
    records=[inspect_group(h) for h in read([BASE/'allocate.jsonl'])]
    assert [h['i'] for h in records]==list(range(16))
    a={k:np.array([[r[k] for r in h['rows']] for h in records]) for k in records[0]['rows'][0]}
    print(json.dumps(dict(mean={k:float(v.mean()) for k,v in a.items()},
                          gain=stat((a['original']-a['given']).mean(1)),
                          cpu=sum(r['cpu'] for r in records),data=records),allow_nan=False,indent=1))
