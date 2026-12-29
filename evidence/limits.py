"""Judge-only decomposition of misspecification after simulation chooses a row."""
from belief_trial import *


def isolate(group):
    start=time.process_time()
    i=group['i']
    bank,axis=load(CACHE,ORIGIN,i)
    rows=[]
    for (x,y),old in zip(new_problems(i),group['rows']):
        row=old['selected']['conditional']
        q=Ask('product',record=True)
        p=F.Explore(axis,screen_once=True,inquire=q,force=(row,))
        h=host(x,y)
        art,tr,_=r.E.research_episode(bank,h,1,None,policy=p)
        _,_,z,u,_,programs,ops,prior=q.calls[0]
        loss,a,b=A.fit(torch.cat([z,u[:,[row]]],1),h.y,.03)
        prob=(prior.log().repeat(len(programs))-loss/max(.005,1.6*float(loss.min())/7)).softmax(0)
        pred=a*F.render(programs,x[56:],ops)+b
        mean=prob@pred
        scores=(pred-y[56:]).square().mean(1)
        actual=r.E.deploy(art,h,None,None,x[56:])
        err=float((actual-y[56:]).square().mean())
        assert abs(err-old['actual'])<2.e-5
        # For diagnosis only, use every held-out target to choose a single
        # post-refit option. Never use the minimum for policy learning.
        best=float(scores.min())
        v=float(prob@(pred-mean).square().mean(1))
        cost=float((mean-y[56:]).square().mean())
        approximate=float((actual-mean).square().mean())
        rows.append(dict(live=err,best=best,mean=cost,spread=v,compression=approximate,
                         mass_within_point_one=float(prob[scores<.1].sum()),forecast=old['forecast']))
    return dict(i=i,rows=rows,cpu=time.process_time()-start)


def read(rows):
    assert [b['i'] for b in rows]==list(range(16))
    out={'cpu':sum(b['cpu'] for b in rows)}
    for k,ix in [('all',slice(None)),('open',slice(0,2)),('restricted',slice(2,4))]:
        a={q:np.array([[z[q] for z in b['rows'][ix]] for b in rows]) for q in rows[0]['rows'][0]}
        a['reachable_gap']=a['live']-a['best']
        a['live_minus_mixture']=a['live']-a['mean']
        a['mixture_miscalibration']=a['mean']-a['spread']
        a['projection_residual']=a['live']-a['mean']-a['compression']
        a['posterior_minus_forecast']=a['compression']+a['spread']-a['forecast']
        out[k]={n:paired(v.mean(1)) for n,v in a.items()}
        out[k]['over_point_one']={n:int((a[n]>.1).sum()) for n in ['live','mean','best']}
    return out


if __name__=='__main__':
    if sys.argv[1]=='read':
        print(json.dumps(read([json.loads(l) for f in sys.argv[2:] for l in Path(f).read_text().splitlines()]),indent=1))
    else:
        for f in sys.argv[1:]:
            for line in Path(f).read_text().splitlines():
                print(json.dumps(isolate(json.loads(line)),separators=(',',':')),flush=True)
