"""Retrospective diagnostic only. A goal-dependent maximum never chooses the graph."""
import sys
import numpy as np
from .records import require,read,archive,measure
from . import edits,credit,host


def inspect(t,z,v):
    require(t['sha']==z['sha']==v['sha'],'buyer')
    goals=host.goals(t['g'],t['k'])
    target=np.concatenate([y for x,y in goals])
    details={}
    for n,suffix in [(16,''),(32,'-cold')]:
        active=z['arms']['learned'+suffix]
        rows=np.array(active['spec'][1])[None,None]
        choices=np.vstack([edits.SINGLES,edits.PAIRS])
        if active['work']['direct']:
            choices=choices[:1]
        links=choices[None]
        raw=np.concatenate([edits.simulate(rows,links,np.array(x)[None])[0] for x,y in goals],1)
        for deadline in ([16,32] if n==16 else [32]):
            y=np.array(t['y'][:deadline])[None]
            reports=edits.simulate(rows,links,np.array(t['x'][:deadline])[None])
            heads=credit.calibration(reports,y)[0]
            hits=(((reports[0]+heads[:,None])%7)==y).sum(1)
            pred=(raw+heads[:,None])%7
            q=(pred==target).sum(1)
            proven={'learned','marginal','none','exchange','paid','random','early','middle',
                    'zero','cut','sham','restore','identity'}
            for m in sorted(proven):
                i=0 if m=='cut' else z['arms'][m+suffix]['work']['index']
                a=v['arms'][m+suffix][str(deadline)]
                require(a['head']==heads[i] and a['prediction']==pred[i].astype('u1').tobytes().hex()
                    and sum(a['strata'])==q[i],'selected deployment')
            eligible=np.arange(len(q))
            eligible=eligible[(eligible==0)|(eligible>30)]
            act=int(eligible[q[eligible].argmax()])
            agre=int(hits[eligible].max())
            ties=eligible[hits[eligible]==agre]
            details[str(deadline)+suffix]=dict(votes=q.tolist(),paid=hits.tolist(),heads=heads.tolist(),
                peak=act,attainable=int(q[act]),best_paid=agre,eligible=len(eligible),
                exact=int((hits[eligible]==deadline).sum()),paid_ceiling=int(q[ties].max()))
    return details


def unit(t,z,v):
    a,c=measure(inspect,t,z,v)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],cost=c,results=a)


if __name__=='__main__':
    for b in sys.argv[1:]:
        t,z,v=[read(p+b)for p in ('buy-','contact-','grade-contact-')]
        archive('coverage-'+b,lambda g,k:unit(t[g,k],z[g,k],v[g,k]))
