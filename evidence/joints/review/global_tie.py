"""Post hoc diagnosis of the auxiliary prior-only tie found by global_check."""
import numpy as np
from aliases.review.reference import check,canonical
if __package__:
    from . import global_check as v
else:
    import global_check as v


def run():
    ix=v.KEYS.index((340205,'Mesh'))
    order=v.load('tapes-challenge')[ix]
    result=v.load('fit-challenge')[ix]['arms']['challenge']['16']['info']
    x,y=v.paid_history(order)
    x,y=x[:16],y[:16]
    z=v.render(v.pack(x))
    # Preserve the original batch of eighty decision columns.
    q=[]
    for item in v.load('tapes-challenge'):
        a,b=v.paid_history(item)
        for n in (16,32):
            q.append(v.priors(v.render(v.pack(a[:n])),b[:n]))

    words=v.scenarios()
    v.expansion(words)
    table=v.render(words)
    pred,second=v.integrate(table,np.stack(q))
    winner,risk=v.costs(x,y,pred[2*ix],second[2*ix])
    check(winner==result['best']['id'],'full selection')
    prior=risk[v.IDS]
    keep=np.flatnonzero(prior<=prior.min()+1.e-12)
    indices=v.IDS[keep]
    head=v.calibrated(z[:,keep],y)
    direct=head[np.arange(len(indices)),table[:,keep]]
    direct_error=np.square(direct-pred[2*ix,:,None]).mean(axis=0)
    check(result['prior']['id'] in indices,'near tie')
    return dict(observed_prior=result['prior']['id'],observed_global=winner,
                alternative_prior=int(v.IDS[prior.argmin()]),tied=indices.tolist(),
                maximum_reordered_difference=float(np.ptp(prior[keep])),
                maximum_direct_difference=float(np.ptp(direct_error)),
                maximum_prediction_difference=float(np.ptp(direct,axis=1).max()),
                distinct_paid=len({a.tobytes() for a in z[:,keep].T}))


if __name__=='__main__':
    print(canonical(run()).decode())
