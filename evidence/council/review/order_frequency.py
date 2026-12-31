"""Any fixed transitive order without appeal has a known firing frequency."""
from math import log,sqrt
import json
import numpy as np
if __package__:
    from . import order_bounds as b, order_draws as d
else:
    import order_bounds as b, order_draws as d

N=131072
BLOCK=1024
SEED=84666330
REPEATS=4


def envelope(a,u):
    # A conservative lower bound on unexplained binary variance.
    return u*(1-u)-a/(1-a)*np.maximum(u,1-u)**2


def main():
    a=float(sum(map(b.target_weight,range(24))))
    rng=np.random.default_rng(SEED)
    values=np.zeros((2,2))
    ids=np.arange(24,dtype=np.int16)
    for _ in range(N//BLOCK):
        votes=rng.permuted(np.broadcast_to(ids,(BLOCK,3,24)),axis=2)
        G=d.relations(votes).sum(axis=1)>=2
        u=np.zeros((2,BLOCK))
        for i in range(REPEATS):
            subset=rng.permuted(np.broadcast_to(ids,(BLOCK,24)),axis=1)[:,:6]
            x=rng.integers(24,size=(BLOCK,25))
            y=subset[np.arange(BLOCK)[:,None],rng.integers(6,size=(BLOCK,25))]
            words=np.stack([x,y],axis=1)
            for appeal in (False,True):
                u[int(appeal)]+=d.outcomes(G,words,appeal).mean(1)/REPEATS
        values[:,0]+=u.sum(1)
        values[:,1]+=envelope(a,u).sum(1)
    # Use independent graphs as units. Include 12 earlier engineering
    # quantities plus these two loss bounds in the family.
    width=.25+a/(1-a)
    radius=width*d.SCALE*sqrt(log(28/.05)/(2*N))
    report=dict(seed=SEED,graphs=N,repeat_pairs=REPEATS,order_frequency=a,
                radius=radius,loss_scale=d.SCALE)
    for i,name in enumerate(('Leader','Appeal')):
        loss=values[i,1]*d.SCALE/N
        report[name]=dict(mean_frequency=values[i,0]/N,estimated_floor=loss,
                          Q_upper_at_radius=1-loss+radius)
    print(json.dumps(report,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
