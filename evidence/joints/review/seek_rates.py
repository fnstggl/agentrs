"""Post hoc one-step value of calibrating the two displayed rates."""
from functools import lru_cache
from pathlib import Path
import json
from math import fsum
import sys
import numpy as np
if __package__:
    from . import seek_math as m
else:
    import seek_math as m
s,h,require=m.s,m.h,m.require


@lru_cache(None)
def moments(n,hits,group):
    high,true=divmod(group,33)
    exponents=(n-hits-high+true,hits-true,high-true,true)
    require(min(exponents)>=0,'powers')
    values=[]
    for lo,hi in s.HEADS:
        weight=1
        for base,count in zip((20-lo,lo,20-hi,hi),exponents):
            weight*=base**count
        values.append([weight*k for k in (400,20*lo,20*hi,lo*lo,lo*hi,hi*hi)])
    return tuple(map(sum,zip(*values)))


def calibration(menu,prior,counts):
    # D=(F,H) are the two displayed reply probabilities. For any query
    # with predicate A, P(Y=1 | D,A)=F + A(H-F). One matrix multiply
    # yields E[Y] and E[D Y] for every query on the same evidence.
    n,ones,codes=counts
    classes,which=np.unique(codes,return_inverse=True)
    raw=np.asarray([moments(n,ones,int(v)) for v in classes],float)[which]
    weighted=raw*prior[m.INDEX,None]
    weighted/=weighted[:,0].sum()
    _,F,H,F2,FH,H2=weighted.T
    a,b,c,d,e=(x.sum() for x in (F,H,F2,FH,H2))
    proposed=menu.bits@np.column_stack((H-F,FH-F2,H2-FH))
    p=proposed[:,0]+a
    cov=proposed[:,1:]+np.asarray((c,d))-p[:,None]*np.asarray((a,b))
    gain=np.sum(cov*cov,axis=1)/(2*p*(1-p))
    risk=(c+e-a*a-b*b)/2
    require(np.min(gain)>=0 and np.max(gain)<=risk+1e-12,'variance')
    return p,gain,float(risk)


def inspect(folder,buyer,bank):
    training=json.loads((folder/'learning.json').read_bytes())
    tapes=h.read(folder,'tapes',buyer)
    summaries={k:{'3-16':[],'17-32':[]} for k in s.LAWS}
    raw=[]
    deviation=0.
    for (g,k),tape in tapes.items():
        x,y=h.check_tape(tape)
        prior=m.priors(training[g-s.GROUPS.start]['priors'])[m.ARMS.index(buyer)]
        data=tape['data']
        z=bank.bits[bank.encode(x)]
        for lo,hi in ((2,16),(16,32)):
            log=[]
            for j in range(lo,hi):
                p,gain,risk=calibration(bank,prior,m.sufficient(z[:j],y[:j]))
                ev=data['events'][j]
                selected=ev['index']
                maximum=int(np.round(gain,13).argmax())
                deviation=max(deviation,abs(float(p[selected])-ev['p']))
                # Report the actual supremum independently of the rounded
                # tie choice and count meaningful differences separately.
                log.append([selected,maximum,float(gain[selected]),float(gain.max()),risk])
            risk_end=calibration(bank,prior,m.sufficient(z[:hi],y[:hi]))[2]
            raw.append([g,k,hi,log,risk_end])
            totals=[fsum(v[j] for v in log) for j in (2,3)]
            summaries[k][f'{lo+1}-{hi}'].append([*totals,
               sum(b-a>1e-12 for _,_,a,b,_ in log),log[0][-1],risk_end])
    compact={}
    require(deviation<1e-12,'prefix forecast')
    for kind,details in summaries.items():
        compact[kind]={}
        for tag,rows in details.items():
            chosen,best,losses,start,end=zip(*rows)
            require(len(rows)==8,'pairing')
            n=112 if tag=='3-16' else 128
            compact[kind][tag]=dict(chosen=fsum(chosen)/n,best=fsum(best)/n,
                gap=(fsum(best)-fsum(chosen))/n,positive=sum(losses),opportunities=n,
                before=fsum(start)/8,after=fsum(end)/8,
                group_gap_sums=[b-a for a,b in zip(chosen,best)])
    return dict(log=s.sha(raw),opportunities=1200,forecasts=1200*bank.size,
                forecast_drift=deviation,by_law=compact)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('joints')
    menu=m.Menu()
    print(s.canonical({b:inspect(folder,b,menu) for b in sys.argv[2:] or m.ARMS}).decode())
