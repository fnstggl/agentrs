"""Cross-check the conventional posterior, gain marginals and rejection logic."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
if __package__:
    from . import read_math as m,read_fit as f,read_active as a
else:
    import read_math as m,read_fit as f,read_active as a
check=m.check


def close(x,y):
    return np.allclose(x,y,rtol=1e-8,atol=1e-150)


def check_pure(x,y,record,cnt):
    """Exact factorization by job type. Roundoff only at ordinary float64."""
    structural,static,_=a.sufficient(x,y)
    u=static[-1].copy()
    u[1:]/=26.
    w=structural[-1].copy()
    w[:,0,1:3]=0.
    site=w.sum(2)
    p=w/site[:,:,None]
    prior=site.prod(1)/(2*4**12)
    den=u.sum()+prior.sum()
    cases=np.r_[u[0],u[1:].sum(),prior]/den
    orientation=(u.sum(0)+prior@p[:,0,[3,0]])/den
    gain=np.einsum('h,hjg->jg',prior/prior.sum(),p[:,1:])
    check(close([record['mass'][k] for k in m.LAWS],cases)
          and close(record['orientation'],orientation)
          and close(record['effective'],gain),'factored posterior')
    latent=prior*p.max(2).prod(1)
    peak=max(latent.max(),u.max())/den
    check(close(peak,record['map']['weight']),'factored peak')
    cnt.update(exact_posterior=1,exact_marginals=12)


def around(x,y,record):
    """Verify all static odds and all one-site perturbations of the recorded MAP."""
    c=record['map']
    spec=c['spec']
    k,loads,writes,read=spec
    m.valid(spec)
    old=np.array([m.products(m.trajectory([i,[],[],[]],x,y),y)
                   for i in range(14)],dtype=object)
    prior=2*4**12
    ctl=old*prior
    # Compare in common integer units with an additional factor of 26.
    ctl[0]*=26
    high=max(ctl.ravel())
    if k>=0:
        peak=ctl[k,int(c['orientation']<0)]
    else:
        check(writes in (m.HOLD,m.UNDO) and read==m.READ and loads[0]==0
              and loads[1]==2*c['orientation'] and all(g in f.GRID for g in loads[2:]),
              'MAP grammar')
        forecast=m.trajectory(spec,x,y)
        peak=26*m.products(forecast,y)[0]
        for z in (m.HOLD,m.UNDO):
            M=f.design(x,y,z,m.READ)
            for j in range(1,14):
                for v in ([-2,2] if j==1 else f.GRID):
                    arr=loads.copy()
                    arr[j]=int(v)
                    score=26*m.products(M@arr,y.ravel())[0]
                    check(peak>=score,'MAP neighbor')
    check(peak>=high and close([float(ctl[0,0]/peak),float(ctl[0,1]/peak),
          float(ctl[1:].sum()/peak)],[record['mass'][k]/c['weight'] for k in m.LAWS[:3]]),
          'odds vs controls')


def unit(t,arm,n,cnt):
    x,y=(np.asarray(t[k][:n]) for k in ('x','y'))
    work=arm['work']
    odds=m.products(m.trajectory(arm['spec'],x,y),y)
    check(work['calibrated']==(1 if odds[0]>=odds[1] else -1),'paid orientation')
    around(x,y,work)
    check(close(np.sum(work['effective'],axis=1),1)
          and close(sum(work['mass'].values()),1)
          and close(sum(work['orientation']),1),'normalization')
    if np.all(x//2==x[:,0,None]//2):
        check_pure(x,y,work,cnt)
    bill=work['work']
    terms=sum(int(np.any(f.design(x,y,mode,m.READ)[:,1:],axis=1).sum())
              for mode in (m.HOLD,m.UNDO))
    k=bill['proposals']
    want=dict(polls=n*12,control_updates=n*12*28,terms=terms,assignments=4**13,
             retained=8192,fresh_trajectories=8192,simulated_ticks=8192*24,
             calibration_ticks=n*12*k,selected_states=k,selection_tests=min(48,k),priced_decisions=1)
    check(all(bill[a]==b for a,b in want.items()),'solver counts')
    check(2*terms<=bill['factors']<=4*terms and 0<=bill['cdf_lookups']<=4*(2**16)+27
          and 0<=bill['conditional_weights']//256<=8192 and
          bill['conditional_weights']%256==0,'solver bounds')
    check(k>=16 and (k==16)==(bill['conditional_weights']==0),'dynamic bank')
    check(work['estimate']>=max(work['neutral'],work['map']['estimate']) and
          all(0<=work[v]<=1 for v in ('optimization','estimate','neutral')),'choice bounds')
    cnt.update(fits=1,peak_structural=int(work['map']['spec'][0]<0),
               calibration_checks=1,proposals=k,census_claim=bill['assignments'])


def run(root,buyers):
    report={}
    for b in buyers:
        cnt=Counter()
        for t,q in zip(m.read(root,'buy-'+b),m.read(root,'challenge-'+b),strict=True):
            for n in (16,32):
                try:
                    unit(t,q['arms']['rival'+('-cold' if n==32 else '')],n,cnt)
                except Exception as error:
                    raise ValueError((b,t['g'],t['k'],n)) from error
        report[b]=cnt
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--buyers',nargs='+',default=m.BUYERS)
    args=p.parse_args()
    print(m.pack(run(args.root,args.buyers)).decode())
