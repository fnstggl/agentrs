"""Independent one-type posterior and all-script expected information audit."""
import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
if __package__:
    from . import read_math as m, read_fit as f
else:
    import read_math as m, read_fit as f
check=m.check
MASKS=(0xfff,0xaaa,0xccc,0xe38,0xf0f,0xfc0,0xe7c,0xb2e,0x934,
       0xfbf,0xaab,0x880,0xc63,0xfce,0xef8,0xd9c,0x93c)
VALUES=np.array([-2,-1,1,2,-2,-1,1,2,5,-5])
SITES=np.arange(1,14)
CTRL=np.where((SITES[:,None]==np.arange(14)),-1,1)
WIDTH=np.diff(np.unique(VALUES))


def tokens(id,key):
    return [int(2*key+int(a)) for a in format(MASKS[id],'012b')]


@lru_cache(maxsize=1)
def catalog():
    """Form all 12-step joint reply probabilities from pre-response forecasts."""
    answers=2*((np.arange(4096)[:,None]>>np.arange(12))&1)-1
    p=[]
    for i in range(17):
        words=np.broadcast_to(tokens(i,2),answers.shape)
        per_mode=[]
        for w in (m.HOLD,m.UNDO):
            spec=[-1,[0,2,1]+[0]*11,w,m.READ]
            unit=m.trajectory(spec,words,answers)
            per_mode.extend(g*unit for g in f.GRID)
        per_mode.extend(5*(2*(words%2)-1)*g for g in (1,-1))
        p.append(np.prod((10+np.stack(per_mode)*answers)/20.,axis=2))
    p=np.stack(p)
    check(np.all(p>0) and np.allclose(p.sum(2),1),'conditional normalization')
    return p,-(p*np.log2(p)).sum(2)


def sufficient(x,y):
    """Independent likelihood contributions per order, multiplied through the prefix."""
    a,b=np.asarray(x),np.asarray(y)
    sites=a[:,0]//2
    check(np.all(a//2==sites[:,None]),'one site')
    factors=np.ones((len(x),2,13,4))
    for law,w in enumerate((m.HOLD,m.UNDO)):
        design=f.design(a,b,w,m.READ).reshape(*a.shape,14)
        signed=design[:,:,1:]*b[:,:,None]
        factors[:,law]=np.prod((10+signed[:,:,:,None]*f.GRID)/10.,axis=1)
    ctrl=np.where((a[:,:,None]//2==np.arange(14))&(np.arange(14)!=0),-1,1)
    evidence=b[:,:,None]*ctrl*(2*(a%2)-1)[:,:,None]
    fixed=(1+evidence[:,:,:,None]*np.array([.5,-.5])).prod(axis=1)
    return factors.cumprod(axis=0),fixed.cumprod(axis=0),sites


def posterior(stats,n):
    # Prior sign absorbed into type one's ±2, independently uniform elsewhere.
    structural,static,_=stats
    w=structural[n-1].copy()
    w[:,0,1:3]=0
    w/=4
    w[:,0]*=2
    u=static[n-1].copy()
    u[1:]/=26
    sums=w.sum(axis=2)
    modes=sums.prod(axis=1)
    scale=u.sum()+modes.sum()
    modes/=scale
    u/=scale
    mixture=np.empty((13,10))
    mixture[:,:8]=(modes[:,None,None]*w/sums[:,:,None]).transpose(1,0,2).reshape(13,-1)
    mixture[:,8]=(np.where(CTRL>0,u[:,0],u[:,1])).sum(axis=1)
    mixture[:,9]=(np.where(CTRL<0,u[:,0],u[:,1])).sum(axis=1)
    check(np.allclose(mixture.sum(1),1),'mixture')
    return modes,mixture


def estimate(mass):
    """Compute expected absolute-error savings over all 4,096 possible public replies."""
    p,entropy=catalog()
    # Exact duplicate site posteriors incur one equivalent computation.
    u,back=np.unique(mass,axis=0,return_inverse=True)
    w=u.T
    out=np.empty((17,len(u),3))
    base=(np.abs(np.unique(VALUES)[:,None]-VALUES)@w).min(0)
    initial=np.minimum(w[:4].sum(0),w[4:8].sum(0))
    for i,model in enumerate(p):
        z=model[:,None,:]*w[:,:,None]
        hold=z[:4].sum(0)
        undo=z[4:8].sum(0)
        mix=hold+undo+z[8]+z[9]
        out[i,:,0]=-(mix*np.log2(mix)).sum(1)-entropy[i]@w
        left=z[9].copy()
        expected=WIDTH[0]*np.minimum(left,mix-left).sum(1)
        for j,width in enumerate(WIDTH[1:]):
            left+=z[j]+z[4+j]
            expected+=width*np.minimum(left,mix-left).sum(1)
        out[i,:,1]=base-expected
        out[i,:,2]=initial-np.minimum(hold,undo).sum(1)
    penalty=entropy.cumsum(0)-entropy
    good=out[:,back.reshape(-1)]
    original=good.copy()
    original[:,:,0]-=penalty@mass.T
    return original,good


def choose(table,keys):
    values=table@np.array([1.,.35,2.])
    # Compare in the declared script-major order with a rounding tolerance.
    best=-1
    result=None
    for i,k in enumerate(values.ravel()):
        if k>best+1e-12:
            best=k
            result=divmod(i,len(keys))
    script,j=result
    return script,int(keys[j]),np.r_[table[script,j],best]


def unit(tape,old,cnt):
    x,y=tape['x'],tape['y']
    stats=sufficient(x,y)
    combined=Counter()
    for n,event in enumerate(tape['events']):
        check(event['order']==n+1 and event['before']==m.sig([x[:n],y[:n],x[n]]),'pre-reply')
        if n<2:
            check(event['method']=='opening' and event['work']=={},'opening')
            continue
        modes,mixture=posterior(stats,n)
        keys=SITES[~np.isin(SITES,stats[-1][:n])] if n<15 else SITES
        original,good=estimate(mixture[keys-1])
        first=choose(original,keys)
        correct=choose(good,keys)
        chosen=first if old else correct
        script=event['script']
        key=x[n][0]//2
        check(key in keys and script in range(len(MASKS)) and x[n]==tokens(script,key),'directions')
        table=original if old else good
        z=table[script,np.flatnonzero(keys==key)[0]]
        scores=np.r_[z,z@[1.,.35,2.]]
        if chosen[:2]!=(script,key):
            gap=float(abs(chosen[2][-1]-scores[-1]))
            check(gap<5e-12,('rank disagreement',n,gap))
            cnt['near_tie']+=1
            cnt['max_gap']=max(cnt['max_gap'],gap)
        actual=[event[j] for j in ('information','median','law','value')]
        check(np.allclose(scores,actual,rtol=1e-9,atol=1e-9)
              and np.allclose(modes,event['mode'],rtol=1e-9,atol=1e-12)
              and np.allclose(mixture[key-1],event['weights'],rtol=1e-9,atol=1e-12),
              'posterior terms')
        count=17*len(keys)
        expected=dict(polls=12*n,control_updates=28*12*n,unary_terms=12*8*(n-2),
                     branches=17*10*4095,mixture_terms=count*10*4096,
                     future_checks=count*4096,candidate_orders=count,priced_decisions=1)
        cost=event['work']
        check({k:v for k,v in cost.items() if v}=={k:v for k,v in expected.items() if v}
              and len(bytes.fromhex(event['scores']))==32,'work')
        combined.update(cost)
        cnt.update(orders=1,candidates=count,script_zero=int(script==0),
                   one_step_different=int(first[:2]!=correct[:2]),
                   other_key=int(first[1]!=correct[1]),branches=4096*count,
                   discarded_negative=int((original[1:,:,0]<0).sum()))
    check(tape['work']==dict(combined,requests=32,moves=448,tokens=384,resets=32,
                            fields=768,responses=384),'bill')


def run(root,buyers):
    report={}
    for b in buyers:
        check(b in ('active','corrected'),'variant')
        counts=Counter()
        for t in m.read(root,'buy-'+b):
            try:
                unit(t,b=='active',counts)
            except Exception as error:
                raise ValueError((b,t['g'],t['k'])) from error
        report[b]=counts
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--buyers',nargs='+',default=['active','corrected'])
    args=p.parse_args()
    print(m.pack(run(args.root,args.buyers)).decode())
