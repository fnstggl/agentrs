"""Independent event statistics, posterior, signed local gains and action checks."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import permutations
from pathlib import Path
import numpy as np
if __package__:
    from . import read_math as m
else:
    import read_math as m
check=m.check
N=181440
L,R=np.array(m.PAIRS).T
INC=np.array([[int(j in pair) for j in range(10)] for pair in m.PAIRS])
THREES=np.array([float(3**n) for n in range(385)])
ALLOWED=np.c_[1-INC.T,1-INC.T,1-np.eye(10,dtype=int)].astype(bool)
BASE='old keys neutral library random pool peak local reverse'.split()


def close(a,b,tol=5e-10):
    return np.allclose(a,b,atol=tol,rtol=tol)


def occupancy():
    """Enumerate the order and absence of the last visits to four distinct sites."""
    p={():1}
    mean=np.zeros(7)
    for t in range(24):
        after=Counter()
        for hist,count in p.items():
            def last(pair):
                return next((j for j in hist if j in pair),-1)
            root=last((0,1))
            mean+=np.array([0 in hist,root>=0,0 in hist and 1 in hist,
                        root==last((1,2)) and root>=0,root==0,root==2,
                        root==last((2,3)) and root>=0])*float(count)/float(10**t)
            after[hist]+=6*count
            for key in range(4):
                after[(key,)+tuple(j for j in hist if j!=key)]+=count
        p=after
    check(sum(p.values())==10**24 and not mean[5:].any(),'occupancy')
    return mean[:5]/24


S,A,B,C,U=occupancy()
D=INC@INC.T
COV=np.choose(D,[0.,C,A])
NORM=np.array([A]*45+[B]*45+[S]*10)


@lru_cache(maxsize=5)
def catalog(seed=None):
    if seed is None:
        p=np.array([(0,)+q for q in permutations(range(1,10)) if q[0]<q[-1]],dtype='i2')
        check(p.shape==(N,10),'cycles')
    else:
        p=m.rng(seed).random((2048,10)).argsort(axis=1)
    indices=p.argsort(axis=1)
    left,right=[np.take_along_axis(p,(indices+d)%10,axis=1) for d in (-1,1)]
    a,b=np.minimum(left,right),np.maximum(left,right)
    table=(a*(19-a)//2+b-a-1).astype('u1')
    if seed is None:
        check(len(set(table.view('S10').ravel()))==N,'quotient')
    return np.ascontiguousarray(table.T,dtype=np.int32),m.sig(table.tobytes())


def contributions(xs,ys):
    """One vector of exposure and signed correlation statistics per order."""
    x,y=np.asarray(xs),np.asarray(ys)
    n=len(x)
    out=np.zeros((n,10,100,2),dtype='i2')
    ctrl=np.zeros((n,11),dtype='i2')
    time=np.zeros((n,10),dtype='i2')
    state=np.zeros_like(time)
    rows=np.arange(n)
    for step,(z,ans) in enumerate(zip(x.T,y.T,strict=True),1):
        key=z//2
        q=(z%2*2-1)*ans
        recent=np.where(time[:,L]<time[:,R],state[:,R],state[:,L])
        vv=np.c_[recent,state[:,L]*state[:,R],state]
        out[rows,key,:,0]+=np.abs(vv)
        out[rows,key,:,1]+=vv*q[:,None]
        ctrl+=q[:,None]
        ctrl[rows,key+1]-=2*q
        state[rows,key]=ans
        time[rows,key]=step
    return out,ctrl


def data(entries,n):
    q,ctl=(r[:n].sum(0) for r in entries)
    count,dot=q[:,:,0],q[:,:,1]
    pp=np.stack([count+dot,count-dot],axis=-1)//2
    z=pp[:,:90].reshape(10,2,45,2).transpose(1,0,2,3)
    return z,(n*12+ctl)//2,dot,ctl,n


def packed(stats):
    return np.r_[stats[0].ravel(),stats[1],stats[-1]].astype('<i2').tobytes()


def posterior(stats,table):
    """A 9-bit slot per law and outcome, exact integer additions up to 384 responses."""
    cnt,pos,_,_,n=stats
    block=np.einsum('atjb,ab->tj',cnt,np.array([[1,512],[512**2,512**3]],dtype=np.int64))
    w=sum(block[j,row] for j,row in enumerate(table))
    # Likelihood relative to the always-neutral mechanism.
    def lr(match,miss):
        return np.ldexp(THREES[match],-(match+miss))
    old=np.column_stack([lr(pos,n*12-pos),lr(n*12-pos,pos)])
    old[1:]/=20.
    rings=np.empty((2,2,len(w)))
    for j,d in enumerate((0,18)):
        a=(w>>d)&511
        b=(w>>(9+d))&511
        rings[j,0]=lr(a,b)
        rings[j,1]=lr(b,a)
    rings/=2*len(w)
    scale=old.sum()+rings.sum()
    old/=scale
    rings/=scale
    cases=np.r_[old[0],old[1:].sum(),rings.sum(axis=(1,2))]
    return old,rings,cases


def marginal(p,table):
    mass=np.empty((2,2,10,45))
    for j,row in enumerate(table):
        for a in range(2):
            for b in range(2):
                mass[a,b,j]=np.bincount(row,weights=p[1][a,b],minlength=45)
    return mass


def emission(c,j,table):
    if c<2:
        return [10,[]]
    if c==2:
        return [int(j),[]]
    return [-1,[[*m.PAIRS[i],int(c-2)] for i in table[:,j]]]


def winner(p,table,peak=False):
    ctrl,rings,cases=p
    k=ctrl[1:]
    if peak:
        cases=np.r_[ctrl[0],k.max(),rings.max(axis=(1,2))]
    c=int(cases.argmax())
    j=(k.max(1) if peak else k.sum(1)).argmax() if c==2 else (
       rings[c-3].max(0).argmax() if c>=3 else 0)
    return emission(c,j,table)


def evidence(work,p,seed=None):
    table,sig=catalog(seed)
    check(close(work['cases'],p[2]) and close(work['peak'],max(p[0].max(),p[1].max()))
       and work['cycles']==len(table[0]) and work['assignments']==sig
       and work.get('seed')==seed,'posterior audit')


def geometry(p,local):
    recent,agreement=local[:,0]-local[:,1]
    ctrl=p[0][:,0]-p[0][:,1]
    return (np.c_[recent@COV,agreement*B,(recent@INC)*U],ctrl.sum()-2*ctrl[1:])


def neutral():
    return [-1,[[(j+1)%10,(j+2)%10,0] for j in range(10)]]


def index(row):
    a,b,c=row
    if not c:
        return -1
    if abs(c)>=3:
        return 90+(a if abs(c)==3 else b)
    return 45*(abs(c)-1)+m.PAIRS.index(tuple(sorted([a,b])))


def verify_local(work,spec,local,geometry,standard,obs):
    check(close(local,work['marginals']) and len(work['actions'])==10,'marginals')
    z,_=geometry
    out=neutral()
    for i,(row,logged) in enumerate(work['actions']):
        j=index(row)
        gain=np.where(ALLOWED[i],2*abs(z[i])-NORM,-np.inf)
        check(j>=0 and close(logged,gain.max()) and close(gain[j],logged)
              and np.sign(row[-1])*z[i,j]>=-1e-12,'local best')
        if abs(gain.max()-np.partition(gain,-2)[-2])<1e-12:
            obs['local_tied']+=1
        if logged>0:
            out[1][i]=row
        elif standard[1]:
            obs['abstained']+=1
        obs['local_rows']+=1
    check(spec==(out if standard[1] else standard),'chosen local')


def check_base(data0,p,table,local,geo,arms,suffix,cnt):
    def arm(s):
        return arms[s+suffix]
    dots=np.abs(data0[3])
    key=int((np.argmax(dots)-1)%11)
    check(arm('old')['spec']==[10,[]] and arm('neutral')['spec']==neutral()
        and arm('keys')['spec']==[key,[]] and arm('keys')['work']==dict(dots=dots.tolist()),'controls')
    for name,seed in [('library',74981),('random',100301+data0[-1])]:
        lib,_=catalog(seed)
        v=posterior(data0,lib)
        evidence(arm(name)['work'],v,seed)
        check(arm(name)['spec']==winner(v,lib),name)
    standard=winner(p,table)
    for name in ('peak','pool','reverse','local'):
        a=arm(name)
        evidence(a['work'],p)
        if name=='local':
            verify_local(a['work'],a['spec'],local,geo,standard,cnt)
        else:
            check(a['spec']==(winner(p,table,True) if name=='peak' else standard),name)
    cnt.update(base_fits=1,full_layouts=N,library_layouts=4096)


def rival_check(work,spec,p,table,geo,d,cnt,buying=False):
    """Check effective program and exact attainable sign-score frontier."""
    m.valid(spec)
    old,rings,cases=p
    check(close([work['mass'][k] for k in m.LAWS],cases),'mixture')
    peak=work['peak']
    # The native order interleaves each complete layout's four atoms.
    if rings.max()>=old.max():
        j=int(rings.max((0,1)).argmax())
        c,s=divmod(int(rings[:,:,j].argmax()),2)
        best=emission(c+3,j,table)
    else:
        j,s=divmod(int(old[np.r_[1:11,0]].argmax()),2)
        best=[j,[]]
    check(close(peak['weight'],max(rings.max(),old.max())) and
          best==peak['spec'] and peak['sign']==1-2*s,'MAP')
    z,ctrl=geo
    dots,raw,n=d[2:]
    ctrl_gain=(ctrl.sum()-2*np.r_[ctrl,0])*np.where(np.roll(raw,-1)<0,-2,2)-10
    choices=np.c_[np.zeros(10),2*z-NORM,-2*z-NORM]
    choices[:,1:][~np.c_[ALLOWED,ALLOWED]]=-np.inf
    scores=np.c_[np.zeros(10,dtype='i2'),dots,-dots].astype(int)
    best=choices.max(axis=1)
    # Compress by paid correlation even for zero-gain actions. Every feasible
    # projection fits within [-384,384] because every poll contributes at most one.
    relaxed=choices>=(best[:,None]-1e-11)
    possible={0}
    for vals,tied in zip(scores,relaxed):
        possible={p0+int(q) for q in set(vals[tied]) for p0 in possible}
    check(work['relaxed_corr'] in possible and close(work['relaxed_local_gain'],best.mean()),
          'relaxed')
    cap=n*12
    if min(possible)<0:
        dp=np.full(2*cap+1,-np.inf)
        dp[cap]=0.
        steps=0
        for vals,gain in zip(scores,choices):
            active=np.flatnonzero(np.isfinite(dp))
            steps+=len(active)*163
            compressed=np.full_like(dp,-np.inf)
            np.maximum.at(compressed,vals+cap,gain)
            nxt=np.full_like(dp,-np.inf)
            for i in np.flatnonzero(np.isfinite(compressed)):
                j=active+i-cap
                nxt[j]=np.maximum(nxt[j],dp[active]+compressed[i])
            dp=nxt
        structural=dp[cap:].max()
        check(work['work']['knapsack_steps']==(steps if work['relaxed_corr']<0 else 0),'DP steps')
    else:
        structural=best.sum()
        check(work['work']['knapsack_steps']==0,'DP shortcut')
    premium=max(ctrl_gain.max(),structural)
    if not spec[1]:
        value=ctrl_gain[spec[0]]
        corr=raw[(spec[0]+1)%11]
    else:
        ids=np.array([0 if not r[2] else 1+index(r)+100*(r[2]<0) for r in spec[1]])
        corr=scores[np.arange(10),ids].sum()
        check(corr>=0,'orientation')
        value=choices[np.arange(10),ids].sum()
    truth=cases[:3].sum()+cases[3]*A+cases[4]*B
    check(close([work['truth_second'],work['gain'],work['q'],value/10],
                [truth,premium/10,1-(truth-premium/10)/4,premium/10]) and
                corr==work['corr'],'constrained expected gain')
    bill=work['work']
    required=dict(layouts_considered=362880,rings=N,obs=cap,updates=93*cap,
        scored_rings=N,hypothesis_terms=4*N+22,signed_margins=10*(2*N+22),
        local_tests=1630,knapsack_steps=bill['knapsack_steps'])
    if buying:
        size=bill['bank_states']
        check(1<=size<=128 and 30<=bill['scenarios']<=30*32 and
              379<=bill['moves_tried']<=780,'planner counters')
        required.update(candidate_words=30,bank_states=size,outcomes=30*4096,
                 path_cells=30*4095*size,scenarios=bill['scenarios'],
                 local_updates=size*10*bill['scenarios'],targeting_tests=8*47,
                 stratified_draws=128,active_steps=12*size*30,moves_tried=bill['moves_tried'])
    check(all(v==required.get(k,0) for k,v in bill.items()) and set(required)<=bill.keys(),
          'solver counters')
    cnt.update(optimizations=1,knapsack=int(work['relaxed_corr']<0),
               controls=int(not spec[1]),negative_correlation=int(corr<0))


def active_entry(t,n,p,table,geo,d,cnt):
    ev=t['events'][n]
    check(ev['before']==t['seals'][n] and ev['order']==n+1 and
          len(bytes.fromhex(ev['candidates']))==32,'active seal')
    check(close(ev['utility'],ev['information']+.7*(ev['movement']+ev['switch'])) and
          min(ev['information'],ev['movement'],ev['switch'])>-1.e-8,'acquisition utility')
    rival_check(ev,ev['forecast'],p,table,geo,d,cnt,True)
    cnt.update(active_prefixes=1)


def run(root,buyers,acquisition=True):
    report={}
    tab,digest=catalog()
    for b in buyers:
        t=m.read(root,'buy-'+b)
        base=m.read(root,'base-'+b)
        rival=m.read(root,'challenge-'+b)
        full=b=='active' and acquisition
        cnt=Counter()
        for tape,row,alt in zip(t,base,rival,strict=True):
            values=contributions(tape['x'],tape['y'])
            if full:
                w=Counter()
                for i,ev in enumerate(tape['events']):
                    w.update(ev['work'])
                    if i<2:
                        check(ev==dict(before=tape['seals'][i],order=i+1,
                                       method='opening',work={}), 'opening')
                check(tape['work']==dict(w,requests=32,moves=448,fields=768,tokens=384,
                                         responses=384,resets=32),'total')
            for n in (range(2,33) if full else (16,32)):
                try:
                    d=data(values,n)
                    p=posterior(d,tab)
                    local=marginal(p,tab)
                    geo=geometry(p,local)
                    if full and n<32:
                        active_entry(tape,n,p,tab,geo,d,cnt)
                    if n in (16,32):
                        suffix='-cold' if n==32 else ''
                        check_base(d,p,tab,local,geo,row['arms'],suffix,cnt)
                        q=alt['arms']['rival'+suffix]
                        rival_check(q['work'],q['spec'],p,tab,geo,d,cnt)
                        check(q['work']==alt['arms']['identity'+suffix]['work'],'replicate')
                except Exception as error:
                    raise ValueError((b,tape['g'],tape['k'],n)) from error
        report[b]=cnt
    return dict(counts=report,cycles=digest,occupancy=[S,A,B,C,U])


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--buyers',nargs='+',default=m.BUYERS)
    ap.add_argument('--skip-active-events',action='store_true')
    args=ap.parse_args()
    print(m.pack(run(args.root,args.buyers,not args.skip_active_events)).decode())
