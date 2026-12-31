"""A structured interference buyer and discrete latent-weight solver.

The fit covers this buyer and the compatible anchor-coverage prefixes. No simulator, source random
seeds, group identity, scored words or scored responses enter this module.
"""
from collections import Counter
from functools import lru_cache
import math

import numpy as np

NOISE=.14
RANGE=np.arange(8.,33.)
VALUES=np.r_[-RANGE[::-1],RANGE]
KINDS=('Follow','Bridge')


def self_power(k,i):
    return [i,(16 if k=='Follow' else 48)+i]*5


def contrast(k,i,j=None):
    if k=='Bridge':
        return [0]+[48+i]*(9 if j is None else 6)+([] if j is None else [48+j]*3)
    if j is None:
        return [0,16+i]*5
    return [0,16+i]*3+[0,16+j,0,16+j]


OPEN=[[],[0],self_power('Follow',0),self_power('Bridge',0)]
ALTERNATE=OPEN[:3]+[[0]+[48]*9]


def bank(x,k):
    # A row of the design matrix is the sum of outer products of
    # increment vectors, scaled to the observable units before calibration.
    forms=[]
    code=np.r_[np.eye(16),-np.eye(16)]
    for word in x:
        state=np.zeros((2,16))
        inc=[]
        for t in word:
            value=code[t%32]
            track=t//32
            inc.append(value-state[track^(k=='Bridge')] if k in KINDS else value)
            state[track]=value
        increments=np.asarray(inc).reshape(-1,16)
        forms.append(increments.T@increments)
    return np.stack(forms)/1024


def readings(forms,w):
    w=np.asarray(w)
    return (w[:,None,:]*w[:,:,None]).reshape(len(w),-1)@forms.reshape(len(forms),-1).T


def logsum(t):
    m=t.max()
    return float(m+np.log(np.exp(t-m).sum()))


def commission(y,work):
    # Profile the bounded offset on each rate node. This is an
    # approximate first-four-observation selector, not an oracle.
    rates=.9+(np.arange(250)+.5)*.0008
    v=np.asarray(y[:4])
    scores={}
    for kind,c,h in [('Follow',[0,1,37,2],RANGE),('Bridge',[0,1,10,37],RANGE),
                     ('static',[0,1,10,10],np.array([8.,24.]))]:
        u=np.outer(h*h,np.array(c))/1024
        raw=v-rates[:,None,None]*u[None]
        a=raw.mean(axis=2).clip(30,50)
        logp=-.5*np.square((raw-a[:,:,None])/NOISE).sum(axis=2)
        # Conditional on display sign the static classes jointly have
        # three times the mass of either changed class. Static rotations
        # contribute seven low and eight high first-channel choices.
        if kind=='static':
            logp+=np.log([2+7/15,8/15])
        else:
            logp-=math.log(len(h))
        scores[kind]=logsum(logp)
        work['family_scale_profiles']+=logp.size
    choice=max(scores,key=scores.get)
    work['selected_family']=choice
    work['opening_log_margins']={k:t-scores[choice] for k,t in scores.items()}
    return choice


def orient(y):
    return np.array(y,dtype=float)*(1 if y[0]>=0 else -1)


def calibration_forms(forms,y,work):
    # Integrate the original continuous priors on midpoint cells.
    # Keep offset nodes local to their Gaussian centre at each scale.
    rate=.9+.0008*(.5+np.arange(250))
    anchor,b=np.meshgrid(RANGE,rate,indexing='ij')
    anchor,b=anchor.ravel(),b.ravel()
    raw=y[:4]-(b*anchor*anchor)[:,None]*forms[None,:4,0,0]
    mid=raw.mean(axis=1)
    residual=np.square(raw-mid[:,None]).sum(axis=1)
    off=30+.02*(np.floor((mid[:,None]-30)/.02)+np.arange(-19,20)+.5)
    lp=-.5*(residual[:,None]+4*np.square(mid[:,None]-off))/NOISE**2
    lp[(off<30)|(off>50)]=-np.inf
    if not np.isfinite(lp.max()):
        raise ValueError('no feasible commissioning offset')
    i,j=np.where(lp>=lp.max()-36.)
    work.update(commission_cells=int(lp.size),kept_cells=len(i),discarded_cells=lp.size-len(i))
    return anchor[i],off[i,j],b[i],lp[i,j]


def unary_log(grid,idx,rows,forms,y,work):
    h,a,b=grid
    total=np.zeros((len(h),len(VALUES)))
    for t in rows:
        f=forms[t]
        p=(f[0,0]*h**2)[:,None]+(2*f[0,idx]*h)[:,None]*VALUES+f[idx,idx]*VALUES**2
        total-=.5*np.square((p*b[:,None]+(a-y[t])[:,None])/NOISE)
        work['scalar_evaluations']+=p.size
    return total


def normalize(score):
    m=score.max(axis=1)
    mass=np.exp(score-m[:,None])
    amount=mass.sum(axis=1)
    return mass/amount[:,None],m+np.log(amount)


def reduce_grid(grid,lp,work,limit=2048):
    # Stratified deterministic quadrature, tempered to preserve tails
    # before the paired factors have been read. Collapse repeated nodes.
    work['uncollapsed_cells']=len(lp)
    if len(lp)<=limit:
        return grid,lp
    p=np.exp(.68*(lp-lp.max()))
    cdf=np.cumsum(p)
    labels=np.searchsorted(cdf,(np.arange(limit)+.5)*cdf[-1]/limit)
    ids,n=np.unique(labels,return_counts=True)
    work.update(strata=limit,duplicates=limit-len(ids))
    return tuple(v[ids] for v in grid),lp[ids]+np.log(n)-np.log(p[ids])


def conditional(forms,y,work):
    # Each leaf appears alone or in a single dedicated two-leaf block.
    rows={i:[] for i in range(1,16)}
    paired={}
    fixed=[]
    for t,f in enumerate(forms[4:],4):
        leaves=tuple((1+np.flatnonzero(np.diag(f)[1:])).tolist())
        if not leaves:
            fixed.append(t)
        elif len(leaves)==1:
            rows[leaves[0]].append(t)
        elif len(leaves)==2:
            paired.setdefault(leaves,[]).append(t)
        else:
            raise ValueError('unsupported block')
    flat=[i for p in paired for i in p]
    if len(set(flat))!=len(flat):
        raise ValueError('overlapping pairs')
    h,a,b,lp=calibration_forms(forms,y,work)
    grid=h,a,b
    for t in fixed:
        lp-=.5*((a+b*h*h*forms[t,0,0]-y[t])/NOISE)**2
        work['fixed_evaluations']+=len(h)
    # First integrate every one-leaf likelihood, including leaves
    # to be reweighted later by a two-leaf observation.
    for i,uses in rows.items():
        if uses:
            _,ld=normalize(unary_log(grid,i,uses,forms,y,work))
            work['normalized_states']+=len(h)*50
            lp+=ld
    grid,lp=reduce_grid(grid,lp,work)
    h,a,b=grid
    size=len(a)
    means=np.zeros((size,16)); means[:,0]=h
    square=np.zeros_like(means); square[:,0]=h*h
    unary={}
    for i,uses in rows.items():
        score=unary_log(grid,i,uses,forms,y,work)
        m,ld=normalize(score)
        work['normalized_states']+=m.size
        if i in flat:
            unary[i]=score-ld[:,None]
        else:
            means[:,i]=m@VALUES
            square[:,i]=m@(VALUES**2)
    # Exact finite joint integration inside each retained pair cell.
    offdiag={}
    for (i,j),uses in paired.items():
        prod=np.zeros(size)
        for begin in range(0,size,128):
            ix=slice(begin,begin+128)
            local=unary[i][ix,:,None]+unary[j][ix,None,:]
            for t in uses:
                F=forms[t]
                x=(2*F[0,i]*h[ix,None])*VALUES+F[i,i]*VALUES**2
                z=(2*F[0,j]*h[ix,None])*VALUES+F[j,j]*VALUES**2
                vals=(F[0,0]*h[ix]**2)[:,None,None]+x[:,:,None]+z[:,None,:]
                if F[i,j]:
                    vals+=2*F[i,j]*np.outer(VALUES,VALUES)
                local-=.5*np.square((b[ix,None,None]*vals+(a[ix]-y[t])[:,None,None])/NOISE)
                work['pair_evaluations']+=local.size
            probs,gain=normalize(local.reshape(len(local),-1))
            dist=probs.reshape(local.shape)
            lp[ix]+=gain
            work['normalized_states']+=dist.size
            for k,P in [(i,dist.sum(2)),(j,dist.sum(1))]:
                means[ix,k]=P@VALUES
                square[ix,k]=P@(VALUES**2)
            prod[ix]=probs@np.outer(VALUES,VALUES).ravel()
        offdiag[i,j]=prod
    posterior=np.exp(lp-logsum(lp))
    residual=posterior@(square)-np.square(posterior@means)
    scaled=posterior*b/1024
    moment=means.T@(means*scaled[:,None])
    np.fill_diagonal(moment,scaled@square)
    for (i,j),value in offdiag.items():
        moment[i,j]=moment[j,i]=scaled@value
    work.update(integrated_cells=size,design_reads=len(y),pair_blocks=len(paired))
    work['effective_cells']=float(1/(posterior@posterior))
    work['display']=[float(posterior@a),float(posterior@b)]
    work['truncated']=True
    return posterior@means,np.maximum(0,residual),moment,float(posterior@a)


def projection(data,y):
    # Positive orientation is used throughout. A display reversal
    # negates the fitted offset and slope simultaneously.
    row=data.mean(1)
    x=data-row[:,None]
    s=(x@(y-y.mean())+1)/((x*x).sum(1)+1)
    return y.mean()-s*row,s


@lru_cache(2)
def factors(kind):
    # Expected n+m, (n+m)^2, sum_i (1+children_i)^2, and m.
    # Missing predecessors are two per length on average up to an
    # endpoint correction. Bridge's count is a truncated geometric.
    out=np.zeros(4)
    for n in range(12,17):
        if kind=='Follow':
            p=2.**(1-n)
            misses=[(1,p),(2,1-p)]
        else:
            misses=[(i,2.**-i) for i in range(1,n)]+[(n,2.**(1-n))]
        q2=sum((n-j)*(2*j-1)*2.**-j for j in range(1,n))
        for lost,prob in misses:
            m=n-lost
            d=n+2*m+(m if kind=='Follow' else q2)
            out+=prob*np.array([n+m,(n+m)**2,d,m])/5
    return tuple(out)


def risk(forms,y,w,kind,M,offset):
    data=readings(forms,w)
    intercept,slope=projection(data,y)
    delta=intercept-offset
    C=(slope/1024)[:,None,None]*(w[:,:,None]*w[:,None,:])-M
    diag=C.diagonal(axis1=1,axis2=2)
    avg=diag.mean(axis=1)
    var=diag.var(axis=1)
    length,squared,children,edges=factors(kind)
    return (delta*delta+2*delta*length*avg+squared*avg*avg+children*var
            +4*edges*(C*C).mean(axis=(1,2)))


def optimize(forms,y,kind,prior,work):
    mean,var,M,meter=prior
    axis=np.linalg.eigh(M)[1][:,-1]
    if axis[0]<0:
        axis=-axis
    length=np.sqrt(np.trace(M)*1024)
    starts=np.rint([mean,mean*.86,mean*1.12,axis*length,axis*length*.9]).clip(-32,32)
    starts=np.unique(starts,axis=0)
    work['start_duplicates']=5-len(starts)
    seen={s.tobytes() for s in starts.astype(np.int8)}
    work['starts']=len(starts)
    work['judged']=len(starts)
    ranks=risk(forms,y,starts,kind,M,meter)
    work['prior_risk']=float(ranks.min())
    best=float('inf')
    choices=np.arange(-32,33,dtype=float)
    order=np.argsort(-var,kind='stable')
    for start,value in zip(starts,ranks):
        cur=start.copy()
        for it in range(6):
            changed=False
            for i in order:
                trial=np.repeat(cur[None],65,axis=0)
                trial[:,i]=choices
                seen.update(t.tobytes() for t in trial.astype(np.int8))
                cost=risk(forms,y,trial,kind,M,meter)
                work.update(judged=65,coordinate_steps=1,incumbent_retests=1)
                j=cost.argmin()
                if cost[j]<value-1.e-13:
                    value=float(cost[j])
                    cur=trial[j].copy()
                    changed=True
                    work['accepted_moves']+=1
            if not changed:
                break
        if value<best:
            best=value
            answer=cur
    work['projected_risk']=best
    work['unselected_coordinate_trials']=work['judged']-work['accepted_moves']-work['starts']
    work['generated']=work['judged']+work['start_duplicates']
    work['unique_projections']=len(seen)
    work['judged_repeats']=work['judged']-len(seen)
    work['analysis_predictions']=len(y)*work['judged']
    return answer.astype(int).tolist()


def static(x,y,work):
    w=np.array([np.roll([8]*8+[24]*8,-s) for s in range(16)])
    obs=orient(y)
    pred=readings(bank(x,'static'),w)
    a,b=projection(pred,obs)
    err=np.square(obs-a[:,None]-b[:,None]*pred).sum(1)+(b-1)**2
    selected=int(err.argmin())
    work.update(static_fits=16,projections=len(x)*16)
    return ('Rotate' if selected else 'Plain' if y[0]>=0 else 'Invert'),w[selected].tolist()


def probe(ask):
    x=[];y=[];events=[]
    work=Counter()
    def buy(word,role):
        if len(x)>=32 or len(word)>10:
            raise ValueError('overrun')
        events.append(dict(role=role,prior=len(y),word=word.copy()))
        reply=float(ask(word.copy()))
        if not math.isfinite(reply):
            raise ValueError('nonfinite reply')
        y.append(reply)
        x.append(word.copy())
    for word in OPEN:
        buy(word,'commission')
    kind=commission(orient(y),work)
    if kind=='static':
        for t in range(28):
            buy([(1+t)%16]*10,'rotation')
    else:
        for i in range(1,10):
            buy(contrast(kind,i),'pair')
        for i in (10,12,14):
            buy(contrast(kind,i,i+1),'pool')
        for j in (11,13,15):
            buy(contrast(kind,j),'separate')
        mean,var,M,meter=conditional(bank(x,kind),orient(y),work)
        # Highest conditional variance gets an additional magnitude observation.
        priority=1+np.argsort(-var[1:],kind='stable')
        work['ranked']=len(priority)
        work['uncertainty']=var.tolist()
        work['additional_order']=priority.tolist()
        for i in priority[:13]:
            buy(self_power(kind,int(i)),'resolve')
    work.update(readings=len(x),pulses=sum(map(len,x)),actions=2*len(x)+sum(map(len,x)))
    return dict(x=x,y=y,events=events,work=dict(work))


def fit(x,y):
    if len(x)!=len(y) or len(x) not in (16,32) or x[:4] not in (OPEN,ALTERNATE):
        raise ValueError('requires commissioning and either registered cut')
    if any(type(w) is not list or len(w)>10 or
           any(type(j) is not int or not 0<=j<64 for j in w) for w in x):
        raise ValueError('invalid trace')
    if not np.isfinite(np.asarray(y,dtype=float)).all():
        raise ValueError('invalid reply')
    work=Counter()
    work.update(readings=len(x),pulses=sum(map(len,x)),actions=2*len(x)+sum(map(len,x)))
    obs=orient(y)
    kind=commission(obs,work)
    if kind=='static':
        k,w=static(x,y,work)
    else:
        forms=bank(x,kind)
        posterior=conditional(forms,obs,work)
        w=optimize(forms,obs,kind,posterior,work)
        k=kind
    return k,w,dict(work)
