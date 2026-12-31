"""Structured acquisition and finite posterior checks using polynomial coefficients."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import check_traces as t,check_variance as q,check_inverse as inv
else:
    import check_traces as t,check_variance as q,check_inverse as inv

check=t.check
H=np.arange(8.,33.)
V=np.r_[-H[::-1],H]
R=.9+.0008*(np.arange(250)+.5)
PAIRS=((10,11),(12,13),(14,15))
X,Y=np.triu_indices(16,1)


def orient(y):
    return np.asarray(y)*(1 if y[0]>=0 else -1)


def close(a,b):
    return np.max(abs(np.asarray(a)-np.asarray(b)))<1e-7


def commission(y,log):
    labels={'static':(10,10),'Bridge':(10,37),'Follow':(37,2)}
    scores={}
    for k,(j,h) in labels.items():
        anchor=H if k!='static' else [8.,24.]
        c=(np.square(anchor)[:,None]*R[None])/1024
        e=orient(y)[:4]-c[:,:,None]*[0,1,j,h]
        res=e-e.mean(2,keepdims=True).clip(30,50)
        density=-np.sum(res**2,axis=2)/(.14**2*2)
        weight=[37/15,8/15] if k=='static' else np.ones(25)/25
        scores[k]=density.max()+np.log(np.asarray(weight)@np.exp(density-density.max()).sum(1))
    winner=max(('Follow','Bridge','static'),key=scores.get)
    check(winner==log['selected_family'] and all(
          close(s-scores[winner],log['opening_log_margins'][k]) for k,s in scores.items()),
          'opening profiles')
    return winner


def forms(x,law):
    m=np.asarray([q.moments(tuple(w),law) for w in x])
    z=np.zeros((len(x),16,16))
    z[:,X,Y]=z[:,Y,X]=m[:,16:]/2
    z[:,np.arange(16),np.arange(16)]=m[:,:16]
    return z/1024


def opening(y,F):
    # Preserve the arithmetic order for the raw cache commitment.
    h,b=np.repeat(H,len(R)),np.tile(R,len(H))
    e=y[:4]-(b*h*h)[:,None]*F[:4,0,0]
    centre=e.mean(axis=1)
    a=30+.02*(np.floor((centre[:,None]-30)/.02)+np.arange(-19,20)+.5)
    centered=e-centre[:,None]
    ll=-.5*((centered**2).sum(1)[:,None]+4*(centre[:,None]-a)**2)/.14**2
    ll[(a>50)|(a<30)]=-np.inf
    i,j=(ll>=ll.max()-36).nonzero()
    return np.stack([h[i],a[i,j],b[i],ll[i,j]])


def posterior(F,y,stats):
    h,a,b,ll=opening(y,F)
    L=len(ll)
    stats.update(commission_cells=25*250*39,kept_cells=L,discarded_cells=25*250*39-L,
                 uncollapsed_cells=L,truncated=True,design_reads=len(y))
    p={}
    for j,z in enumerate(F[4:],4):
        indices=tuple(int(i) for i in range(1,16) if z[i,i])
        check(len(indices)==1 or indices in PAIRS,'separable blocks')
        p.setdefault(indices,[]).append(j)
    def normalize(z):
        m=z.max(1)
        weights=np.exp(z-m[:,None])
        mass=weights.sum(1)
        stats.update(normalized_states=z.size)
        return weights/mass[:,None],m+np.log(mass)
    def term(i):
        z=np.zeros((len(h),50))
        for j in p.get((i,),()):
            w=F[j]
            c=(a-y[j])+b*h*h*w[0,0]
            d=b*h*2*w[0,i]
            f=b*w[i,i]
            z-=((c[:,None]+d[:,None]*V+f[:,None]*V**2)**2)/(.14**2*2)
            stats.update(scalar_evaluations=z.size)
        return z
    for i in range(1,16):
        if (i,) in p:
            ll+=normalize(term(i))[1]
    if L>2048:
        weight=np.exp(.68*(ll-ll.max()))
        cumulative=weight.cumsum()
        cuts=(np.arange(2048)+.5)*cumulative[-1]/2048
        idx,reps=np.unique(cumulative.searchsorted(cuts),return_counts=True)
        ll=ll[idx]+np.log(reps/weight[idx])
        h,a,b=h[idx],a[idx],b[idx]
        stats.update(strata=2048,duplicates=2048-len(idx))
    S=len(a)
    stats.update(integrated_cells=S)
    mean=np.empty((S,16))
    second=np.empty_like(mean)
    mean[:,0]=h
    second[:,0]=h*h
    unary={}
    paired={}
    for i in range(1,16):
        z=term(i)
        dist,total=normalize(z)
        unary[i]=z-total[:,None]
        mean[:,i]=dist@V
        second[:,i]=dist@(V*V)
    for i,k in PAIRS:
        if (i,k) not in p:
            continue
        stats.update(pair_blocks=1)
        # Marginalize over the finite pair support. Precompute its three
        # scalar coefficients for each row of the active two-leaf block.
        first=np.repeat(V,len(V))
        other=np.tile(V,len(V))
        paired[i,k]=np.empty(S)
        for lo in range(0,S,160):
            sl=slice(lo,lo+160)
            z=np.repeat(unary[i][sl],len(V),1)+np.tile(unary[k][sl],(1,len(V)))
            for j in p[i,k]:
                w=F[j]
                u=w[i,i]*first**2+w[k,k]*other**2+2*w[i,k]*first*other
                v=2*(w[0,i]*first+w[0,k]*other)
                rate=u+v*h[sl,None]+w[0,0]*h[sl,None]**2
                err=b[sl,None]*rate+(a[sl]-y[j])[:,None]
                z-=err*err/(2*.14**2)
                stats.update(pair_evaluations=z.size)
            dist,total=normalize(z)
            ll[sl]+=total
            for u,v in ((i,first),(k,other)):
                mean[sl,u]=dist@v
                second[sl,u]=dist@(v*v)
            paired[i,k][sl]=dist@(first*other)
    mass=np.exp(ll-ll.max())
    mass/=mass.sum()
    w=mass*b/1024
    M=(mean*w[:,None]).T@mean
    np.fill_diagonal(M,w@second)
    for (i,j),prod in paired.items():
        M[i,j]=M[j,i]=w@prod
    point=mass@mean
    var=np.maximum(0,mass@second-point**2)
    stats["display"]=[float(mass@a),float(mass@b)]
    stats["effective_cells"]=float(1/(mass@mass))
    return point,var,M,mass@a


def validate(stats,ref):
    for k,v in stats.items():
        if isinstance(v,(list,float)):
            check(close(v,ref[k]),k)
        else:
            check(ref[k]==v,k)


def acquire(x,y,d):
    work=d['work']
    kind=commission(y,work)
    expected=[[],[0],[0,16]*5,[0,48]*5]
    roles=['commission']*4
    stats=Counter(family_scale_profiles=13000,actions=365,pulses=301,readings=32)
    delta=0.
    if kind=='static':
        expected.extend([[k%16]*10 for k in range(1,29)])
        roles+=['rotation']*28
    else:
        for leaves in ([(i,) for i in range(1,10)]+list(PAIRS)+[(i,) for i in (11,13,15)]):
            i,j=leaves[0],leaves[-1]
            if kind=='Follow':
                expected.append([0,16+i]*3+[0,16+j]*2)
            else:
                expected.append([0]+[48+i]*6+[48+j]*3)
            roles.append('pool' if i!=j else 'pair' if i<10 else 'separate')
        _,var,_,_=posterior(forms(expected,kind),orient(y[:19]),stats)
        delta=float(abs(var-work['uncertainty']).max())
        order=sorted(range(1,16),key=lambda i:-var[i])
        check(order==work['additional_order'] and delta<1e-7,'uncertainty')
        expected.extend([[i,i+(48 if kind=='Bridge' else 16)]*5 for i in order[:13]])
        roles+=['resolve']*13
        stats.update(ranked=15)
    validate(stats,work)
    check(expected==x and d['events']==[dict(prior=i,role=role,word=x[i])
          for i,role in enumerate(roles)],'buy order')
    return kind,delta


def buyer(folder):
    rows=t.archive(folder,'tapes','star')
    results=[]
    for row in rows:
        x,y=t.evidence(row,'star')
        results.append(acquire(x,y,row['data']))
    return dict(archive=t.sha(rows),worst=max(d for k,d in results),
                choices=Counter(k for k,d in results))

@lru_cache(None)
def ancestry(kind):
    # Average over 126,976 track assignments. Slot 0 is rest, the
    # other n slots hold one plus the observed child count.
    result=np.zeros(4)
    for n in range(12,17):
        rows=np.arange(1<<n)
        last=np.zeros((len(rows),2),int)
        weight=np.ones((len(rows),n+1),int)
        for i in range(n):
            track=(rows>>i)&1
            weight[rows,last[rows,track^(kind=='Bridge')]]+=1
            last[rows,track]=i+1
        counts=weight[:,1:]
        amount=counts.sum(1)
        result+=[amount.mean(),np.mean(amount**2),np.mean((counts**2).sum(1)),amount.mean()-n]
    return result/5


def optimize(law,F,y,prior,stats):
    mean,var,M,meter=prior
    a,b,c,d=ancestry(law)
    def loss(v):
        prod=v[:,:,None]*v[:,None,:]
        z=prod.reshape(len(v),-1)@F.reshape(len(F),-1).T
        centered=z-z.mean(1,keepdims=True)
        slope=(1+centered@(y-y.mean()))/(1+(centered**2).sum(1))
        delta=y.mean()-slope*z.mean(1)-meter
        gap=slope[:,None,None]/1024*prod-M
        diag=gap.diagonal(axis1=1,axis2=2)
        average=diag.mean(1)
        return ((delta+a*average)**2+(b-a*a)*average**2+c*diag.var(1)
                +d*np.sum(gap*gap,axis=(1,2))/64)
    axis=np.linalg.eigh(M)[1][:,-1]
    length=32*np.sqrt(np.trace(M))
    vec=axis*length*(-1 if axis[0]<0 else 1)
    starts=np.unique(np.round([mean,mean*.86,mean*1.12,vec,.9*vec]).clip(-32,32),axis=0)
    seen={p.tobytes() for p in starts.astype(np.int8)}
    ranks=loss(starts)
    stats.update(starts=len(starts),start_duplicates=5-len(starts))
    stats['prior_risk']=float(min(ranks))
    winner=None
    best=np.inf
    order=sorted(range(16),key=lambda i:-var[i])
    for proposal,val in zip(starts,ranks):
        curr=proposal.copy()
        for _ in range(6):
            moved=False
            for i in order:
                options=np.tile(curr,(65,1))
                options[:,i]=np.arange(-32,33)
                values=loss(options)
                j=values.argmin()
                stats.update(coordinate_steps=1,incumbent_retests=1)
                seen.update(w.tobytes() for w in options.astype(np.int8))
                if values[j]+1e-13<val:
                    moved=True
                    stats.update(accepted_moves=1)
                    val=values[j]
                    curr[i]=j-32
            if not moved:
                break
        if val<best:
            best=val
            winner=curr
    tests=65*stats['coordinate_steps']
    n=tests+len(starts)
    stats.update(judged=n,generated=tests+5,analysis_predictions=n*len(y),
                 unselected_coordinate_trials=tests-stats['accepted_moves'],
                 unique_projections=len(seen),judged_repeats=n-len(seen))
    stats['projected_risk']=float(best)
    return winner.astype(int).tolist()


def select(x,y,work):
    k=commission(y,work)
    stats=Counter(family_scale_profiles=13000)
    obs=orient(y)
    if k=='static':
        vectors,loss=inv.static(x,obs)
        j=int(np.argmin(loss))
        stats.update(projections=16*len(x),static_fits=16)
        return ('Rotate' if j else 'Invert' if y[0]<0 else 'Plain'),vectors[j],stats
    F=forms(x,k)
    prior=posterior(F,obs,stats)
    return k,optimize(k,F,obs,prior,stats),stats


def fitting(folder,buyer):
    tapes=t.archive(folder,'tapes',buyer)
    models=t.archive(folder,'star',buyer)
    totals=Counter()
    differing=[]
    for row,model in zip(tapes,models,strict=True):
        x,y=t.evidence(row,buyer)
        for n in (16,32):
            fit=model['caps'][str(n)]
            log=fit['bill']
            choice=fit['models']['star']
            k,v,work=select(x[:n],y[:n],log)
            check((k,v)==(choice['kind'],choice['v']),'nomination')
            work.update(readings=n,pulses=sum(map(len,x[:n])),actions=t.tariff(x[:n])['actions'])
            # Use the original per-request counts for the source bill.
            # Different arithmetic can alter tied proposal paths.
            audit=dict(work)
            if k in q.DYNAMIC:
                validate_counts(log,n)
                diffs=[]
                for field in SEARCH:
                    if work[field]!=log.get(field,0):
                        diffs.append([field,work[field],log.get(field,0)])
                    audit.pop(field,None)
                if diffs:
                    differing.append([row['g'],row['k'],n,diffs])
            validate(audit,log)
            totals.update({key:z for key,z in log.items() if type(z) is int})
    return dict(archives=[t.sha(tapes),t.sha(models)],totals=totals,different_search_counts=differing)


SEARCH=('starts','start_duplicates','coordinate_steps','incumbent_retests','accepted_moves',
        'judged','generated','analysis_predictions','unselected_coordinate_trials',
        'unique_projections','judged_repeats')


def validate_counts(source,n):
    p=Counter(source)
    count=p['coordinate_steps']
    starts=p['starts']
    trials=65*count
    check(0<starts<=5 and p['start_duplicates']==5-starts and p['incumbent_retests']==count
          and count%16==0 and 16*starts<=count<=96*starts and 0<=p['accepted_moves']<=count
          and p['judged']==trials+starts and p['analysis_predictions']==n*p['judged']
          and p['unselected_coordinate_trials']==trials-p['accepted_moves']
          and p['generated']==trials+5 and p['unique_projections']+p['judged_repeats']==p['judged'],
          'coordinate accounting')


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('pulses')
    print(t.canonical(dict(ancestry={k:ancestry(k).tolist() for k in q.DYNAMIC},
                           purchase=buyer(root),fits={k:fitting(root,k) for k in ('star','coverage')})).decode())
