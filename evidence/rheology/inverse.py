"""Bounded inverse identification of the two physical mixtures from paid rows only.

No campaign, host or evaluator imports. The static calibration is eligible on
all rows. Incomplete search records uncertainty, including non-identifiability
within every observed signature. A fit is a predictor, not a uniqueness claim.
"""
from functools import lru_cache
from itertools import product
from math import comb

import numpy as np

C,A,B=np.array(tuple(product(range(6,19),range(1,7),range(1,7)))+
               tuple((0,a,b) for a,b in product(range(1,11),repeat=2))).T
MAX=np.where(C>0,1,24-A)
NS=468
LIMIT=9000


def design(words):
    data=np.array(words,dtype=int)
    state=np.zeros((len(words),len(A)),dtype=int)
    for x,p in data.transpose(1,2,0):
        x=x[:,None]
        p=p[:,None]
        on=x>=C+p*A
        off=x<=C-p*B
        state=np.where(C>0,on|(~off & (state>0)),np.minimum(x+p*B,np.maximum(x-p*A,state)))
    return state


def totals(observed,first,last):
    # Round to nearest integer and prefer the even integer on an exact tie.
    # For numerator k, |2000k-2dy| <= d - (y mod 2).
    d=np.arange(first,last+1)
    mid=2*observed[None,:]*d[:,None]
    tol=d[:,None]-(observed%2)[None,:]
    lo=(mid-tol+1999)//2000
    hi=(mid+tol)//2000
    valid=(lo<=hi).all(axis=1)
    return d[valid],lo[valid],hi[valid]


def clusters(matrix):
    groups={}
    for j,col in enumerate(matrix.T):
        groups.setdefault(tuple(map(int,col)),[]).append(j)
    return np.array(list(groups),dtype=int).T, list(groups.values())


@lru_cache(2048)
def mass(m,q):
    # Number of ways h distinct members can carry total weight q in the group.
    out=[]
    for h in range(1,min(m,q,8)+1):
        val=sum((-1)**j*comb(h,j)*comb(q-8*j-1,h-1)
                for j in range(1+(q-h)//8))
        if val:
            out.append((h,comb(m,h)*val))
    return out


def multiplicity(groups,chosen):
    poly={0:1}
    for j,q in chosen:
        nxt={}
        for h,v in mass(len(groups[j]),q):
            for degree,count in poly.items():
                if degree+h<=8:
                    nxt[degree+h]=nxt.get(degree+h,0)+count*v
        poly=nxt
    return poly.get(8,0)


def snap_search(matrix,y,stats):
    compact,groups=clusters(matrix)
    scales,targets,_=totals(y,8,64)
    stats.update(snap_signatures=len(groups),snap_scales=len(scales),
                 branches=0,capped=False,profiles=0,worlds=0)
    if not len(scales):
        return [],groups
    universe=(1<<len(groups))-1
    masks=[sum(int(v)<<j for j,v in enumerate(row)) for row in compact]
    answers=[]

    def solve(den,target,cap):
        equations={universe:den}
        for m,t in zip(masks,map(int,target),strict=True):
            if equations.get(m,t)!=t:
                return
            equations[m]=t
            equations[universe^m]=den-t
        # Remove impossible signatures. Add relations implied by nesting.
        active=universe
        for m,t in equations.items():
            if not t:
                active&=~m
        core={(m&active,t) for m,t in equations.items() if t}
        for a,v in core:
            for b,w in core:
                if a&b==b and a!=b:
                    if v<w:
                        return
                    if v==w:
                        active &= ~(a^b)
                    elif v-w<=den//2:
                        equations[a^b]=v-w
        tests=sorted(set((m&active,t) for m,t in core|set(equations.items()) if t),
                     key=lambda x:(x[0].bit_count(),x[1],x[0]))
        if not active:
            return
        # All original rows and their complements stay in the search.
        base={(m&active,t) for m,t in core}
        tests=[(m,t) for m,t in tests if (m,t) in base or m.bit_count()<=6]
        first_branched=len(answers)
        # A positive difference of readings forces mass in the corresponding
        # set difference. These inequalities remain necessary on restriction.
        extra=sorted(set((a&~b,v-w) for a,v in base for b,w in base if v>w
                         and (a&~b).bit_count()<=3 and a&b and b&~a))
        extra=sorted(extra,key=lambda z:(z[0].bit_count(),-z[1]))[:24]
        for m,q in extra:
            if not m:
                return

        def visit(open_mask,remain,need,selected,k,forced):
            if stats["branches"]>=cap or len(answers)-first_branched>=256:
                stats["capped"]=True
                return
            stats["branches"]+=1
            if remain==0:
                if not any(v for _,v in need):
                    ways=multiplicity(groups,selected)
                    if ways:
                        answers.append((den,selected,ways))
                return
            if k<=0 or remain>8*k or not open_mask:
                return
            live={}
            pick=None
            for row,r in need:
                if r<0 or r>remain:
                    return
                if not r:
                    open_mask&=~row
                elif r==remain:
                    open_mask&=row
            if not open_mask:
                return
            for row,r in need:
                if not r:
                    continue
                m=row&open_mask
                if not m or live.get(m,r)!=r:
                    return
                live[m]=r
                score=(m.bit_count(),r)
                if pick is None or score<pick[0]:
                    pick=(score,m)
            forced_next=[]
            for m,low in forced:
                if low<=0:
                    continue
                avail=m&open_mask
                if not avail:
                    return
                if avail.bit_count()<pick[0][0]:
                    pick=((avail.bit_count(),0),avail)
                forced_next.append((avail,low))
            # Mutually disjoint requirements consume distinct physical atoms.
            for forced_first in (False,True):
                taken=0
                atoms=0
                for reqs in ((forced_next,live.items()) if forced_first else (live.items(),forced_next)):
                    for h,v in reqs:
                        if not (taken&h):
                            atoms+=(v+7)//8
                            taken|=h
                            if atoms>k:
                                return
            (_,quota),space=pick
            order=[]
            scan=space
            while scan:
                low=scan&-scan
                scan^=low
                j=low.bit_length()-1
                limit=min(v for m,v in live.items() if (m>>j)&1)
                bound=min(8*len(groups[j]),8*k,limit)
                order.append((bound,-len(groups[j]),j))
            for bound,_,j in sorted(order):
                flag=1<<j
                open_mask^=flag
                lowest=max((v for m,v in forced_next if flag&m and not open_mask&m),default=1)
                options=[quota] if quota and not (space&open_mask) else range(lowest,bound+1)
                for q in sorted(options,key=lambda v:(abs(v-4.5),v)):
                    if q<lowest or q>bound or remain-q>8*(k-(q+7)//8):
                        continue
                    left=[(m,v-q if m&flag else v) for m,v in live.items()]
                    req=[(m,v-q if m&flag else v) for m,v in forced_next]
                    visit(open_mask,remain-q,left,selected+((j,q),),k-(q+7)//8,req)
                    if stats["branches"]>=cap or len(answers)-first_branched>=256:
                        stats["capped"]=True
                        return
        visit(active,den,tests,(),8,extra)

    for i in sorted(range(len(scales)),key=lambda t:abs(int(scales[t])-36)):
        solve(int(scales[i]),targets[i],min(LIMIT,stats["branches"]+max(200,LIMIT//len(scales))))
    stats.update(profiles=len(answers),worlds=sum(w for _,_,w in answers))
    return answers,groups


def positive_fit(X,target,penalty,steps=48):
    # Ridge with nonnegative primal coefficients. Solve each active face.
    active=[]
    q=np.zeros(X.shape[1])
    residual=X.T@target
    for _ in range(steps):
        residual[active]=0
        j=int(np.argmax(residual))
        if residual[j]<1.e-10:
            break
        active.append(j)
        while active:
            mat=X[:,active]
            z=np.linalg.solve(mat.T@mat+penalty*np.eye(len(active)),mat.T@target)
            if np.all(z>0):
                q[active]=z
                break
            old=q[active]
            bad=z<=0
            ratio=np.min(old[bad]/np.maximum(1.e-15,old[bad]-z[bad]))
            q[active]=old+ratio*(z-old)
            q[q<1.e-12]=0
            active=[j for j in active if q[j]]
        residual=X.T@(target-X@q)-penalty*q
    return q


def public_design():
    # Low discrepancy diagnostic words, independent of every paid or scored case.
    primes=(2,3,5,7,11,13,17,19,23,29,31,37,41,43)
    i=np.arange(1,193)[:,None]
    cells=(np.mod(i*np.sqrt(primes),1)*75).astype(int)
    words=np.stack([cells%25,1+cells//25],axis=-1)
    return np.vstack((design(words[:96,:10]),design(words[96:])))/MAX


def snap_predict(answers,groups,design):
    # Rao-Blackwellize the unknown member labels inside each paid signature.
    prototypes=np.array([design[:,g].mean(1) for g in groups]).T
    Q=np.zeros((len(answers),len(groups)),dtype=float)
    weights=np.array([w for _,_,w in answers],dtype=float)
    for i,(den,choice,_) in enumerate(answers):
        for j,q in choice:
            Q[i,j]=q/den
    posterior=(weights/weights.sum())@Q
    wanted=prototypes@posterior
    errors=np.concatenate([np.square(Q[a:a+64]@prototypes.T-wanted).mean(1)
                            for a in range(0,len(Q),64)])
    k=int(np.argmin(errors))
    # Use a feasible set of paid signatures and a central member in each one.
    # No claim that this member or an unobserved answer is identified.
    terms=[]
    for j in np.flatnonzero(Q[k]):
        indices=groups[j]
        err=np.square(design[:,indices]-prototypes[:,j,None]).mean(0)
        terms.append((indices[int(err.argmin())],float(Q[k,j])))
    return terms


def compress(columns,target,public,mean):
    # Match regularized conditional means on a separate quadrature while
    # giving paid measurements much larger precision. The graph is frozen.
    mat=np.vstack([columns*24,public])
    goal=np.r_[target*24,public@mean]
    solution=positive_fit(mat,goal,1.e-5,steps=16)
    if not solution.any():
        solution[int(mean.argmax())]=1
    return solution/solution.sum()


def slide_search(raw,y,stats):
    # Exact scale screening followed by bounded, deterministic beam search.
    d=MAX[NS:]
    scales,_,_=totals(y,112,1472)
    rawc,groups=clusters(raw)
    stats.update(slide_scales=len(scales),slide_signatures=len(groups),beam=0,
                 slide_hits=0,slide_unknown=True)
    # Same measured signature includes the full-scale anchor.
    idx=np.array([g[0] for g in groups])
    sizes=np.array(list(map(len,groups)))
    residual=raw-y[:,None]*d/1000
    X=raw/d
    prior=positive_fit(X,y/1000.,.0003)
    prior/=max(prior.sum(),1.e-12)
    # Whiten residuals by the prior second moment of a remaining atom.
    cov=residual@residual.T/len(d)
    eig,Q=np.linalg.eigh(cov)
    Z=(Q/np.sqrt(eig+.001)).T@residual[:,idx]
    g=len(groups)
    p=np.array([prior[m].sum() for m in groups])
    weight=np.arange(1,9)
    ch=np.repeat(np.arange(g),8)
    gain=np.tile(weight,g)
    atom=Z[:,ch].T*gain[:,None]
    center=Z@sizes/sizes.sum()
    # Construct mixtures from largest to smallest integral weight.
    counts=np.zeros((1,g),dtype=np.int16)
    used=np.zeros_like(counts)
    last=np.array([8])
    last_index=np.array([-1])
    predicted=np.zeros((1,len(y)))
    support=np.zeros(1,dtype=int)
    for k in range(8):
        remain=7-k
        stats["beam"]+=len(counts)*len(ch)
        shift=atom+remain*.5*(gain[:,None]+1)*center
        cost=(np.sum(predicted**2,axis=1)[:,None]+np.sum(shift**2,axis=1)[None,:]+
              2*predicted@shift.T)
        cost/=1+remain*(gain+1)*(2*gain+1)/6
        cost-=.4*np.log(.02+p[ch])
        eligible=(last[:,None]>gain)|((last[:,None]==gain)&(last_index[:,None]<=ch))
        eligible&=used[:,ch]<sizes[ch]
        # A legal continuation cannot exceed the previous weight. Reject
        # branches whose possible denominator interval contains no legal scale.
        partial=support[:,None]+gain*d[idx[ch]]
        lo=np.searchsorted(scales,partial+14*remain)
        hi=np.searchsorted(scales,partial+23*remain*gain,side='right')
        eligible&=lo<hi
        cost[~eligible]=np.inf
        width=min(24,int(eligible.sum()))
        if width==0:
            return prior
        pick=np.argsort(cost.ravel(),kind='stable')[:width]
        parent,choice=np.divmod(pick,len(ch))
        last=gain[choice]
        last_index=ch[choice]
        counts=counts[parent].copy()
        used=used[parent].copy()
        counts[np.arange(width),last_index]+=last
        used[np.arange(width),last_index]+=1
        predicted=predicted[parent]+atom[choice]
        support=support[parent]+last*d[idx[last_index]]
    totals_found=counts@d[idx]
    predictions=counts@rawc.T
    good=np.all(np.abs(2000*predictions-2*totals_found[:,None]*y)
                <=totals_found[:,None]-y%2,axis=1)
    stats["slide_hits"]=int(good.sum())
    if not np.any(good):
        return prior
    relative=(counts[good]/totals_found[good,None]).mean(0)
    mean=np.zeros(100)
    for z,m in zip(relative,groups):
        mean[m]=z*d[m]/len(m)
    return mean


def fit(rows,*,search=None):
    # The word meter charges denominator tests, each DFS partial assignment,
    # all proposed beam extensions including the rejected ones, every public
    # probe, and upper bounds on positive-fit iterations and reconstruction.
    if not 2<=len(rows)<=32:
        raise ValueError('expected a paid prefix with both calibration anchors')
    words,values=zip(*rows)
    y=np.array(values,dtype=int)
    if y[0] not in (0,1000) or y[1]!=1000-y[0]:
        raise ValueError('calibration anchors')
    if y[0]==1000:
        y=1000-y
    stats=dict(words=len(y),branches=0,profiles=0,capped=False,
               worlds=0,slide_unknown=True,method="static")
    if np.array_equal(y,np.rint(np.array([w[-1][0] for w in words])*1000/24)):
        return [(568,1.)],stats
    raw=design(words)
    public=public_design()
    stats['words']+=(len(y)+len(public))*568+57*len(y)
    if search is None:
        search=snap_search
    candidates,groups=search(raw[:,:NS],y,stats)
    stats['words']+=stats['branches']*len(y)
    if candidates:
        result=snap_predict(candidates,groups,public)
        stats.update(method="snap_grouped")
        stats['words']+=len(public)*(len(candidates)+2*NS)
    elif stats['snap_scales'] and stats['capped']:
        stats.update(method="snap_unresolved")
        X=raw[:,:NS]
        mean=positive_fit(X,y/1000.,.0001)
        coeff=compress(X,y/1000.,public[:,:NS],mean)
        result=[(int(i),float(coeff[i])) for i in np.flatnonzero(coeff)]
        stats['words']+=96*len(y)+33*(len(public)+len(y))
    else:
        mean=slide_search(raw[:,NS:],y,stats)
        coeff=compress(raw[:,NS:]/MAX[NS:],y/1000.,public[:,NS:],mean)
        result=[(NS+int(i),float(coeff[i])) for i in np.flatnonzero(coeff)]
        stats.update(method="slide_beam" if stats['slide_hits'] else "slide_regularized")
        stats['words']+=(1361+stats["beam"]+24+96)*len(y)+33*(len(public)+len(y))
    if len(result)>16 or stats['words']>10000000:
        raise ValueError('budget')
    return result,stats
