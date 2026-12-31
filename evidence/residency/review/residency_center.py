"""Reconstruct the multi-start Center criterion and fit, conditional on paid replies."""
import numpy as np
if __package__:
    from . import residency_math as m
else:
    import residency_math as m

check=m.check


def lags(x,y):
    if not x:
        return [0,0]
    target=np.array(y)^y[0][0]
    return [int(np.count_nonzero(m.traces([k,[]],x)[0]!=target)) for k in range(2)]


def stored(mode,x,y):
    """Rebuild the compact records by searching for the last placement backwards."""
    result=[]
    for j,(row,bits) in enumerate(zip(x,y)):
        age=[]
        for tag,h in zip(row,bits):
            if tag in age:
                latest=len(age)-age[::-1].index(tag)-1
                due=age[latest:][::-1]
                if len(due)>4:
                    if h:
                        return None
                elif len(due)<=2:
                    if not h:
                        return None
                else:
                    result.append([j,h,*due,*([20]*(4-len(due)))])
            elif h:
                return None
            if mode==3 and tag in age:
                age.remove(tag)
            if mode==3 or not h:
                age.append(tag)
    return result


def viable(x,y):
    target=(np.array(y)^y[0][0]).tolist()
    result={}
    for mode in (2,3):
        checks,impossible=m.candidate_examples(mode,x,target)
        listed=stored(mode,x,target)
        check(bool(impossible)==(listed is None),'hard exclusion')
        if listed is not None:
            check(len(listed)==len(checks),'observation count')
            result[mode]=listed
    return result


class Score:
    def __init__(self,measurements):
        self.lookups=[]
        for hit in (False,True):
            rows=[v for v in measurements if v[1]==hit]
            if rows:
                indexes,breaks=np.unique([v[0] for v in rows],return_index=True)
                self.lookups.append((hit,indexes,breaks,np.array([v[2:] for v in rows]).T))
        self.total=0

    def cost(self,proposals,separate=False):
        n=len(proposals)
        self.total+=n
        padded=np.pad(proposals,((0,0),(0,1)))
        lo=np.full((n,32),16,dtype=np.int8)
        hi=np.full_like(lo,18)
        parts=[]
        for hit,rows,offset,indices in self.lookups:
            totals=sum(padded[:,i] for i in indices)
            if separate:
                parts.append((19-totals) if hit else (totals-16))
            elif hit:
                lo[:,rows]=np.maximum(16,np.maximum.reduceat(totals,offset,axis=1))
            else:
                hi[:,rows]=np.minimum(18,np.minimum.reduceat(totals,offset,axis=1)-1)
        if not separate:
            parts=[1+hi-lo]
        if not parts:
            return np.zeros(n)
        length=np.concatenate(parts,axis=1)
        gap=np.maximum(0,1-length).sum(1)
        return 100*gap+np.log(3.)*(length==1).sum(1)+np.log(1.5)*(length==2).sum(1)


def ensemble(listed,n,starts,rounds,previous=None):
    score=Score(listed)
    rng=m.generator(270472+n)
    current=rng.integers(4,9,(starts,20),dtype=np.int8)
    if previous is not None:
        current[0]=previous
    initial=m.digest(current.tobytes())
    winners=current.copy()
    best=score.cost(current)
    events=[]
    for _ in range(rounds):
        for j in rng.permutation(20):
            proposals=current[:,None].repeat(5,axis=1)
            proposals[:,:,j]=np.arange(4,9)
            val=score.cost(proposals.reshape(-1,20)).reshape(starts,5)
            pick=np.argmin(val+rng.random((starts,5))*1.e-9,axis=1)
            current[:,j]=4+pick
            selected=val[np.arange(starts),pick]
            better=selected<best
            winners[better]=current[better]
            best=np.minimum(best,selected)
        events.append([float(best.min()),int(np.count_nonzero(best<100))])
    take=(best<100) if best.min()<100 else best<=best.min()+5
    reps=np.unique(winners[take],axis=0)
    values=score.cost(reps)
    # Independent check of all pair distances through sorted coordinate sums.
    weights=np.exp(values.min()-values)
    exact=np.zeros(len(reps))
    for j in range(20):
        histogram=np.bincount(reps[:,j],weights=weights,minlength=9)
        exact+=sum(abs(reps[:,j]-k)*histogram[k] for k in range(4,9))
    dist=np.abs(reps[:,None,:]-reps[None,:,:]).sum(axis=-1)
    # Keep the recorded convention for numerical ties.
    idx=int((dist@weights).argmin())
    check(abs(exact[idx]-exact.min())<1.e-8,'weighted L1')
    loss=float(score.cost(reps[idx:idx+1])[0])
    log=dict(calls=score.total,initial=initial,offers=m.digest(winners.tobytes()),passes=events,
             best=float(best.min()),accepted=int(take.sum()))
    return loss,reps[idx].tolist(),log


def audit_fit(x,y,arm,name,stats,full=False):
    w=arm['work']
    if name=='old':
        check(arm['spec']==[0,[]] and w==dict(proposals=1),'immediate')
        return
    errors=lags(x,y)
    check(w['errors']==errors,'lags')
    if min(errors)==0 or name=='both':
        check(arm['spec']==[int(np.argmin(errors)),[]] and w==dict(proposals=2,errors=errors),'control precedence')
        return
    mode,weights=arm['spec']
    offers=viable(x,y)
    reports=w['solvers']
    check(set(reports)==set(map(str,offers)) and mode==min(offers,key=lambda s:reports[str(s)]['loss']),
          'policy choice')
    z=reports[str(mode)]
    cost=Score(offers[mode]).cost(np.array([weights],dtype=np.int8),name=='separate')
    check(z['loss']==float(cost[0]),'selected objective')
    target=np.array(y)^y[0][0]
    spans=(m.traces(arm['spec'],x)==target).all(2).sum(0)
    check(z['spans']==spans.tolist() and z['consistent']==bool(spans.all())
          and z['marginal']==int(spans.prod()),'selected likelihood')
    stats['fit_criteria']+=1
    for i,rows in offers.items():
        q=reports[str(i)]
        check(len(rows)==q['checks'],'intervals')
        if name=='six':
            check(weights==[6]*20 and q['calls']==2,'fixed')
        if name=='center' and full:
            val,v,log=ensemble(rows,len(x),96,6)
            log['calls']+=1
            check(val==q['loss'] and all(log[k]==q[k] for k in log) and
                  (i!=mode or v==weights),'center search')
            stats.update(center_replays=1,center_candidates=log['calls'])
