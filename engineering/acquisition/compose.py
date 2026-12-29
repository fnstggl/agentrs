"""Recover reusable response partitions from incomplete, recoded interventions.
No action features, task or module identifiers enter the learner. A small constructed
environment with hidden shareable parts. The learner has a supplied factorization prior.
"""
from itertools import permutations
import json, sys, time
from pathlib import Path
import numpy as np
from belief import SPLIT, Session, norm
from study import generate, scores

def bank(domain,seed,n=12):
    # A component is a fixed yes/no fact about the reply to each command.
    # Retain nonconstant, distinct balanced-enough components. Host only.
    _,data=generate(domain,seed,n*6)
    out=[]
    for y in data:
        v=SPLIT[len(out)%3,y]
        if 8<=v.sum()<=24 and all(0<(v!=w).sum()<32 for w in out):
            out.append(v)
        if len(out)==n: return np.stack(out)
    raise RuntimeError("Too few distinct responsive components")

def task_set(seed,n=48):
    r=np.random.default_rng(seed)
    left,right=[bank(d,seed+j*5000) for j,d in enumerate(('relay','sqlite'))]
    new=np.concatenate([bank(d,seed+j*5000+1721) for j,d in enumerate(('relay','sqlite'))])
    seen=np.concatenate([left,right])
    def encode(a,b):
        codes=r.permuted(np.tile(np.arange(4),(len(a),1)),axis=1)
        return np.take_along_axis(codes,2*a+b,1)
    # Each within-source pair exactly once. Never practice a cross-source pair.
    ii,jj=np.triu_indices(len(left),1)
    p=r.permutation(len(ii)*2)
    h=encode(np.vstack([left[ii],right[ii]]),np.vstack([left[jj],right[jj]]))[p]
    mask=r.random(h.shape).argsort(axis=1)<20
    h=np.where(mask,h,-1)
    idx=r.permutation(len(left)**2)[:n]
    i,j=idx//len(left),idx%len(left)
    k=r.integers(len(new),size=n)
    test={'cross':encode(left[i],right[j]),'partial':encode(left[i],new[k]),
          'fresh':encode(new[i],new[len(left)+j])}
    # A stable hidden API but independent probe/target partitions on every recipient.
    return h,seen,test,r.random((n,32)).argsort(1)

def features(h,merge=True):
    # Three possible balanced binary recodings, polarity unknown. Missing = 0.
    T=(2*SPLIT[:,h]-1)*(h>=0)[None]
    t=T.reshape(-1,h.shape[1]).astype(float)
    if not merge: return t,np.ones(len(t))
    available=(t!=0).astype(float)
    common=available@available.T
    agreement=t@t.T
    distinct=np.tile(np.arange(len(h)),3)
    compatible=(common>=9)&(np.abs(agreement)==common)&(distinct[:,None]!=distinct)
    weights=compatible*np.exp2(.45*(common-12))
    numerator=(weights*np.sign(agreement))@t
    denom=weights@available
    inferred=numerator/(denom+.15)
    return np.where(available,t,inferred), .05+compatible.sum(1)

class Parts(Session):
    """Use the same inference and planner as belief.py on a learned response table."""
    def __init__(self,bank,perm,reject=False):
        f,v=bank
        # Unknown component is represented by an uninformative action model.
        u=(.5+.495*f[:,perm].T)
        self.positive=np.column_stack([u,1.-u,np.full(32,.5)])
        mass=.16 if reject else .002
        self.weights=np.r_[norm(np.tile(v,2))*(1-mass),mass]
        self.like=np.ones((3,len(self.weights)))
        self.used=set()

class Whole:
    """Bayesian retrieval. All 24 alignments of every past task. Marginalize unknown rows."""
    def __init__(self,history,perm):
        maps=np.asarray(list(permutations(range(4))))
        y=maps[:,history[:,perm]].reshape(-1,len(perm))
        m=np.tile(history[:,perm]<0,(len(maps),1))
        self.obs=np.where(m,4,y)
        self.w=np.ones(len(y))/len(y)
        self.p=np.vstack([.98*np.eye(4)+.005,np.full(4,.25)])
    def forecast(self):
        return np.stack([np.bincount(z,self.w,minlength=5) for z in self.obs.T])@self.p
    def see(self,i,y):
        self.w=norm(self.w*self.p[self.obs[:,i],y])

def play(s,y,active=False):
    out=[]; actions=[]
    t=np.arange(20,32)
    for j in range(9):
        p=s.forecast()
        out.append(scores(p[t],y[t]))
        if j==8: break
        if active:
            a=np.array([i for i in range(20) if i not in s.used])
            idx=int(a[np.argmax(s.utility(a,t))])
        else: idx=j
        actions.append(idx)
        s.see(idx,int(y[idx]))
    return out,actions

def prefix_check(f,q,Y):
    # Keep probe order fixed. Only the stored likelihood of the first four changes.
    a,b=Parts(f,q,True),Parts(f,q,True)
    for i in range(4): a.see(i,int(Y[i]))
    b.used=set(a.used)
    c=Parts(f,q,True)
    for i in range(4): c.see(i,int(Y[i]))
    for i in range(4,8):
        for t in (a,b,c): t.see(i,int(Y[i]))
    assert np.array_equal(a.forecast(),c.forecast())
    return scores(b.forecast()[20:],Y[20:])[0]

def run(seed,n=48):
    start=time.process_time()
    h,seen,test,perm=task_set(seed,n)
    t0=time.process_time()
    shuffled=np.stack([np.random.default_rng(seed+23+i).permutation(z) for i,z in enumerate(h)])
    models={str(k):features(h[:k]) for k in [4,16,64,132]}
    models['broken']=features(shuffled)
    models['crossed']=features(h[:,np.random.default_rng(seed+974).permutation(32)])
    models['unmerged']=features(h,False)
    models['oracle']=(2*seen-1,np.ones(len(seen)))
    out=dict(seed=seed,n=n,cpu_fit=time.process_time()-t0,sets={})
    for task,examples in test.items():
        z=out['sets'][task]={}
        for a in [*models,'whole','robust','active','oracle_active']:
            t0=time.process_time()
            data=[]; actions=[]
            for Y,q in zip(examples,perm):
                name={'active':'132','robust':'132','oracle_active':'oracle'}.get(a,a)
                s=Whole(h,q) if a=='whole' else Parts(models[name],q,a in ['active','robust'])
                scores_,act=play(s,Y[q],a.endswith('active'))
                data.append(scores_)
                actions.append(act)
            m=np.array(data)
            z[a]=dict(nll=m[:,:,0].mean(0).round(7).tolist(),accuracy=m[:,:,1].mean(0).round(7).tolist(),
                      last=m[:,-1,0].round(6).tolist(),cpu=time.process_time()-t0,trace=actions[0])
        t0=time.process_time()
        er=[prefix_check(models['132'],q,Y[q]) for Y,q in zip(examples,perm)]
        z['robust']['erase_nll']=float(np.mean(er))
        z['robust']['check_cpu']=time.process_time()-t0
        print(task,{k:round(v['nll'][-1],4) for k,v in z.items()},round(time.process_time()-start,2),flush=True)
    out['cpu']=time.process_time()-start
    return out

if __name__=='__main__':
    Path(sys.argv[3]).write_text(json.dumps(run(int(sys.argv[1]),int(sys.argv[2])))+'\n')
