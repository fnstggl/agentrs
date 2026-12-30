"""Independent arithmetic, re-read all receipts, match exported predictions."""
import sys,json,hashlib
from collections import Counter
from itertools import combinations
import numpy as np
from .locked import draw,SETTINGS,grid,LAYOUTS
from circuits.laws import learn
from lab.junction_episode import calibrate,menu,acquire,digest
from lab.junction_vm import emit
from lab.graph import Program

def resistance(edges,X,s,t):
    m=max(max(e) for e in edges)+1
    # Cramer's rule, assembled by directed contributions without incidence matrices.
    L=np.zeros((len(X),m,m))
    for (i,j),r in zip(edges,X.T):
        for a,b in [(i,j),(j,i)]:
            L[:,a,a]+=1/r
            L[:,a,b]-=1/r
    def det(*gone):
        stay=[i for i in range(m) if i not in gone]
        return np.linalg.det(L[:,stay][:,:,stay])
    return det(s,t)/det(t)

def symbolic(model,plan,X):
    d,den,nums=model
    mode,tree=plan
    def poly(weights,p):
        return sum(np.prod(X[:,cols],1) for w,cols in zip(weights,combinations(range(5),p)) if w)
    D=poly(den,d)
    U=[poly(n,d+1)/D for n in nums]
    if mode=='bare':return U[tree]
    if mode=='factor':
        keys=list(zip(*nums))
        U=[poly([k==g for k in keys],d+1)/D for g in sorted(set(keys)) if any(g)]
    if mode=='inverse':
        U=[sum(U)/2-u for u in U]
    U.extend([X[:,5],X[:,6]])
    def run(t):
        if isinstance(t,int):return U[t]
        op,i,j=t
        a,b=run(i),run(j)
        return a+b if op==0 else a*b/(a+b)
    return run(tree)

def unpack(x):
    return tuple(map(unpack,x)) if isinstance(x,list) else x

def verify(row,laws):
    h,k=row['h'],row['kind']
    control=k in ('keep','reverse')
    edges,(i,j,l)=draw(h,'bridge' if control else k)
    sink=1+max(max(e) for e in edges)
    def target(X):
        if control:return resistance(edges,X[:,:5],0,1)*(-1 if k=='reverse' else 1)
        return resistance(edges+[(j,sink),(l,sink)],X,i,sink)
    G=grid()
    Y=target(G)
    B=np.stack([resistance(edges,SETTINGS,a,b) for a,b in combinations(range(3),2)],1).flatten()
    rng=np.random.default_rng(h+1)
    pairs=row['pairs']
    assert [a for a,b in pairs[:8]]==[3*v+r%3 for r,v in enumerate(rng.permutation(243)[:8])]
    def check(bundle,y):
        assert len(set(a for a,b in bundle))==len(bundle)
        for a,b in bundle:assert abs(y[a]-b)<5.1e-11
    check(pairs,B)
    if 'failure' in row:return dict(h=h,kind=k,failure=row['failure'])
    fit=row['loads']
    later=row['later']
    assert len(pairs)+len(fit)==16 and len(later)==16
    check(fit+later,Y)
    rest=rng.permutation(np.setdiff1d(np.arange(len(G)),[a for a,b in fit]))
    assert list(rest[:16])==[a for a,b in later]
    ask=rest[16:]
    # Replay with paid readings only, enforce forecast before reveal.
    queue=list(zip(pairs[8:]+fit,row['experiments']+row['load_forecasts']))
    def meter(kind,index,pre):
        (a,b),log=queue.pop(0)
        assert index==a and pre==log
        return b
    w=Counter()
    paid,opts,_=calibrate(SETTINGS,pairs[:8],meter,w)
    assert json.loads(json.dumps(opts[0]))==row['model']
    plans,P=menu(opts[0],laws,G,'factor',w)
    seen,_,ix=acquire(P,len(fit),meter,w)
    assert not queue and json.loads(json.dumps(plans[ix]))==row['plan']
    assert w==Counter(row['work'])
    Z=np.exp(np.random.default_rng(h+90000).uniform(np.log(.25),np.log(8),(128,7)))
    truth=target(Z)
    resp=symbolic(row['model'],row['plan'],Z)
    err=abs(resp-abs(truth))/abs(truth)
    out=dict(h=h,kind=k,continuous=float(np.mean(err<1e-6)),worst=float(err.max()),
             checked=len(ask),pre=len(pairs)-8+len(fit),vm=0,changed=row['changed'])
    assert row['16']['live']['vm']==row['32']['live']['vm']
    for n,paid in [('16',fit),('32',fit+later)]:
        idx=[a for a,b in paid]
        y=np.array([b for a,b in paid])
        for name,entry in row[n].items():
            if 'vm' not in entry:continue
            if name.endswith('_locked'):src=row['16'][name[:-7]]
            elif name in ('live','cut','restored'):src=row
            else:src=entry
            vm,edge=emit(src['model'],unpack(src['plan']),laws,G,name=='cut')
            assert hashlib.sha256(vm.encode()).hexdigest()==entry['vm']
            if name=='live':
                assert edge==row['edge']
                assert entry==row[n]['restored']
                assert (entry['vm']!=row[n]['cut']['vm'])==row['changed']
            vals=np.array(Program.load(vm).run(list(range(len(G)))))/1e7
            a,b=entry['head']
            pred=a*vals[ask]+b
            assert digest(pred)==entry['hash']
            # Check the normal equations and uniqueness in prediction space.
            v=vals[idx]
            diff=a*v+b-y
            assert max(abs(diff.sum()),abs(diff@v))<1e-7
            if np.ptp(v):
                wgt=((v-v.mean())@(y-y.mean()))/((v-v.mean())@(v-v.mean()))
                np.testing.assert_allclose(pred,wgt*(vals[ask]-v.mean())+y.mean(),atol=1e-7)
            assert entry['within']==np.mean(abs(pred-Y[ask])/abs(Y[ask])<.01)
            out['vm']+=1
    return out

if __name__=='__main__':
    laws,_=learn()
    for path in sys.argv[1:]:
        for line in open(path):
            print(json.dumps(verify(json.loads(line),laws)),flush=True)
