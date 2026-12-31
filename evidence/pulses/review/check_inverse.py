"""Independent public-observation loss, initial proposals and retained-choice check."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import check_traces as t,check_variance as v
else:
    import check_traces as t,check_variance as v

check=t.check
PAIRS=('passive','coverage','variance','star')
X,Y=np.triu_indices(16,1)


def losses(energy,y):
    # The displayed values are polarity normalized. Treat unit slope
    # regularization as one extra linear observation.
    n=len(y)
    x=np.asarray(energy)/1024
    sx=x.sum(1)
    sy=y.sum()
    slope=(n*(x@y+1)-sy*sx)/(n*(np.sum(x*x,axis=1)+1)-sx*sx)
    offset=(sy-sx*slope)/n
    err=y-offset[:,None]-x*slope[:,None]
    return np.sum(err**2,axis=1)+(slope-1)**2


def static(x,y):
    vals=[t.NORMAL[j:]+t.NORMAL[:j] for j in range(16)]
    z=[[t.energy('Rotate',u,w) for w in x] for u in vals]
    return vals,losses(z,y)


def profiles(work,offers,cost):
    n=work['active']
    m=work['distinct']
    j=128+min(8,n)
    check(1<=n<=64 and n<=m<=64+j+65 and work['restarts']==j,'retention')
    for name,starts,steps in [('early',64,24),('late',j,32)]:
        p=work[name]
        check(p['total']==steps*starts and len(p['moves'])==steps and all(
              0<=k<=starts for k in p['moves']) and p['best']>=0,'refinement')
        cost.update(updates=p['total'],accepted=sum(p['moves']))
    a=[work['before']]+work['integer']
    check(work['columns']==min(m,8)*65*32 and len(a)==33,'column trials')
    check(all(p+1e-9>=q for p,q in zip(a,a[1:])) and
          abs(a[-1]-offers['extended'][1])<1e-8 and
          abs(work['initial']-offers['nonlinear'][1])<1e-8 and
          a[0]<=min(offers[k][1] for k in ('nonlinear','spectral','random'))+1e-8,
          'trajectory')
    cost.update(evaluations=work['columns'])


def retained(x,y,f,work):
    sign=1 if y[0]>=0 else -1
    y=sign*np.array(y)
    vectors,z=static(x,y)
    b=f['bill']
    check(np.max(np.abs(z-b['controls']))<1e-8,'rotation')
    initial='Plain' if sign==1 else 'Invert'
    idx=int(np.argmin(z))
    choices=dict(base=(initial,vectors[0],z[0]),static=('Rotate' if idx else initial,vectors[idx],z[idx]))
    method=('random','spectral','nonlinear','extended')
    rng=np.random.default_rng(84461)
    for law in t.LAWS[3:]:
        u=b['trials'][law]
        offers=u['offers']
        check(set(offers)==set(method),'offers')
        profiles(u['profile'],offers,work)
        mu,F=v.features(x,law)
        U=np.linalg.cholesky(F@F.T+.14**2*np.eye(len(F)))
        coeff=np.linalg.solve(U,y-mu)
        beta=np.linalg.solve(U,F).T@coeff
        evidence=.5*(coeff@coeff)+np.log(np.diag(U)).sum()
        check(abs(evidence-u['evidence'])<1e-7 and
              abs(40+F[0,0]*beta[0]-u['offset'])<1e-7,'moments')
        diag=v.MU2*(1+beta[1]/np.sqrt(300))+beta[2:18]*np.sqrt(v.SCALE2*(v.MU4-v.MU2**2))
        Q=np.diag(diag)
        Q[X,Y]=Q[Y,X]=np.sqrt(v.SCALE2)*v.MU2*beta[18:]
        e,axes=np.linalg.eigh(Q)
        a=axes[:,-1]*np.sqrt(max(e[-1],0))
        reported=np.array(offers['spectral'][0])
        check(np.max(np.abs(np.rint(np.clip(32*abs(a),8,32))-abs(reported)))==0,
              'magnitude')
        signed=np.sign(reported[np.abs(a)>1e-8]*a[np.abs(a)>1e-8])
        check(len(set(signed))<=1,'relative direction')
        work.update(spectral_unresolved=int((np.abs(a)<=1e-8).sum()))
        def draw():
            return rng.choice([-1,1],size=(64,16))*rng.integers(8,33,size=(64,16))
        prior=draw()
        rng.random((64,16))
        rng.standard_normal((64,16))
        draw()
        prior*=np.sign(prior[:,0:1])
        quad=np.stack([v.moments(tuple(w),law) for w in x])
        terms=np.column_stack([prior*prior,prior[:,X]*prior[:,Y]])
        score=losses(terms@quad.T,y)
        check(offers['random'][0]==prior[score.argmin()].tolist(),'prior winner')
        for label in method:
            vector,c=offers[label]
            check(len(vector)==16 and all(type(j) is int and abs(j)<=32 for j in vector),'vector')
            actual=losses([[t.energy(law,vector,w) for w in x]],y)[0]
            check(abs(c-actual)<1e-8,'offered loss')
            if label not in choices or choices[label][2]>c:
                choices[label]=(law,vector,c)
        work.update(random=64,offered=4)
    choices['protected']=choices['static'] if z[idx]<=.06*len(x) else choices['extended']
    for name,(law,vector,value) in choices.items():
        actual=f['models'][name]
        check([law,vector]==[actual['kind'],actual['v']] and abs(value-actual['loss'])<1e-8,
              'model choice')
    work.update(retained=len(choices),rotations=16,protected=int(z[idx]<=.06*len(x)))


def review(folder,buyer):
    rows=t.archive(folder,'tapes',buyer)
    fits=t.archive(folder,'inverse',buyer)
    work=Counter()
    for r,f in zip(rows,fits,strict=True):
        x,y=t.evidence(r,buyer)
        for n in (16,32):
            retained(x[:n],y[:n],f['caps'][str(n)],work)
    return dict(archives=[t.sha(rows),t.sha(fits)],work=work)


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('pulses')
    print(t.canonical({b:review(root,b) for b in sys.argv[2:] or PAIRS}).decode())
