"""Enumerate distinct references and infer a surface assignment under each."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from lab.waypoint import representatives
from .links import sites,join
from .linear import covariance,basis,optimize
from .records import require,digest


def operands(x,code):
    cmd=np.asarray(x,dtype=np.int32)[:,1:]
    positions=sites(x)
    read=np.asarray(code[:2])
    write=np.asarray(code[2:])
    saved=positions[:,0].copy()
    refs=[]
    last=4
    for i,move in enumerate(cmd.T):
        old,new=positions[:,i],positions[:,i+1]
        branch=(last==move).astype(np.int32)
        refs.append(np.where(read[branch],saved,old))
        choice=write[branch]
        saved=np.where(choice==1,old,np.where(choice==2,new,saved))
        last=move
    return positions[:,1:],np.stack(refs,axis=1)


def derive(x,y):
    out=[]
    # Commissioning constrains the sign and no relative material class.
    # A singleton at a stationary launch supplies no survey orientation.
    x=x[2:]
    d=np.abs(y[2:])
    basis_cache=None
    for code in representatives():
        a,b=operands(x,code)
        z=join(a,b,d)
        if z is None:
            continue
        ix,mat=basis(z)
        if basis_cache is None:
            c=covariance()
            factor=cho_factor(c[np.ix_(ix,ix)])
            basis_cache=ix,factor,c[:,ix]
        known,factor,cross=basis_cache
        require(np.array_equal(ix,known),'fixed support')
        weights=cho_solve(factor,mat)
        rng=np.random.default_rng(46500+(len(x)+2)*3)
        signs,search=optimize(mat.T@weights,rng,32)
        values=np.zeros(576,np.int8)
        values[ix]=mat@signs
        prior=cross@(weights@signs)
        require(np.allclose(prior[ix],values[ix]) and np.all(values[a]*values[b]==3-2*d),
                'conditional projection')
        record=dict(code=list(code),search=search,orientation=signs.astype(int).tolist(),
            support=len(ix),components=len(signs),bits=digest(values.tobytes()),
            energy=float(min(search['energies'])),prediction=digest(prior.tobytes()))
        out.append((record,values,prior))
    require(out,'empty grammar')
    return out


def masks(inputs,n,folds=4):
    # Hold out assigned signs for ranking only. This is a heuristic
    # leave-out criterion because the orientations used all observations.
    ids=np.flatnonzero(inputs[0])
    tags=np.random.default_rng(89801+n).permutation(len(ids))%folds
    frames=np.repeat(inputs[:,None,:],folds+1,axis=1)
    for j in range(folds):
        frames[:,j+1,ids[tags==j]]=0
    return frames


def ranking(frames,logits):
    visible=frames[:,:1]!=0
    hidden=visible&(frames[:,1:]==0)
    target=frames[:,:1]
    scores=np.logaddexp(0.,-target*logits[:,1:])*hidden
    loss=scores.sum((1,2))/visible.sum((1,2))
    field=np.where(visible[:,0],target[:,0],logits[:,0])
    return loss,(field>0).astype(np.int8)
