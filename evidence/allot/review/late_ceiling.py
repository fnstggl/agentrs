"""Exact finite upper bound from indistinguishable twins and a shared nine-state output."""
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
import numpy as np
from allot.review import check_orders as a

D=1000000


def vertices(radius):
    """Hit sets at all vertices of the affine-head slabs, in normalized count units."""
    a.check(0<2*radius<D,'tolerance')
    i,j=np.triu_indices(9,1)
    ordinates=[D*t+sign*radius for t in range(9) for sign in (-1,1)]
    pairs=np.array(list(product(ordinates,repeat=2)),dtype='i8')
    u,v=np.tile(pairs,(len(i),1)).T
    left=np.repeat(i,len(pairs))
    right=np.repeat(j,len(pairs))
    den=D*(right-left)
    h=right*u-left*v
    s=v-u
    num=h[:,None]+s[:,None]*np.arange(9)
    near=np.clip((num+den[:,None]//2)//den[:,None],0,8)
    succeeds=abs(near*den[:,None]-num)<=radius*(right-left)[:,None]
    maps=np.where(succeeds,near,9).astype('u1')
    return maps,np.stack([h,s,den],axis=1)


def maximal(maps,used):
    """One representative per nondominated restriction, encoded as per-target bitsets."""
    allowed=np.array([t in used for t in range(10)])
    restricted=np.where(allowed[maps],maps,9)
    unique,indices=np.unique(restricted,axis=0,return_index=True)
    present=[[0]*9 for _ in range(9)]
    chosen=[]
    for i in np.argsort((unique==9).sum(axis=1),kind='stable'):
        same=-1
        for c,t in enumerate(unique[i]):
            if t!=9:
                same &= present[c][t]
        if same:
            continue
        for c,t in enumerate(unique[i]):
            if t!=9:
                present[c][t]|=1<<len(chosen)
        chosen.append(indices[i])
    masks={t:((maps[chosen]==t)@(1<<np.arange(9))).astype('i2') for t in used}
    return masks,chosen


def optimum(obs,radius):
    maps,params=vertices(radius)
    first,i=maximal(maps,{x for x,y in obs})
    second,j=maximal(maps,{y for x,y in obs})
    matrix=np.zeros((len(i),len(j)),dtype='i2')
    for (x,y),weight in obs.items():
        z,w=first[x][:,None],second[y][None,:]
        matrix+=weight*((z|w)!=0)
        matrix+=weight*((z&w)!=0)
    p,q=np.unravel_index(matrix.argmax(),matrix.shape)
    return dict(best=int(matrix[p,q]),sizes=list(matrix.shape),heads=params[[i[p],j[q]]].tolist())


def lower_witness(site,heads,truth):
    """Test the affine heads on the actual binary64 target values using rationals."""
    total=0
    for u,v in zip(*truth,strict=True):
        outcomes=[]
        for c in range(9):
            k=0
            for (h,s,d),amount in zip(heads,[u,v],strict=True):
                response=Fraction(site['offset'])+Fraction(site['scale'])*Fraction(h+c*s,d)
                k+=abs(site['sign']*response-Fraction(amount))<=Fraction(9,10)
            outcomes.append(k)
        total+=max(outcomes)
    return total


def certificate(g):
    goals=a.goals(g)
    spec=a.site(g,'Queue')
    laws=('Queue','Flexible')
    tallies=[a.direct(k,spec['v'],goals) for k in laws]
    obs=Counter(zip(*tallies))
    target=[a.clean(spec,w) for w in tallies]
    deviation=max(abs(Fraction(spec['sign']*q)-Fraction(spec['offset'])-Fraction(spec['scale'])*n)
                  for w,z in zip(tallies,target) for n,q in zip(w,z))
    upper=(Fraction(9,10)+deviation)*D/Fraction(spec['scale'])
    lower=(Fraction(9,10)-deviation)*D/Fraction(spec['scale'])
    ri=int(lower)-1
    ro=int(upper)+2
    result=optimum(obs,ro)
    inner=optimum(obs,ri)
    best=result['best']
    a.check(lower_witness(spec,inner['heads'],target)==best==inner['best'],'relaxation not tight')
    return dict(group=g,goal_hash=a.sha(goals),radii=[ri,ro],pairs=len(obs),bound=best,
                outer_sizes=result['sizes'],inner_witness=inner['heads'])


def run(folder):
    tapes=a.archive(folder,'tapes','late')
    out=[]
    for j,g in enumerate(a.GROUPS):
        x,y=tapes[5*j+3:5*j+5]
        a.check(all(x['data'][key][:24]==y['data'][key][:24] for key in ('x','y')),'prefix')
        a.check(a.site(g,'Queue')['v']==a.site(g,'Flexible')['v'],'projectors')
        out.append(certificate(g))
    return out


if __name__=='__main__':
    print(a.canonical(run(Path(a.__file__).resolve().parents[1])).decode())
