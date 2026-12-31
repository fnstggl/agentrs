"""Deterministic local experimental design using only paid scalar observations."""
from itertools import combinations,permutations
import numpy as np

# 0 = no memory, 1 = independent sums of squares, 2 = signed increments.
MODES=np.array([(0,0,0)]+[(1,d,e) for d,e in combinations(range(1,5),2)]+
               [(2,d,e) for d,e in permutations(range(1,5),2)])
BLOCKS=(8,12,16,24,32)
INITIAL=6
CYCLES=14
MENU=224
RIDGE=np.diag([.04]*24+[1.])


def encode(w):
    return ((w>0)@(1<<np.arange(12))+1).tolist()


def unpack(x):
    words=np.asarray(x,dtype=int)
    return np.where(words[...,None]==0,0,2*(((words[...,None]-1)>>np.arange(12))&1)-1).astype('f8')


def basis(x,modes):
    # Per model and path the signal energy is (w.v)^2+(w.z)^2.
    parts=[]
    for m,d,e in modes:
        axes=[]
        for j,k in enumerate((d,e)):
            r=np.zeros_like(x)
            if k:
                r[:,k:]=x[:,:-k]
            main=x+(2*j-1)*r if m==2 else x
            axes.append([main,r if m==1 else np.zeros_like(x)])
        parts.append(axes)
    return np.asarray(parts,dtype='f8').reshape(len(modes),1,2,2,-1,12)


def response(frame,theta,jacobian=True):
    # Energies in noise-standard-deviation units. Absorb gain into each axis.
    w=theta[...,:24].reshape(*theta.shape[:2],2,1,12,1)
    z=(frame@w)[...,0]
    signal=(z*z).sum(axis=(2,3))/160+theta[...,24:25]
    if not jacobian:
        return signal
    gradient=(frame*z[...,None]).sum(3)/80
    d=np.empty((*signal.shape,25))
    d[...,:12]=gradient[:,:,0]
    d[...,12:24]=gradient[:,:,1]
    d[...,24]=1
    return signal,d


def fit(x,y,rng):
    frame=basis(x,MODES)
    raw=np.ravel(y)/160
    mid=raw[:15].mean()
    direction=1 if raw[15:].mean()>mid else -1
    obs=raw*direction
    m=len(MODES)
    theta=np.empty((m,INITIAL,25))
    theta[...,24]=mid*direction
    # The first two starts use opposing choices from two leading eigenvectors.
    power=(obs[15:].mean()-mid*direction)*160
    magnitude=np.sqrt(np.clip(power/np.where(MODES[:,0],3.5,2),12,550))
    residual=obs-obs[15:].mean()
    mat=frame[:,0]
    spectral=(mat.swapaxes(-1,-2)@(mat*residual[:,None])).sum(2)
    vec=np.linalg.eigh(spectral)[1]
    seed=rng.normal(size=(m,INITIAL,2,12))
    for j in range(2):
        seed[:,j,0]=vec[:,0,:,-1-j]
        seed[:,j,1]=vec[:,1,:,-2+j]
    seed/=np.linalg.norm(seed,axis=-1,keepdims=True)
    theta[...,:24]=(seed*magnitude[:,None,None,None]).reshape(m,INITIAL,24)
    damp=np.full((m,INITIAL),.2)
    for _ in range(CYCLES):
        pred,j=response(frame,theta)
        residual=obs-pred
        jt=j.swapaxes(-2,-1)
        normal=jt@j+RIDGE*.1
        rhs=(jt@residual[...,None])[...,0]-.1*(theta@RIDGE)
        step=np.linalg.solve(normal+np.eye(25)*damp[...,None,None],rhs[...,None])[...,0]
        new=np.clip(theta+step,-9.4,9.4)
        new[...,24]=np.clip(new[...,24],-1.5,1.5)
        trial=obs-response(frame,new,False)
        change=(trial*trial-residual*residual).sum(-1)+.1*((new-theta)@RIDGE*(new+theta)).sum(-1)
        accept=change<0
        theta[accept]=new[accept]
        damp=np.clip(damp*np.where(accept,.4,4),.002,50)
    error=((obs-response(frame,theta,False))**2).sum(-1)
    fitted=theta[np.arange(m),error.argmin(1)]
    cost=error.min(1)
    which=np.argsort(cost,kind='stable')[:4]
    mass=np.exp(-np.minimum(100,(cost[which]-cost.min())/10))
    mass=.9*mass/mass.sum()+.025
    _,j=response(frame[which],fitted[which,None])
    j=j[:,0]
    return MODES[which],fitted[which,None],mass,j.swapaxes(-1,-2)@j+RIDGE


def options(rng,modes,theta,mass):
    # Always offer generic dense words. Others excite aligned projections
    # with random perturbations and either independent or lag-linked signs.
    x=rng.integers(0,2,size=(MENU,8,12))*2-1
    size=MENU*3//4
    model=rng.choice(len(modes),size=size,p=mass)
    axes=rng.integers(0,2,size=size)
    axes0=theta[model,0,:24].reshape(-1,2,12)[np.arange(size),axes]
    s=np.where(axes0>0,1,-1)[:,None]
    rate=rng.uniform(.07,.39,size=(size,1,1))
    perturb=np.where(rng.random((size,8,12))<rate,-1,1)
    signs=rng.integers(0,2,size=(size,8))*2-1
    linked=rng.random(size)<.5
    for t in range(1,8):
        lag=modes[model,1+axes]
        ok=linked&(lag>0)&(lag<=t)
        signs[ok,t]=(2*axes[ok]-1)*signs[ok,t-lag[ok]]
    x[:size]=s*perturb*signs[:,:,None]
    return x.astype('f8')


def choose(rng,estimate):
    modes,theta,mass,precision=estimate
    menu=options(rng,modes,theta,mass)
    pred,j=response(basis(menu,modes),theta)
    predicted=pred.reshape(len(modes),MENU,8)
    diff=predicted-np.einsum('m,mnt->nt',mass,predicted)
    j=j.reshape(len(modes),MENU,8,25)
    cov=(j@np.linalg.inv(precision)[:,None])@j.swapaxes(-1,-2)
    joint=cov+diff[...,None]*diff[...,None,:]
    scores=np.linalg.slogdet(np.eye(8)+(joint*mass[:,None,None,None]).sum(0))[1]
    best=int(scores.argmax())
    add=j[:,best]
    precision+=add.swapaxes(-1,-2)@add
    return encode(menu[best]),float(scores[best])


def initial(rng):
    words=[[0]*8,[0]*7+[4096]]
    walsh=np.array([[(-1)**((i&j).bit_count()) for j in range(1,16)] for i in range(16)])
    for _ in range(3):
        z=walsh[rng.permutation(16)][:,rng.permutation(15)[:12]]*(2*rng.integers(0,2,size=12)-1)
        words.extend(encode(z.reshape(2,8,12)))
    return words


def design(ask):
    rng=np.random.default_rng(5692317)
    x,y=[],[]
    def purchase(word):
        x.append(word.copy())
        reading=list(ask(word))
        if len(reading)!=8 or not np.isfinite(reading).all():
            raise ValueError('scalar response')
        y.append(reading)
    for word in initial(rng):
        purchase(word)
    values=[]
    fits=[]
    for n,stop in zip(BLOCKS,BLOCKS[1:]):
        estimate=fit(unpack(x),y,rng)
        modes,_,mass,_=estimate
        fits.append(dict(prefix=n,modes=modes.tolist(),weight=mass.tolist()))
        for _ in range(n,stop):
            word,objective=choose(rng,estimate)
            values.append(objective)
            purchase(word)
    return dict(fits=fits,objective=values,menu_count=MENU*len(values),
                starts=len(MODES)*INITIAL*len(fits),steps=len(MODES)*INITIAL*len(fits)*CYCLES)
