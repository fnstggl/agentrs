"""An exact two-state monitor and an independent tape of noisy terminal readings."""
import numpy as np
from .records import require,archive,measure,LAWS
from .port import OPEN,word


def install(g,k):
    require(k in LAWS,'law')
    rng=np.random.default_rng(g)
    gains=np.array([-4,-2,2,4])[rng.integers(4,size=8)].tolist()
    rho=3+int(rng.integers(2))
    a=40+10*int(rng.integers(3))
    b=34*(1-2*int(rng.integers(2)))
    if k in ('Keep','Invert'):
        gains=[4]*8
        b=34 if k=='Keep' else -34
    return dict(gains=gains+[4],rho=rho if k in ('Filter','Flux') else 0,
                change=k=='Flux',a=a,b=b)


def monitor(env,w):
    # Sum the four unnormalized joint masses before quantizing.
    z=0
    out=[]
    for token in w:
        j,t=divmod(token,4)
        e=(2*(t%2)-1)*env['gains'][j]
        total=mean=0
        for old in (-1,1):
            for new in (-1,1):
                target=old*new if env['change'] and t>=2 else new
                v=(32+old*z)*(5+env['rho']*old*new)*(5+e*target)
                total+=v
                mean+=new*v
        z=(1 if mean>=0 else -1)*((64*abs(mean)+total)//(2*total))
        require(-32<=z<=32,'state')
        out.append(z)
    return out


def probabilities(env,w):
    return [(32*env['a']+env['b']*z)/3200 for z in monitor(env,w)]


def port(env,uniform):
    j=0
    def reply(w):
        nonlocal j
        word(w)
        require(j<32 and (j>=2 or w==OPEN[j]),'order')
        p=probabilities(env,w)
        y=(uniform[j]<p).astype(int).tolist()
        j+=1
        return y
    return reply


def device(g,k):
    return port(install(g,k),np.random.default_rng(g+100000).random((32,8)))


def goals(g,k):
    env=install(g,k)
    x=np.random.default_rng(g+200000).integers(36,size=(128,24)).tolist()
    z=[monitor(env,w) for w in x]
    return dict(x=x,z=z,a=env['a'],b=env['b'])


def emit(g,k):
    q,c=measure(goals,g,k)
    return dict(g=g,k=k,**q,cost=c)


if __name__=='__main__':
    archive('goals',emit)
