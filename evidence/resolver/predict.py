"""Ordered observations update prior predictions of the generic write language."""
import numpy as np
from .induce import forecast,component
from .product import TERMS
from .syntax import rules
from work.route import require,digest,canonical

NAMES = ('live','early','initial','shuffle')


def priors(data,h):
    trace = data['training'][h]['results']
    require([a[0] for a in data['catalog']['classes']]==list(rules()),'grammar')
    cols = [trace[a]['fits'][n]['weights'] for a,n in (
        ('experience','384'),('experience','48'),('experience','0'),('shuffle','384'))]
    p = np.array(cols)
    require((p>0).all() and np.allclose(p.sum(axis=1),1),'prior')
    return p


def propose(prior):
    w = prior[1:].reshape(-1,2).sum(1)
    return [int(j) for j in np.argsort(-w,kind='stable')[:2]]


def condition(x,z,labels,prior):
    a,v = component(x,z,labels,3)
    un = prior*a
    total = un.sum(1)
    require((total>0).all(),'outside grammar')
    laws = un/total[:,None]
    weighted = prior[:,1:].reshape(len(prior),len(rules()),2,1)*v[None]
    terms = weighted.sum(2).reshape(len(prior),-1)
    mass = np.column_stack([un[:,0],terms])/total[:,None]
    require(np.allclose(mass.sum(1),1),'program probabilities')
    return mass,laws,total


class Evidence:
    """Before accept, the caller must record a forecast of the proposed order."""
    def __init__(self,prior):
        self.prior = prior
        self.x,self.y,self.z,self.tape = [],[],[],[]
        self.pending = None
        self.state = None

    def predict(self,w):
        require(self.pending is None and (self.x or w==[]),'order')
        z = forecast([w],TERMS[1:])[0]
        if not self.x:
            prob = np.full(len(self.prior),.5)
        else:
            m,_,_ = self.state
            p = m[:,0]*(w[0]%2 if w else 0)+m[:,1:]@z
            prob = 1-p if self.y[0] else p
        self.pending = (w.copy(),z)
        self.tape.append(dict(n=len(self.x),word=w.copy(),prob=prob.tolist(),
                              responses=digest(z.tobytes())))
        return prob

    def accept(self,y):
        w,z = self.pending
        self.pending = None
        self.x.append(w)
        self.y.append(y)
        self.z.append(z)
        self.state = condition(self.x,np.array(self.z),np.array(self.y)^self.y[0],self.prior)
        m,law,p = self.state
        self.tape[-1].update(receipt=y,prefix=digest(canonical([self.x,self.y])),
                            evidence=p.tolist(),mass=digest(m.tobytes()),weights=law.tolist())

    def absorb(self,x,y):
        for word,label in zip(x,y,strict=True):
            self.predict(word)
            self.accept(label)
        return self.state
