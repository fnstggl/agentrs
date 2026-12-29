"""Fixed-initial-state experiment with unlabeled noisy banks and new operations."""
import numpy as np
import panels
from mixtures import materialize

OPS=(lambda a,b: np.sin(b)*np.tanh(a-b),
     lambda a,b: np.log1p(a**2+b**2)*np.sin(a),
     lambda a,b: np.sign(b)*np.abs(a)**.5,
     lambda a,b: np.arctan2(a-b,1+a*b),
     lambda a,b: np.minimum(a*b,b+.3),
     lambda a,b: np.sin(2*b)*np.exp(-.3*(a-b)**2),
     lambda a,b: np.tanh(a+np.cos(3*b)),
     lambda a,b: np.cos(np.hypot(a,b)*2.1))


if __name__=='__main__':
    panels.NEW=OPS
    np.savez('fourth.npz',**materialize(9400001,80,True,'peer'))
