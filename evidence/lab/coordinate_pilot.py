import json
from .coordinate_trial import source
from .coordinate_fit import learn,practice
from .coordinates import canonical,recover
import numpy as np

if __name__=='__main__':
    e,z,w,_=source()
    for n in (48,96,192):
        Y=practice(z,np.random.default_rng(n),n)
        status=recover(Y)[1]
        a,b,log=learn(Y,n)
        def found(x):
            return int(sum(any(np.array_equal(i,j) for i in canonical(z).T) for j in x.T))
        print(json.dumps(dict(n=n,old=status,linear=found(b),after=found(a),work=log)))
