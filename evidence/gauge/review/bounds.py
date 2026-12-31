"""Independent integer lower bounds for calibration and structural uncertainty."""
import numpy as np

D=1600
S=2**32
K=2**15

def weights(p,q):
    grid=np.arange(K+1,dtype=np.int64)
    parts=[]
    for a,b in ((p,q),(D-p,D-q)):
        den=(K-grid)*a+grid*b
        j,r=np.divmod(grid*b*K,den)
        parts.append((j,np.minimum(K,j+1),den-r,r))
    def apply(v):
        accum=0
        for j,k,w,t in parts:
            accum=accum+v[j]*w+v[k]*t
        return accum//(K*D)
    return apply

def testing(options):
    grid=np.arange(K+1,dtype=np.int64)
    v=np.minimum(K-grid,grid)*(S//K)
    ops=[weights(p,q) for p,q in options]
    yield v
    while True:
        v=np.minimum.reduce([o(v) for o in ops])
        yield v

def calibration(limit):
    # Condition on a known mechanism, gains and sign. Expose arbitrary |z|<=limit
    # at each paid step after the compulsory opening. Pair lower and middle a.
    def rates(z):
        return 640+17*z,800+17*z
    opening=[26]+[limit]*7
    operators={z:weights(*rates(z)) for i in set(opening) for z in (-i,i)}
    result={}
    for i,v in enumerate(testing((rates(limit),rates(-limit)))):
        if i in (32,112,176,240):
            for z in reversed([-x for x in opening]+opening):
                v=operators[z](v)
            e=int(v[K//2])
            result[(i+16)//8]=dict(lower=e,bin_error=e/S,mae_floor=(4*e)/(30*S))
        if i==240:break
    return result
if __name__=='__main__':
    for lim in (26,30,31):
        print(lim,calibration(lim))
