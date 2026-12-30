"""Check inverse semantics against literal evaluation. Prefix alias must split."""
from completion import *
def main():
    r=np.random.default_rng(943)
    all_y=np.arange(256)
    eq=[1<<j for j in range(256)]
    le=[(2<<j)-1 for j in range(256)]
    count=0
    for k in range(7):
        for z in range(256):
            want=[0]*256
            # Compare with scalar definitions, enumerating all b.
            for b in range(256):
                t=(min(z,b),max(z,b),abs(z-b),min(255,z+b),max(z-b,0),(z+b)//2,max(b-z,0))[k]
                want[t]|=1<<b
                count+=1
            assert want==[inverse(k,z,t,eq,le,le[-1]) for t in range(256)]
    x=r.integers(0,256,(16,8),dtype=np.int16)
    x[0]=0
    z=flat(x,T)
    for j,p in enumerate(T):assert np.array_equal(z[j],run(p,x))
    print('inverses',count,'all intermediates',len(T))
    x[:8,3]=x[:8,4]
    tape=list(zip(x,x[:,3]))
    a=Index()
    a.extend(tape[:8])
    def agrees(a):
        mask=a.universe
        for c in a.cols:mask&=c.eq[c.y]
        return mask
    assert agrees(a)&8 and agrees(a)&16
    a.extend(tape[8:])
    b=Index()
    b.extend(tape)
    assert agrees(a)==agrees(b) and agrees(a)&8 and not agrees(a)&16
    for k in range(7):
        for j in r.integers(len(T),size=13):
            m=a.masks(k,a.values[j])
            v=calc(k,a.values[j],a.values) if k<6 else calc(4,a.values,a.values[j])
            expected=np.flatnonzero((v==x[:,3]).all(1))
            assert m==sum(1<<int(j) for j in expected)==b.masks(k,b.values[j])
    print('alias resolved, masks checked',91*len(T))
if __name__=='__main__':main()
