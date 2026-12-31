"""Polynomials in y truncated at y^24, arrays in x with coefficients divided by i!."""
from math import comb, factorial

L=24
def add(p,q,a=1,b=1):
    return [a*u+b*v for u,v in zip(p,q)]
def times(p,q):
    z=[0]*(L+1)
    for i,u in enumerate(p):
        if u:
            for j,v in enumerate(q[:L+1-i]):
                if v: z[i+j]+=u*v
    return z

def product(p,q):
    return [sum_polys((comb(n,i),times(p[i],q[n-i])) for i in range(n+1))
                                    for n in range(min(len(p),len(q)))]
def sum_polys(seq):
    z=[0]*(L+1)
    for k,q in seq:
        if k: z=add(z,q,1,k)
    return z

def exact(p,k):
    assert all(v%k==0 for v in p), (p,k)
    return [v//k for v in p]

def logarithm(a):
    # n-th EGF coefficient of log(a), assuming a[0]=1.
    assert a[0]==[1]+[0]*L
    b=[[0]*(L+1)]
    for n in range(1,len(a)):
        b.append(sum_polys([(1,a[n])]+[(-comb(n-1,j-1),times(b[j],a[n-j])) for j in range(1,n)]))
    return b

def count(m=10):
    zero=[0]*(L+1)
    unit=[1]+[0]*L
    graphs=[[comb(comb(i,2),j) for j in range(L+1)] for i in range(m+1)]
    conn=logarithm(graphs)
    rooted=[zero]+[[i*v for v in conn[i]] for i in range(1,m+1)]
    inner=logarithm(conn[1:])
    block=[zero,zero]
    reduced=[unit]+[zero]*(m-1)
    powers=[reduced]
    for j in range(1,m):
        powers.append(product(powers[-1],rooted))
        # log(C') = B'(x C') at exponent j.
        block.append(sum_polys([(1,inner[j])]+[(-1,times(block[k+1],exact(powers[k][j],factorial(k)))) for k in range(1,j)]))
    # U=(2/x^2)*dB/dy
    u=[exact([2*(j+1)*v[j+1] for j in range(L)]+[0],(n+1)*(n+2)) for n,v in enumerate(block[2:])]
    d=[add(v,[0]+v[:-1]) for v in u]
    d[0][0]-=1
    s=[zero]
    for n in range(1,len(d)):
        s.append(sum_polys((n*comb(n-1,j),times(add(d[j],s[j],1,-1),d[n-1-j])) for j in range(n)))
    h=[add(v,w,1,-1) for v,w in zip(logarithm(u),s)]
    # H=(2/x^2)*dT/dy(x,D).
    powers=[[unit]+[zero]*(len(d)-1)]
    for j in range(1,L):
        powers.append(product(powers[-1],d))
    t=[]
    for i in range(len(h)):
        rem=h[i]
        for j in range(i):
            for k,coeff in enumerate(t[j]):
                if coeff and k<L: rem=add(rem,powers[k][i-j],1,-comb(i,j)*coeff)
        t.append(rem)
    table=[zero,zero]
    for i,row in enumerate(t):
        mult=(i+1)*(i+2)
        out=[0]+[mult*v//(2*j) for j,v in enumerate(row[:L],1)]
        assert all(m>=0 and mult*v==2*j*m for j,(m,v) in enumerate(zip(out[1:],row),1)),out
        table.append(out)
    return table,block
