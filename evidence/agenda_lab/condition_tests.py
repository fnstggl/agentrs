from context import *
def run_tests():
    r=np.random.default_rng(727)
    model=[np.array(v,'f') for v in json.load(open('binding.json'))['params']]
    n=0
    for i in range(18):
        x=r.integers(0,256,(11,8),dtype=np.int16)
        D=r.random((11,256))<r.uniform(.02,1)
        ids,feasible,_=proposals(D,x)
        for k in range(7):
            for j in range(8):
                g=invert(D,x,k,j)
                assert g.any(1).all()==(k*8+j in ids)
                if k*8+j in ids:assert np.array_equal(g,feasible[ids==k*8+j][0])
                z=np.arange(256)
                p=np.column_stack([x]*1)
                u=x[:,j,None]
                h=calc(k,u,z) if k!=6 else calc(4,z,u)
                assert np.array_equal(g,D[np.arange(11)[:,None],h])
                n+=11*256
    print('inverse conditional decisions',n)
    # Every candidate must satisfy paid labels if exact. Named fixture
    # only for compilation and time, no selection of tasks or settings.
    x=r.integers(0,256,(16,8),dtype=np.int16)
    x[0]=0
    y=calc(2,x[:,2],calc(5,x[:,4],x[:,0]))
    for name in ('mass','learn','random'):
        bank,keep,c,t=solve(x,y,model,name)
        assert 'fallback' not in c
        for p in bank:assert np.array_equal(run(p,x),y)
        print(name,len(bank),len(keep),c,t)
if __name__=='__main__':run_tests()
