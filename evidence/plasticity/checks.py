from lessons import *
import time
rng=np.random.default_rng(97)
x=rng.integers(9,size=(12,15))
for i in range(128):
    g=sample(rng)
    z=run(g,x)
    for s in (1,-1):
        vm=Program.load(compile_vm(g,s))
        assert [vm.run(w) for w in x.tolist()]==(z if s==1 else 8-z).tolist()
print('fresh VM agreement on 128 programs x 12 streams x 15 steps x 2 signs')
t=time.process_time()
for i in range(8):
    x,y,teacher,k=problem(9900+i)
    g,log,c=schedule(x,y,9950+i,uniform)
    z=run(g,x[:16])
    s=sign_fit(y[:16],z)
    assert s==log[-1][2][-1]
    assert int(((z if s==1 else 8-z)!=y[:16]).sum())==log[-1][2][1]
    print(i,k,log[-1][2],c)
print(time.process_time()-t)
