"""Make the typed bank expected by the solver, even when model selection prefers another type."""
from fork_banks import generator,history,np,load,sys,Path,json,time
from probe_study import P,memory,path,history as practice,law,switched


def build(i,d,origin=21463000):
    t=time.process_time()
    seed=origin+3000*i
    rng=np.random.default_rng(seed+400)
    f=law(rng,[0,2,3][i%3])
    g=switched(rng,False)
    _,one,_,info1=memory(seed,f)
    _,_,init,info2=memory(seed+100,g)
    parts,_,_=path(seed,g,P.start(init,seed+345),'open',4)
    two=P.calibrate(parts[-1],*practice(seed+100,g))
    _,create=generator(seed,i)
    theta=np.random.default_rng(seed+1800).uniform(0,np.pi)
    v=np.array([np.cos(theta),np.sin(theta)])
    axis=history(seed,create,v,two)[-1].direction()
    file=d/f'bank_{seed}.npz'
    values=dict(seed=seed,w=one.weights.numpy(),s=one.oscillating.numpy(),
                v=two.weights.numpy(),sharp=float(two.sharp),axis=axis.numpy())
    if file.exists():
        with np.load(file,allow_pickle=False) as old:
            assert all(np.array_equal(old[k],v) for k,v in values.items())
    else:
        np.savez(file,**values)
    load(d,origin,i)
    return dict(i=i,seed=seed,first=info1,second=info2,cpu=time.process_time()-t)


if __name__=='__main__':
    d=Path(sys.argv[1])
    d.mkdir(exist_ok=True)
    for i in map(int,sys.argv[2:]):
        print(json.dumps(build(i,d)),flush=True)
